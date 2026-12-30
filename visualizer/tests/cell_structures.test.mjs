// The cell's own structures (src/lenses/cell_structures.js): the nucleus, the ER, the Golgi
// and the ribosomes as parts of their own (the user, 16 November 2026; docs/CELL_STRUCTURES.md).
// What a cell holds comes from its species' file; a door into the Protein atlas is offered only
// where the species' own proteins can show the set; and each part is drawn whole and says what
// the picture chose.

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import * as THREE from "three";
import { buildCell } from "../src/lenses/cell_parts.js";
import { structureAbsence, structureDoors, organelles } from "../src/lenses/cell_structures.js";
import { makeLayout, enlargementOf } from "../src/lenses/cell_layout.js";
import { CellLens } from "../src/lenses/cell.js";
import { Part } from "../src/lenses/cell_dress.js";
import { organelleModels } from "../src/lenses/machines_shelf.js";
import { Stage } from "../src/core/stage.js";
import { spaced, tube, tubes } from "../src/lenses/parts/geometry.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const json = (file) => JSON.parse(readFileSync(path.join(ROOT, file), "utf8"));
const species = (id) => json(`data/species/${id}.json`);
const CAPS = [
  { id: "cap.nucleus", part: "nucleus" },
  { id: "cap.golgi", part: "golgi" },
  { id: "cap.trafficking", part: "vesicles" },
  { id: "cap.ribosomes", part: "ribosomes" },
  { id: "cap.calcium", part: "er" },
  { id: "cap.circuits", part: "chromatin" },
];

test("a capability drawn at a structure the cell does not hold has no place in it, with the reason read from its file", () => {
  const syn3a = structureAbsence(CAPS, species("syn3a"));
  assert.equal(syn3a.get("cap.nucleus"), "It has no nucleus: its chromosome lies free in the cytoplasm.");
  assert.equal(syn3a.get("cap.golgi"), "It has no Golgi apparatus.");
  assert.ok(!syn3a.has("cap.trafficking") && !syn3a.has("cap.calcium"), "what the file itself places is left to the file");
  assert.ok(!syn3a.has("cap.ribosomes") && !syn3a.has("cap.circuits"), "every cell has ribosomes, and DNA");
  for (const id of ["human", "planarian", "fruitfly", "thalecress"]) assert.deepEqual([...structureAbsence(CAPS, species(id)).keys()], [], `${id} holds them all`);
  assert.deepEqual(organelles({ nucleus: true }), ["er", "golgi", "mitochondria"], "a cell with a nucleus and no list holds an animal cell's");
  assert.deepEqual(organelles({ nucleus: false }), []);
});

test("one table of structures, data/parts/structures.json, is the one the page and the species reader both read", () => {
  const table = json("data/parts/structures.json");
  // The species reader's view of it, asked of tools/lib/species.py for a cell with each structure and with none.
  const cells = [{ nucleus: true }, { nucleus: false, organelles: [] }, { nucleus: true, organelles: ["mitochondria"] }, { organelles: ["er", "golgi"] }, {}];
  const run = spawnSync("python3", ["-c", "import json, sys; sys.path.insert(0, sys.argv[1]); from lib import species as s; cells = json.loads(sys.argv[2]); print(json.dumps({'table': s.STRUCTURES, 'organelles': s.ANIMAL_ORGANELLES, 'holds': [[s.holds_structure(c, p) for p in sorted(s.STRUCTURES['structures'])] for c in cells]}))", path.join(ROOT, "tools"), JSON.stringify(cells)], { encoding: "utf8" });
  assert.equal(run.status, 0, run.stderr);
  const python = JSON.parse(run.stdout);
  assert.deepEqual(python.table, table, "the reader holds the table as the file gives it");
  assert.deepEqual(python.organelles, table.nucleated_organelles);
  assert.deepEqual(organelles({ nucleus: true }), table.nucleated_organelles, "the page's organelles of a cell with a nucleus are the table's");
  // For each cell and structure, the page leaves a capability drawn there out exactly where the reader says the cell does not hold it.
  const parts = Object.keys(table.structures).sort();
  cells.forEach((cell, index) => {
    const absent = structureAbsence(parts.map((part) => ({ id: `cap.${part}`, part })), { cell: { parts: cell, capabilities: {} } });
    parts.forEach((part, at) => {
      assert.equal(!absent.has(`cap.${part}`), python.holds[index][at], `${JSON.stringify(cell)} and ${part}`);
      if (absent.has(`cap.${part}`)) assert.ok([table.structures[part].why, table.structures[part].why_free_chromosome].includes(absent.get(`cap.${part}`)), part);
    });
  });
});

test("a door into the Protein atlas only where the species' own proteins can show the set", () => {
  const scene = json("data/architecture/architecture.scene.json");
  const summary = (id) => (scene.proteins?.shelves || []).find((item) => item.id === id) || null;
  const human = { id: "human" };
  const [nucleus] = structureDoors({ part: "nucleus" }, human, summary("human"));
  assert.deepEqual([nucleus.lens, nucleus.show, nucleus.shelf], ["proteins", "own", "nucleus"]);
  assert.match(nucleus.label, /^Show the [\d,]+ proteins of the nuclear envelope shelf in the Protein atlas$/);
  assert.equal(structureDoors({ part: "er" }, human, summary("human"))[0].shelf, "er");
  assert.equal(structureDoors({ part: "mitochondria" }, human, summary("human"))[0].shelf, "mito");
  assert.deepEqual(structureDoors({ part: "golgi" }, human, summary("human")), [], "no shelf of its own: no door");
  assert.deepEqual(structureDoors({ part: "nucleus" }, { id: "planarian" }, summary("planarian")), [], "one shelf for all membranes: no door");
  assert.deepEqual(structureDoors({ part: "nucleus" }, human, null), [], "no proteins of its own: no door");
  // A set a species' marks name: read from the summary's sets, never from a species' id.
  const sets = { id: "x", shelves: [{ id: "cell", label: "Cell membrane", proteins: 3 }], sets: { complex: ["flagellum", "ribosome"] } };
  assert.deepEqual(structureDoors({ part: "ribosomes" }, { id: "x" }, sets).map(({ mark, value, shelf }) => [mark, value, shelf]), [["complex", "ribosome", undefined]]);
  assert.deepEqual(structureDoors({ part: "ribosomes" }, { id: "x" }, { ...sets, sets: { complex: ["flagellum"] } }), []);
});

/** A stand-in for the lens: what each part was given, and whether the scene knows the part. */
function stand(known) {
  const parts = new Map();
  const part = (name, anchor) => {
    const made = { name, anchor: anchor || null, materials: [], objects: [], group: new THREE.Group() };
    const keep = (options) => (material) => (made.materials.push({ options, material }), material);
    Object.assign(made, {
      material: (options = {}) => keep(options)(new THREE.MeshStandardMaterial()),
      points: (options = {}) => keep(options)(new THREE.PointsMaterial()),
      lineMaterial: (options = {}) => keep(options)(new THREE.LineBasicMaterial()),
      proxyMaterial: Part.prototype.proxyMaterial, // the lens's own
      add: (...objects) => made.objects.push(...objects),
    });
    if (!parts.has(name)) parts.set(name, []);
    parts.get(name).push(made);
    return made;
  };
  const neutral = () => new THREE.MeshStandardMaterial();
  const chosen = new Map(); // scenery that can be chosen, by its id
  return { parts, chosen, ctx: { part, scale: part, proteins: () => ({ add() {}, register: (surface) => surface }), known: (name) => known.includes(name), neutral, neutralPoints: () => new THREE.PointsMaterial(), neutralLine: () => new THREE.LineBasicMaterial(), illustrate: () => {}, scenery: (object, id) => chosen.set(id, object), sprite: () => {} } };
}
const built = (id, mode, known = ["nucleus", "chromatin", "golgi", "vesicles", "ribosomes", "er"]) => {
  const file = species(id), levels = Object.fromEntries(file.levels.map((level) => [level.id, level]));
  const a = stand(known);
  const cell = { shape: levels.cell.shape, parts: file.cell.parts || {}, has: () => true, neighbours: Boolean(levels.tissue), notes: [] };
  const handles = buildCell(a.ctx, stand(known).ctx, mode, cell);
  return { handles, parts: a.parts, chosen: a.chosen, layout: makeLayout(mode, cell) };
};
/** Every vertex of a part's objects (proxies too), in the cell's frame, with each copy of an instanced shape placed. */
function vertices(objects) {
  const out = [], v = new THREE.Vector3(), m = new THREE.Matrix4();
  for (const root of objects) {
    root.updateMatrixWorld(true);
    root.traverse((object) => {
      if (!object.geometry) return;
      const position = object.geometry.attributes.position;
      for (let copy = 0; copy < (object.isInstancedMesh ? object.count : 1); copy++) {
        if (object.isInstancedMesh) object.getMatrixAt(copy, m);
        else m.identity();
        for (let at = 0; at < position.count; at++) out.push(v.fromBufferAttribute(position, at).clone().applyMatrix4(m).applyMatrix4(object.matrixWorld));
      }
    });
  }
  return out;
}
/** How many objects a part draws, and how many triangles: what a frame pays for it. */
function cost(objects) {
  let draws = 0, triangles = 0;
  for (const root of objects) {
    root.traverse((object) => {
      if (!object.geometry) return;
      draws += 1;
      const count = object.geometry.index ? object.geometry.index.count : object.geometry.attributes.position.count;
      if (object.isMesh) triangles += Math.round(count / 3) * (object.isInstancedMesh ? object.count : 1);
    });
  }
  return { draws, triangles };
}
const angleAbout = (centre, point) => Math.atan2(point.z - centre.z, point.x - centre.x);
const apart = (a, b) => Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)));

test("each structure is drawn whole, in its own colour, and says what the picture chose", () => {
  for (const mode of ["schematic", "real"]) {
    const { handles, parts } = built("human", mode);
    for (const name of ["nucleus", "chromatin", "er", "golgi", "vesicles", "ribosomes"]) assert.ok(parts.has(name), `${mode}: ${name} is a part`);
    const hues = (name) => new Set(parts.get(name).flatMap((part) => part.materials.map((item) => item.options.hue)).filter(Boolean));
    assert.deepEqual([...hues("golgi")], ["bioGolgi"]);
    assert.deepEqual([...hues("ribosomes")], ["bioRibosome"]);
    assert.ok(hues("nucleus").has("bioNucleus") && hues("er").has("bioEr"));
    for (const [name] of parts) for (const part of parts.get(name)) for (const { options } of part.materials) assert.ok(!options.line && !options.wire, `${mode}: ${name} asks for no sketch of its own`);
    for (const name of ["nucleus", "golgi", "vesicles", "ribosomes"]) assert.ok(handles.structures[name]?.[0]?.[1].includes("the picture's choice"), `${mode}: ${name} says what the picture chose`);
    assert.ok(handles.probes.chromatin, "a place where a click reaches the chromatin");
  }
});

test("a form there only to be pressed is left out of every frame, and the page's own pick finds it", () => {
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
  const stage = { canvas: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }) }, pointer: new THREE.Vector2(), raycaster: new THREE.Raycaster(), camera };
  /** A press at each of some points of a form, from just outside it, until one finds it. */
  const pressed = (object, root) => {
    root.updateMatrixWorld(true);
    const at = object.geometry.attributes.position, index = object.geometry.index, corner = (n) => new THREE.Vector3().fromBufferAttribute(at, index ? index.getX(n) : n);
    const place = object.matrixWorld.clone(), count = (index ? index.count : at.count) / 3;
    if (object.isInstancedMesh) place.multiply(new THREE.Matrix4().fromArray(object.instanceMatrix.array, 0));
    for (let k = 0; k < count; k += Math.ceil(count / 60)) {
      const [a, b, c] = [0, 1, 2].map((one) => corner(3 * k + one).applyMatrix4(place)), out = b.clone().sub(a).cross(c.clone().sub(a)).normalize(), middle = a.clone().add(b).add(c).divideScalar(3);
      camera.position.copy(middle).addScaledVector(out, 0.05);
      camera.lookAt(middle);
      camera.updateMatrixWorld(true);
      if (Stage.prototype.pick.call(stage, 50, 50, [root])?.object === object) return true;
    }
    return false;
  };
  /** Every form of some objects that draws nothing: how many a frame would still pay for, and how many a press misses. */
  const unseen = (objects) => {
    const found = [];
    for (const object of objects) object.traverse((one) => one.isMesh && one.material.colorWrite === false && found.push([one, object]));
    return { all: found.length, paid: found.filter(([one]) => one.material.visible).length, missed: found.filter(([one, object]) => !pressed(one, object)).length };
  };
  const known = ["nucleus", "chromatin", "golgi", "genome", "machine", "rotor", "membrane"], seen = {};
  for (const [id, mode] of [["human", "schematic"], ["human", "real"], ["syn3a", "real"], ["ecoli", "schematic"], ["ecoli", "real"]]) {
    for (const [name, parts] of built(id, mode, known).parts) {
      const objects = parts.flatMap((part) => part.objects);
      for (const object of objects) object.userData.pick = name;
      const { all, ...faults } = unseen(objects);
      assert.deepEqual(faults, { paid: 0, missed: 0 }, `${id}, ${mode}: ${name}`);
      if (all) seen[name] = (seen[name] || 0) + all;
    }
  }
  console.log(`# forms only pressed: ${JSON.stringify(seen)}`);
  assert.ok(seen.chromatin && seen.golgi && seen.genome && seen.machine, JSON.stringify(seen));
  // The Golgi apparatus on the Machines view's shelf, by the shelf's own material.
  const file = species("human"), shape = file.levels.find((level) => level.id === "cell").shape;
  const { root } = organelleModels({ shape, parts: file.cell.parts, has: () => true, neighbours: true, notes: [] }, ["golgi-apparatus"]).get("golgi-apparatus");
  root.userData.pick = "golgi";
  assert.deepEqual(unseen([root]), { all: 1, paid: 0, missed: 0 });
  // Planted: the material as it was, paid for in every frame; and the form hidden itself, which no press finds.
  const golgi = [];
  root.traverse((one) => one.material?.colorWrite === false && golgi.push(one));
  golgi[0].material.visible = true;
  assert.equal(unseen([root]).paid, 1, "planted: a form that draws nothing drawn all the same, found");
  golgi[0].visible = false;
  assert.equal(unseen([root]).missed, 1, "planted: hidden as a thing, not by its material, found");
});

test("a cell without a nucleus: its chromosome carries the circuits, and its ribosomes are the file's count", () => {
  const file = species("syn3a");
  const { handles, parts } = built("syn3a", "schematic");
  assert.ok(!parts.has("nucleus") && !parts.has("golgi") && parts.has("chromatin") && parts.has("ribosomes"));
  assert.match(handles.structures.ribosomes[0][1], new RegExp(`of the ${file.cell.parts.ribosomes} the species' file gives`));
  const { parts: old } = built("syn3a", "schematic", []);
  assert.ok(old.has("nucleus") && !old.has("chromatin") && !old.has("ribosomes"), "a scene made before: the chromosome under the nucleus's part, the ribosomes scenery");
});

test("a small cell's ribosomes are drawn as its file measures them, enlarged in the schematic picture as its proteins are, as its panel says, however thin the cell", () => {
  for (const id of ["ecoli", "syn3a", "mpneumoniae"]) {
    const { handles, parts } = built(id, "schematic");
    const measured = species(id).cell.parts.ribosome, factor = enlargementOf("schematic", handles.frame.u);
    const meshes = parts.get("ribosomes")[0].objects.filter((object) => object.isInstancedMesh);
    // The large subunit along its own first axis, in nanometres of the picture.
    const position = meshes[0].geometry.attributes.position, axis = new THREE.Vector3(...measured.large.axes[0]), point = new THREE.Vector3();
    let low = Infinity, high = -Infinity;
    for (let vertex = 0; vertex < position.count; vertex++) {
      const along = point.fromBufferAttribute(position, vertex).dot(axis);
      low = Math.min(low, along);
      high = Math.max(high, along);
    }
    const large = (high - low) * handles.frame.u * 1000;
    assert.ok(Math.abs(large - measured.large.across_nm[0] * factor) < 0.05 * factor, `${id}: the large subunit is ${large.toFixed(1)} nm across, ${factor.toFixed(2)} times the file's ${measured.large.across_nm[0]}`);
    assert.match(handles.structures.ribosomes[0][1], new RegExp(`the Protein Data Bank's entry ${measured.entry}`));
  }
});

test("a free chromosome's panel says what was drawn: the thread's width and length against what its length in base pairs makes", () => {
  for (const id of ["ecoli", "syn3a", "mpneumoniae"]) {
    const file = species(id), kbp = file.cell.parts.chromosome_kbp;
    const { handles, parts } = built(id, "schematic");
    const tube = parts.get("chromatin")[0].objects.find((object) => object.geometry?.type === "TubeGeometry").geometry;
    const drawn = tube.parameters.path.getLength() * handles.frame.u, whole = kbp * 0.34;
    const [[label, text]] = handles.structures.chromatin;
    assert.equal(label, "Drawn");
    assert.ok(text.startsWith(`One closed thread ${Number((tube.parameters.radius * 2 * handles.frame.u * 1000).toPrecision(2))} nm thick and ${Number(drawn.toPrecision(2)).toLocaleString("en-US")} µm long`), text);
    assert.ok(text.includes(`Its ${kbp.toLocaleString("en-US")} kbp would make about ${Math.round(whole).toLocaleString("en-US")} µm of DNA`), text);
    assert.ok(text.includes(`about ${Math.max(1, Math.round((drawn / whole) * 100))}% of that length`) && /the picture's choice\.$/.test(text), text);
  }
  const { handles } = built("human", "schematic");
  assert.equal(handles.structures.chromatin, undefined, "a cell with a nucleus: its chromatin is the nucleus's, and says nothing of a free thread");
});

// A string's thread and the chromosome are written straight into numbers (parts/geometry.js, `tube`), so that a cell with
// some hundred strings is built in a fraction of the time (a replay's many bodies are many such cells): the picture is the
// same because the numbers are, bit for bit, and the work is counted in the points a path is asked for, never timed.
test("a tube written straight into numbers is three.js's own to the bit, open and closed, and a bacterium's strings and chromosome ask no path for a point", () => {
  const bits = (array) => [array.constructor.name, Buffer.from(array.buffer, array.byteOffset, array.byteLength).toString("base64")];
  const numbers = (geometry) => [geometry.index.array, geometry.attributes.position.array, geometry.attributes.normal.array, geometry.attributes.uv.array].map(bits);
  const helix = (turn) => Array.from({ length: 7 }, (_, k) => new THREE.Vector3(3 + Math.cos(k * 1.05 + turn), k * 0.9 - 2, Math.sin(k * 1.05 + turn)));
  for (const [points, closed, type, segments, radius, around] of [[helix(0), false, "centripetal", 42, 0.16, 5], [helix(2), false, "chordal", 13, 0.3, 3], [helix(4), true, "catmullrom", 97, 0.075, 5], [helix(0).map((point) => point.setX(0).setZ(0)), false, "centripetal", 9, 0.2, 6]]) {
    const path = () => new THREE.CatmullRomCurve3(points, closed, type, 0.5), made = tube(path(), segments, radius, around, closed), own = new THREE.TubeGeometry(path(), segments, radius, around, closed);
    assert.deepEqual(numbers(made), numbers(own), `${type}, ${closed ? "closed" : "open"}`);
    assert.deepEqual([made.type, { ...made.parameters, path: null }], [own.type, { ...own.parameters, path: null }]);
    assert.deepEqual(spaced(path(), 80), path().getSpacedPoints(80), "and points evenly spaced along it (a thread's centreline, thread_forms.js)");
    // Planted: a tube of a hair more, found.
    assert.notDeepEqual(numbers(tube(path(), segments, radius * (1 + 1e-6), around, closed)), numbers(own), "planted: a wider tube, found");
  }
  // Many in one shape, one after another, each with its own faces.
  const strings = [0, 1, 2].map((turn) => ({ path: new THREE.CatmullRomCurve3(helix(turn)), segments: 42, radius: 0.16 })), all = tubes(strings, 5), one = 43 * 6;
  strings.forEach((string, k) => {
    const own = tube(string.path, 42, 0.16, 5);
    assert.deepEqual(bits(all.attributes.position.array.slice(3 * one * k, 3 * one * (k + 1))), bits(own.attributes.position.array));
    assert.deepEqual([...all.index.array.slice(1260 * k, 1260 * (k + 1))], [...own.index.array].map((vertex) => vertex + one * k));
  });
  // What a bacterium asks its paths for while it is built: 41,700 points before, near all of them for its strings and its chromosome.
  const curve = THREE.CatmullRomCurve3.prototype, asked = curve.getPoint, count = (work) => {
    let points = 0;
    curve.getPoint = function (...given) {
      points += 1;
      return asked.apply(this, given);
    };
    try {
      work();
    } finally {
      curve.getPoint = asked;
    }
    return points;
  };
  const points = count(() => built("ecoli", "real"));
  assert.ok(points > 0 && points < 2000, `${points}: the chromosome's length, for its panel's words, and its few flagella (cell_scenery.js), and no string's`);
  assert.ok(count(() => new THREE.TubeGeometry(strings[0].path, 42, 0.16, 5)) > 300, "planted: one string made by three.js's own, counted");
});

// ------------------------------------------------------------------ where the Golgi stands (the user, 17 November 2026: option B)

test("an animal cell's Golgi stands beside the nucleus, round a centrosome, in a window its ER leaves", () => {
  for (const id of ["human", "mouse", "planarian", "fruitfly"]) {
    for (const [mode, gap] of [["schematic", 1.0], ["real", 0.43]]) {
      const { handles, parts, chosen, layout } = built(id, mode);
      const c = layout.NUCLEUS, R = layout.style.nucleusRadius, facing = layout.ER_FACING;
      // The cis face: the Golgi's nearest point to the nucleus, about the gap from the envelope.
      const golgi = vertices(parts.get("golgi").flatMap((part) => part.objects).filter((object) => object.material?.type !== "MeshBasicMaterial")); // not the body a click reaches
      const nearest = Math.min(...golgi.map((point) => Math.hypot(point.x - c.x, point.z - c.z))) - R;
      assert.ok(Math.abs(nearest - gap) < 0.12, `${id} ${mode}: the cis face is ${nearest.toFixed(2)} from the envelope, about ${gap}`);
      // It stands toward the cell's middle, where the ER faces, and the ER's sheets keep out of its window.
      assert.ok(apart(angleAbout(c, layout.GOLGI), facing) < 1e-9, `${id} ${mode}: toward the cell's middle`);
      const walls = parts.get("er")[0].objects.filter((object) => object.isMesh);
      assert.equal(walls.length, 2, `${id} ${mode}: the ER is two arms`);
      const window = Math.max(...golgi.map((point) => apart(angleAbout(c, point), facing)));
      for (const wall of walls) {
        const points = vertices([wall]);
        // Each arm runs on from the envelope: it starts inside the outer nuclear membrane.
        assert.ok(Math.min(...points.map((point) => Math.hypot(point.x - c.x, point.z - c.z))) < R, `${id} ${mode}: an arm runs on from the envelope`);
        const intruding = points.filter((point) => Math.hypot(point.x - c.x, point.z - c.z) > R + 0.3 && apart(angleAbout(c, point), facing) < window * 0.8);
        assert.equal(intruding.length, 0, `${id} ${mode}: no sheet of the ER stands in the Golgi's place`);
      }
      // The centrosome, between the nucleus and the Golgi: scenery that can be chosen, and its panel says what it is and that nothing stands behind it.
      assert.ok(chosen.has("scenery:centrosome"), `${id} ${mode}: the centrosome is drawn as scenery that can be chosen`);
      const item = handles.scenery.find((entry) => entry.id === "scenery:centrosome");
      assert.ok(item && item.label === "Centrosome" && item.sizes.some(([label, text]) => label === "What it is" && /Golgi gathers round it/.test(text)) && item.sizes.some(([, text]) => /Nothing in the engine stands behind it/.test(text)), id);
      const between = layout.CENTROSOME.distanceTo(c.clone().setY(layout.CENTROSOME.y)) - R;
      assert.ok(between > 0 && between < gap, `${id} ${mode}: between the envelope and the cis face`);
      // To scale a ribbon of four stacks; enlarged, one. The panel says which, and that its place is the picture's choice.
      assert.match(handles.structures.golgi[0][1], mode === "real" ? /^A ribbon of 4 stacks of 6 cisternae/ : /^A stack of 5 cisternae/);
      assert.match(handles.structures.golgi[0][1], /beside the nucleus/);
      assert.match(handles.structures.golgi[0][1], /the picture's choice/);
      assert.match(handles.structures.er[0][1], /in two arms, one each side of the Golgi/);
    }
  }
});

test("a plant cell's Golgi is many small stacks in the thin cytoplasm, with no ribbon and no centrosome; its ER is as it was", () => {
  for (const [mode, count] of [["schematic", 14], ["real", 40]]) {
    const { handles, parts, chosen, layout } = built("thalecress", mode);
    assert.ok(!chosen.has("scenery:centrosome") && !handles.scenery.some((entry) => entry.id === "scenery:centrosome"), `${mode}: no centrosome`);
    assert.match(handles.structures.golgi[0][1], new RegExp(`^${count} small stacks`));
    assert.match(handles.structures.golgi[0][1], /no ribbon and no centrosome/);
    // Each stack's body (what a click reaches) stands in the cytoplasm, out of the vacuole.
    const bodies = parts.get("golgi")[0].objects.filter((object) => object.material?.type === "MeshBasicMaterial");
    assert.equal(bodies.length, 1, `${mode}: one body for every stack`);
    const inCytoplasm = vertices(bodies).filter((point) => !layout.vacuole.holds(point)).length / vertices(bodies).length;
    assert.ok(inCytoplasm > (mode === "real" ? 0.6 : 0.3), `${mode}: the stacks stand in the thin cytoplasm (${inCytoplasm.toFixed(2)} of their bodies out of the vacuole; enlarged, they reach into it)`);
    const levels = parts.get("golgi")[0].objects.filter((object) => object.isMesh && !object.isInstancedMesh && object.material.type !== "MeshBasicMaterial");
    assert.equal(levels.length, mode === "real" ? 6 : 5, `${mode}: one mesh for each level of cisterna, however many stacks`);
    assert.equal(parts.get("er")[0].objects.filter((object) => object.isMesh).length, 1, `${mode}: the ER is one arm, on the nucleus's inner side, as before`);
    assert.ok(layout.CENTROSOME === null);
  }
});

test("the stacks are one shared geometry: what a frame pays for the cell's structures stays under its ceiling", () => {
  // Builder objects (each one a draw) and triangles, measured on 17 November 2026 before option B and after it:
  // the Golgi drew 8 objects enlarged and 9 to scale before, and draws as many now, however many stacks it has.
  // The whole cell may draw at most three more objects than before (the ER's second arm and the centrosome).
  const ceilings = {
    "human:schematic": { golgi: [8, 12000], cell: [132, 370000] },
    "human:real": { golgi: [9, 52000], cell: [120, 420000] },
    "thalecress:schematic": { golgi: [8, 22000], cell: [129, 405000] },
    "thalecress:real": { golgi: [9, 70000], cell: [117, 470000] },
  };
  for (const [key, ceiling] of Object.entries(ceilings)) {
    const [id, mode] = key.split(":");
    const { parts } = built(id, mode);
    const golgi = cost(parts.get("golgi").flatMap((part) => part.objects));
    assert.ok(golgi.draws <= ceiling.golgi[0] && golgi.triangles <= ceiling.golgi[1], `${key}: the Golgi draws ${golgi.draws} objects and ${golgi.triangles} triangles`);
    const all = cost([...parts.values()].flat().flatMap((part) => part.objects));
    assert.ok(all.draws <= ceiling.cell[0] && all.triangles <= ceiling.cell[1], `${key}: the cell's structures and parts draw ${all.draws} objects and ${all.triangles} triangles`);
  }
});

// ------------------------------------------------------------------ cell growth and ion-driven rotors (16 December 2026, docs/CELL_STRUCTURES.md)

const MAP = json("data/architecture/overlay.json").capabilities.filter((item) => !item.left_out);
const NEW = { "cap.growth": "growth", "cap.rotors": "rotor" };
/** What has no place in a species' cell, as the lens plans it (cell.js, plan), and what the lens then lets the builder draw (cell.js, draws). */
function planOf(file) {
  const lens = { species: file, model: { ofKind: (kind) => (kind === "capability" ? MAP.map((item) => ({ id: item.id, scale: item.scale, part: item.part })) : []) }, sizeMode: "schematic" };
  CellLens.prototype.plan.call(lens);
  const capabilityByPart = new Map(MAP.map((item) => [item.part, { id: item.id }]));
  return { absent: lens.absent, draws: (part) => CellLens.prototype.draws.call({ leftOut: new Set(), capabilityByPart, absent: lens.absent, leftHere: lens.leftHere }, part) };
}
/** The cell built as the lens builds it, with `has` as the lens's own test of what it draws, in a scene that knows every part. */
function drawnWith(file, mode, has) {
  const levels = Object.fromEntries(file.levels.map((level) => [level.id, level]));
  const known = MAP.map((item) => item.part);
  const a = stand(known);
  const cell = { shape: levels.cell.shape, parts: file.cell.parts || {}, has, neighbours: Boolean(levels.tissue), notes: [] };
  const handles = buildCell(a.ctx, stand(known).ctx, mode, cell);
  return { handles, parts: a.parts, layout: makeLayout(mode, cell) };
}
/** Where growth and the rotors are drawn against where the species' file gives them a place: each difference, none when all is well. */
function misplaced(file, mode, has) {
  const { absent } = planOf(file), { parts } = drawnWith(file, mode, has);
  return Object.entries(NEW).filter(([id, part]) => parts.has(part) === absent.has(id)).map(([id, part]) => `${file.id} ${mode}: ${id} ${parts.has(part) ? "drawn where its file gives it no place" : "not drawn where it has one"}`);
}
const everySpecies = ["human", "mouse", "planarian", "fruitfly", "xenopus", "thalecress", "ecoli", "syn3a", "mpneumoniae"];

test("cell growth and the ion-driven rotors are drawn where the species' file gives them a place, and nowhere else", () => {
  for (const id of everySpecies) for (const mode of ["schematic", "real"]) assert.deepEqual(misplaced(species(id), mode, planOf(species(id)).draws), [], `${id} ${mode}`);
  // Planted: a file that says the rotors have no place in E. coli. The lens draws none, and a lens that forgot the file's word is caught.
  const without = structuredClone(species("ecoli"));
  without.cell.capabilities["cap.rotors"] = { place: "absent", why: "Planted for the check." };
  for (const mode of ["schematic", "real"]) {
    assert.deepEqual(misplaced(without, mode, planOf(without).draws), [], mode);
    assert.ok(!drawnWith(without, mode, planOf(without).draws).parts.has("rotor"), `${mode}: no rotor drawn where the file says it has no place`);
    assert.deepEqual(misplaced(without, mode, () => true), [`ecoli ${mode}: cap.rotors drawn where its file gives it no place`], `${mode}: the planted fault is caught`);
  }
  // Planted: a lens that draws nothing of growth where it has a place is caught too.
  assert.deepEqual(misplaced(species("human"), "schematic", (part) => part !== "growth"), ["human schematic: cap.growth not drawn where it has one"]);
  // A scene made before they were parts of the map draws neither, not even as scenery.
  const before = built("human", "schematic");
  assert.ok(!before.parts.has("growth") && !before.parts.has("rotor"));
});

test("the rotors stand where such a rotor stands in the cell shown, as a sign; growth as the earlier outline, inside the membrane", () => {
  for (const mode of ["schematic", "real"]) {
    // A cell with mitochondria: on them, never in its cell membrane.
    const human = drawnWith(species("human"), mode, () => true);
    const rotor = human.parts.get("rotor")[0], mitochondria = human.parts.get("mitochondria")[0];
    const homes = mode === "schematic" ? mitochondria.objects.filter((object) => object.isGroup).map((group) => group.position) : null;
    const points = vertices(rotor.objects);
    assert.ok(points.length > 0, `human ${mode}: drawn`);
    if (homes) assert.ok(points.every((point) => homes.some((home) => point.distanceTo(home) < 2.4)), `human ${mode}: every rotor on a mitochondrion lying at the cut`);
    else assert.ok(rotor.objects.every((object) => object.isPoints), `human ${mode}: to scale, dots`);
    assert.ok(points.every((point) => human.layout.inside(point) > 0.4), `human ${mode}: none in the cell membrane`);
    assert.match(human.handles.structures.rotor[0][1], /mitochondria.*ATP synthase/);
    // A bacterium: in its cell membrane, never at the foot of a flagellum, whose motor's panel is its own.
    const ecoli = drawnWith(species("ecoli"), mode, () => true);
    const near = vertices(ecoli.parts.get("rotor")[0].objects);
    assert.ok(near.every((point) => Math.abs(ecoli.layout.inside(point)) < ecoli.layout.frame.top * 0.2), `ecoli ${mode}: in the membrane`);
    const said = ecoli.handles.structures.rotor.map(([label, text]) => `${label}: ${text}`).join(" ");
    assert.match(said, /Not drawn: At the foot of each flagellum stands its motor.*Cells has no model of it/);
    assert.match(said, /the picture's choice/);
    for (const cell of [human, ecoli]) {
      const hues = new Set(cell.parts.get("rotor")[0].materials.map((item) => item.options.hue));
      assert.deepEqual([...hues].sort(), mode === "schematic" || cell === ecoli ? ["bioIon", "bioProtein"] : ["bioIon", "bioProtein"].filter((hue) => hues.has(hue)), `${mode}: the sign's own colours`);
      for (const name of ["rotor", "growth"]) for (const { options } of cell.parts.get(name)[0].materials) assert.ok(!options.line && !options.wire, `${mode}: ${name} asks for no sketch of its own`);
    }
    // Growth: the earlier outline lies inside the membrane, at the cut; in a rod only at its two ends, at the same width.
    const grown = vertices(human.parts.get("growth")[0].objects);
    assert.ok(grown.every((point) => human.layout.inside(point) > 0) && grown.every((point) => Math.abs(point.y - human.layout.frame.cut) < 0.6), `human ${mode}: inside, at the cut`);
    const reach = ecoli.layout.outline.radius(0);
    const ends = vertices(ecoli.parts.get("growth")[0].objects);
    assert.ok(ends.every((point) => Math.abs(point.x) > reach * 0.4 && ecoli.layout.inside(point) > -ecoli.layout.style.wound * 0.1), `ecoli ${mode}: at the rod's ends, inside it (where its ends meet the sides, the line's own half width outside)`);
    for (const cell of [human, ecoli]) assert.match(cell.handles.structures.growth[0][1], /the picture's choice: no run of this cell stands behind it/);
    assert.match(ecoli.handles.structures.growth[0][1], /^The rod as it was a while before: \d+% shorter at the same width/);
  }
});

test("what a frame pays for growth and the rotors stays under its ceiling", () => {
  // Builder objects (each one a draw) and triangles, measured on 16 December 2026 when they were added, the triangles with a tenth
  // to spare: growth is its earlier outline as one shape and its arrows' shafts and heads as two instanced ones; the rotors one
  // instanced shape for each of the sign's three pieces, or dots to scale in a large cell, and on the mitochondria one more that
  // draws nothing, the bodies a press reaches. Three or four draws each, however many copies: E. coli to scale stands at 101 of
  // the 105 draws tests/cell_small_scale.test.mjs allows it.
  const ceilings = {
    "human:schematic": { growth: [3, 560], rotor: [4, 40000] },
    "human:real": { growth: [3, 560], rotor: [1, 0] },
    "thalecress:schematic": { growth: [3, 560], rotor: [4, 40000] },
    "ecoli:schematic": { growth: [3, 240], rotor: [3, 9800] },
    "ecoli:real": { growth: [3, 240], rotor: [3, 28000] },
    "syn3a:real": { growth: [3, 560], rotor: [3, 9800] },
  };
  for (const [key, ceiling] of Object.entries(ceilings)) {
    const [id, mode] = key.split(":");
    const { parts } = drawnWith(species(id), mode, () => true);
    for (const name of ["growth", "rotor"]) {
      const paid = cost(parts.get(name).flatMap((part) => part.objects));
      assert.ok(paid.draws <= ceiling[name][0] && paid.triangles <= ceiling[name][1], `${key}: ${name} draws ${paid.draws} objects and ${paid.triangles} triangles`);
    }
  }
});
