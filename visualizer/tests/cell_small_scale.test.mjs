// A small cell drawn to scale (on 16 November 2026 the user asked for the bacteria to have the Sizes
// switch too, and answered the plan's questions on 17 November 2026; out/handover/bacteria-scale.md).
// Every cell is drawn in both size modes. To scale, a part's size is worked out in nanometres from
// the cell's own size and the part is a shape where it covers two pixels at the cell's stop, dots
// where it covers less (src/lenses/cell_layout.js): a bacterium's membranes, membrane proteins and
// ribosomes are shapes, at the sizes their sources give or the picture's stated choice; its crowd of
// proteins and its chromosome are drawn only in a slab 10 nm deep under the cut. A cell 20 µm
// across draws as it did (tests/cell_build.test.mjs holds that).
//
//   node --test tests/cell_small_scale.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import * as THREE from "three";
import { buildCell, buildMolecules, CUT } from "../src/lenses/cell_parts.js";
import { SPOT, makeLayout, stopOf, TO_SCALE, CHANNEL, PUMP, RIBOSOME_RULE, RIBOSOME_RULES, enlargementOf } from "../src/lenses/cell_layout.js";
import { cellFrame } from "../src/lenses/shapes.js";
import { Cytoplasm, betweenCells, gapsRoom } from "../src/lenses/cell_rooms.js";
import { FUEL_STEP, PACES } from "../src/lenses/cell_living.js";
import { Alone, Crowd, UprightWalkers, Walkers } from "../src/lenses/cell_walk.js";
import { BETWEEN } from "../src/lenses/cell_near.js";
import { seeded } from "../src/lenses/parts/geometry.js";
import { CellLens } from "../src/lenses/cell.js";
import { PROUD, acrossOf, fromEllipsoid, inMembrane, jobsShow } from "../src/lenses/parts/proteins.js";
import { nucleoidOf, proteinsInMany } from "../src/lenses/parts/proteins_many.js";
import { LIGHT } from "../src/lenses/parts/proteins_crowd.js";
import { proteinKey, proteinNamed } from "../src/lenses/protein_words.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const scene = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
const capabilities = scene.entities.filter((entity) => entity.kind === "capability");
const BACTERIA = ["ecoli", "syn3a", "mpneumoniae"];

/** The lens as far as its plan needs it, for one species of the scene (cell.js: plan and draws). */
function planned(species) {
  const lens = {
    species, sizeMode: "schematic",
    model: { ofKind: (kind) => (kind === "capability" ? capabilities : []), get: (id) => scene.entities.find((item) => item.id === id) || null, raw: scene },
    capabilityByPart: new Map(capabilities.map((entity) => [entity.part, entity])),
    leftOut: new Set((scene.left_out || []).map((item) => item.part).filter(Boolean)),
  };
  CellLens.prototype.plan.call(lens);
  lens.draws = (part) => CellLens.prototype.draws.call(lens, part);
  return lens;
}

/** A stand-in for the lens's context: what each part, and the scenery, was given. */
function stand(zone, kept) {
  const keep = (object, tag) => object.traverse?.((item) => (item.isMesh || item.isPoints || item.isLine) && kept.push({ zone, tag, item }));
  const part = (name, anchor) => ({ name, anchor: anchor || new THREE.Vector3(), group: new THREE.Group(), material: (options = {}) => Object.assign(new THREE.MeshStandardMaterial(), { userData: { options } }), points: (options = {}) => Object.assign(new THREE.PointsMaterial(), { userData: { options } }), lineMaterial: () => new THREE.LineBasicMaterial(), proxyMaterial: () => new THREE.MeshBasicMaterial(), add: (...objects) => objects.forEach((object) => keep(object, name)) });
  // The cell's own proteins by kind (cell_dress.js, ProteinsPart): what it was given, and a mesh of each shape to count.
  const proteins = (shapes, marks) => {
    const meshes = shapes.map((shape, which) => Object.assign(new THREE.InstancedMesh(shape, new THREE.MeshStandardMaterial(), marks.filter((mark) => mark.shape === which).length), { userData: { marks: marks.filter((mark) => mark.shape === which) } }));
    meshes.forEach((mesh) => keep(mesh, "proteins"));
    // Tens of thousands come as one mesh of their own (parts/proteins_crowd.js), added to the part.
    const add = (mesh) => keep(mesh, "proteins");
    return { shapes, marks, meshes, add, register: (surface) => surface, worn: new THREE.MeshStandardMaterial(), jobs: true, dim: 0 };
  };
  return { part, proteins, scale: part, known: (name) => capabilities.some((entity) => entity.part === name), neutral: (options = {}) => Object.assign(new THREE.MeshStandardMaterial(), { userData: { options, neutral: true } }), neutralPoints: () => new THREE.PointsMaterial(), neutralLine: () => new THREE.LineBasicMaterial(), illustrate: (object) => keep(object, "scenery"), scenery: (object, id) => keep(object, id), sprite: () => {} };
}

/** One species' cell and close-up in one size mode, built as the lens builds them. */
function built(id, mode, species = scene.species.find((item) => item.id === id), ribosomeRule = undefined) {
  const lens = planned(species);
  const kept = [];
  const cell = { shape: lens.levels.cell.shape, parts: species.cell.parts, has: lens.draws, neighbours: Boolean(lens.levels.tissue), notes: [], ribosomeRule };
  const handles = buildCell(stand("cell", kept), stand("studs", kept), mode, cell);
  handles.molecule = buildMolecules(stand("molecules", kept), mode, handles.frame, lens.draws);
  return { species, handles, kept, lens, nm: 0.001 / handles.frame.u };
}
/** A species as its file was before it named its proteins by kind: its cell to scale is then the picture that most cells have. */
function without(id) {
  const species = structuredClone(scene.species.find((item) => item.id === id));
  delete species.cell.parts.proteins?.kinds;
  return species;
}
const of = (kept, tag, zone = null) => kept.filter((entry) => entry.tag === tag && (!zone || entry.zone === zone)).map((entry) => entry.item);
const triangles = (item) => ((item.geometry.index ? item.geometry.index.count : item.geometry.attributes.position.count) / 3) * (item.isInstancedMesh ? item.count : (item.geometry.instanceCount ?? 1));
/** What a frame of the cell's stop draws: the cell and its studs, not the close-up. */
function cost(kept) {
  const drawn = kept.filter((entry) => entry.zone !== "molecules").map((entry) => entry.item);
  return {
    draws: drawn.length,
    triangles: Math.round(drawn.filter((item) => item.isMesh).reduce((sum, item) => sum + triangles(item), 0)),
    points: drawn.filter((item) => item.isPoints).reduce((sum, item) => sum + item.geometry.attributes.position.count, 0),
    segments: drawn.filter((item) => item.isLine).reduce((sum, item) => sum + item.geometry.attributes.position.count / (item.isLineSegments ? 2 : 1), 0),
  };
}

test("the rule is the same for every cell: a part is a shape where it covers two pixels at the cell's stop, and only a bacterium's molecules do", () => {
  for (const species of scene.species) {
    const lens = planned(species);
    assert.deepEqual(lens.modes, ["schematic", "real"], `${species.id}: both size modes`);
    const frame = cellFrame(lens.levels.cell.shape, lens.levels.tissue ? 0.04 : 0);
    const { pixel } = stopOf(frame);
    const small = BACTERIA.includes(species.id);
    assert.equal(TO_SCALE.ribosome / pixel >= 2, small, `${species.id}: ${pixel.toFixed(2)} nm a pixel at its stop`);
  }
  // The stop the rule reads is the stop the lens frames (cell.js, makeStops).
  const { handles } = built("ecoli", "real");
  assert.deepEqual(stopOf(handles.frame).size, [Math.min(96, Math.max(42, handles.frame.long * 1.3)), 31]);
  assert.ok(Math.abs(stopOf(handles.frame).pixel - 2.41) < 0.05, "E. coli's stop holds about 2.4 nm a pixel on a wide screen");
});

test("E. coli to scale: its envelope at the widths its file gives, from one open paper's numbers", () => {
  const { species, handles, kept, nm } = built("ecoli", "real");
  const envelope = species.cell.parts.envelope;
  assert.ok(handles.scale.fine);
  // The cell membrane's band at the cut is as thick as the file says.
  const flat = (item) => new THREE.Box3().setFromBufferAttribute(item.geometry.attributes.position).getSize(new THREE.Vector3()).y < 1e-9;
  const bands = of(kept, "membrane", "cell").filter((item) => item.isMesh && !item.isInstancedMesh && flat(item));
  assert.equal(bands.length, 2, "one band at the cut, in two pieces: the close-up's stretch and the rest");
  for (const piece of bands) {
    const band = piece.geometry.attributes.position, inner = new THREE.Vector3().fromBufferAttribute(band, 0), outer = new THREE.Vector3().fromBufferAttribute(band, band.count / 2);
    assert.ok(Math.abs(inner.distanceTo(outer) / nm - envelope.membrane_nm) < 0.05, `the membrane ${inner.distanceTo(outer) / nm} nm thick`);
  }
  // The wall and the outer membrane, each at its place: from the cell membrane's middle to each shell's middle.
  const outerAt = envelope.membrane_nm / 2 + envelope.between_nm + envelope.outer_nm / 2;
  const wallAt = envelope.membrane_nm / 2 + envelope.between_nm - envelope.wall_to_outer_nm - envelope.wall_nm / 2;
  assert.ok(Math.abs(handles.shells.outerGap / nm - outerAt) < 1e-6 && Math.abs(handles.shells.wallGap / nm - wallAt) < 1e-6, JSON.stringify(handles.shells));
  assert.ok(Math.abs(outerAt - 27.345) < 1e-9 && Math.abs(wallAt - 15.395) < 1e-9, "27.345 nm and 15.395 nm out");
  // Its threads start on their shells: the fimbriae on the outer membrane, as in the schematic picture.
  const fimbriae = of(kept, "scenery:appendage:1")[0], copy = new THREE.Matrix4(), start = new THREE.Vector3();
  fimbriae.getMatrixAt(0, copy);
  start.setFromMatrixPosition(copy);
  assert.ok(Math.abs(-handles.frame.inside(start) - handles.shells.outerGap) < 0.02, "a fimbria starts on the outer membrane");
  // The close-up shows the whole envelope, and says so.
  assert.match(handles.molecule.note, /inner membrane 5\.84 nm thick, the wall 6\.35 nm and the outer membrane 6\.87 nm/);
  assert.ok(handles.molecule.pored, "E. coli has channels: the close-up shows one");
  assert.ok(handles.molecule.view[1] / nm > 2 * outerAt, "the close-up is tall enough to hold the outer membrane");
});

test("each bacterium to scale: shapes at their sizes, the counts its file gives, dots for what is under two pixels", () => {
  for (const id of BACTERIA) {
    const { species, handles, kept, nm } = built(id, "real", without(id));
    const parts = species.cell.parts;
    assert.ok(handles.scale.fine, id);
    // Ribosomes: as the species' file measures them (each subunit's own size along its own axes), as many as before (those
    // kept below the cut), with fewer faces, wholly below the cut.
    const ribosomes = of(kept, "ribosomes").filter((item) => item.isInstancedMesh);
    const large = ribosomes[0];
    for (const [index, name] of [[0, "large"], [1, "small"]]) {
      const subunit = parts.ribosome[name], position = ribosomes[index].geometry.attributes.position, point = new THREE.Vector3();
      subunit.axes.forEach((axis, k) => {
        let low = Infinity, high = -Infinity;
        for (let vertex = 0; vertex < position.count; vertex++) {
          const along = point.fromBufferAttribute(position, vertex).dot(new THREE.Vector3(...axis));
          low = Math.min(low, along);
          high = Math.max(high, along);
        }
        assert.ok(Math.abs((high - low) / nm - subunit.across_nm[k]) < 0.01, `${id}: the ${name} subunit ${((high - low) / nm).toFixed(2)} nm along its axis ${k}, the file ${subunit.across_nm[k]}`);
      });
    }
    assert.equal(large.count, Math.round(parts.ribosomes * 0.6), id);
    assert.ok(triangles(ribosomes[0]) / large.count + triangles(ribosomes[1]) / ribosomes[1].count <= 130, `${id}: a ribosome of few faces`);
    const copy = new THREE.Matrix4(), at = new THREE.Vector3();
    for (let index = 0; index < large.count; index++) {
      large.getMatrixAt(index, copy);
      assert.ok(at.setFromMatrixPosition(copy).y < CUT, `${id}: each ribosome stands below the cut`);
    }
    // Pumps at their size: the close-up's three lobes, the largest 4.2 nm in radius.
    const lobes = of(kept, "pumps", "cell").find((item) => item.isInstancedMesh);
    lobes.getMatrixAt(0, copy);
    const scale = new THREE.Vector3(), turn = new THREE.Quaternion();
    copy.decompose(at, turn, scale);
    assert.ok(Math.abs(scale.x / nm - 4.2) < 1e-6, `${id}: a pump's lobe 4.2 nm in radius`);
    // Channels only where the species has them.
    assert.equal(of(kept, "channels", "cell").length > 0, id === "ecoli", id);
    assert.equal(handles.molecule.pored, id === "ecoli", id);
    if (id !== "ecoli") assert.match(handles.molecule.note, /the pump 8\.4 nm across/);
    // Small molecules and ions are dots: under two pixels at the stop.
    for (const tag of ["atp", "extracellular", "cytoplasm"]) assert.ok(of(kept, tag).some((item) => item.isPoints), `${id}: ${tag} as dots`);
    // The chromosome: a fine line, only in the slab under the cut, and its words say how much of it.
    const line = of(kept, "chromatin").find((item) => item.isLineSegments);
    const position = line.geometry.attributes.position, point = new THREE.Vector3();
    for (let index = 0; index < position.count; index++) {
      point.fromBufferAttribute(position, index);
      assert.ok(point.y <= CUT + 1e-9 && point.y >= CUT - TO_SCALE.slab * nm - 1e-9, `${id}: the chromosome in the slab`);
    }
    const [[label, words]] = handles.structures.chromatin;
    assert.equal(label, "Drawn");
    assert.match(words, /^A fine line, in a slab 10 nm deep under the cut/);
    assert.ok(words.includes(`${parts.chromosome_kbp.toLocaleString("en-US")} kbp`) && /the picture's choice\.$/.test(words), words);
  }
});

test("a bacterium's ribosomes: as measured, each the same, at one stated factor in each mode; in the schematic picture enlarged with the proteins and fewer, or at their own size by the other rule", () => {
  assert.equal(RIBOSOME_RULE, "with the proteins");
  const copy = new THREE.Matrix4(), at = new THREE.Vector3(), turn = new THREE.Quaternion(), scale = new THREE.Vector3();
  for (const id of BACTERIA) {
    const species = without(id);
    const parts = species.cell.parts, kept = Math.round(parts.ribosomes * 0.6);
    for (const [mode, rule] of [["real", undefined], ["schematic", undefined], ["schematic", "at their own size"]]) {
      const { kept: drawnParts, handles, nm } = built(id, mode, species, rule);
      const factor = mode === "real" ? 1 : RIBOSOME_RULES[rule || RIBOSOME_RULE](enlargementOf("schematic", handles.frame.u));
      assert.equal(handles.scale.ribosome.factor, factor, `${id} ${mode}: the layout states the factor once`);
      const [large, small] = of(drawnParts, "ribosomes").filter((item) => item.isInstancedMesh);
      // As many as fill the share of the cell that the kept ones fill at their own size.
      assert.equal(large.count, Math.max(1, Math.round(kept / factor ** 3)), `${id} ${mode} ${rule || ""}`);
      // The large subunit's own size along its first axis, times the factor; every copy the same size, only turned.
      const position = large.geometry.attributes.position, point = new THREE.Vector3(), axis = new THREE.Vector3(...parts.ribosome.large.axes[0]);
      let low = Infinity, high = -Infinity;
      for (let vertex = 0; vertex < position.count; vertex++) {
        const along = point.fromBufferAttribute(position, vertex).dot(axis);
        low = Math.min(low, along);
        high = Math.max(high, along);
      }
      assert.ok(Math.abs((high - low) / nm - parts.ribosome.large.across_nm[0] * factor) < 0.01 * factor, `${id} ${mode}: ${(high - low) / nm} nm`);
      for (let index = 0; index < large.count; index++) {
        large.getMatrixAt(index, copy);
        copy.decompose(at, turn, scale);
        assert.ok(Math.abs(scale.x - 1) < 1e-5 && Math.abs(scale.y - 1) < 1e-5 && Math.abs(scale.z - 1) < 1e-5, `${id} ${mode}: no copy scaled at random`);
      }
      // Few faces where the file's whole count is drawn; enlarged and few, as many as look round at that size.
      const faces = (triangles(large) + triangles(small)) / large.count;
      assert.ok(factor <= 1.05 ? faces <= 130 : faces >= 600, `${id} ${mode}: ${faces} triangles a ribosome`);
      // On a string, neighbours never meet: no two copies of the particle closer than twice the farthest it reaches from its middle.
      let reach = 0;
      for (const item of [large, small]) {
        const vertices = item.geometry.attributes.position;
        for (let vertex = 0; vertex < vertices.count; vertex++) reach = Math.max(reach, point.fromBufferAttribute(vertices, vertex).length());
      }
      const said = handles.structures.ribosomes[0][1];
      const strung = Number((said.match(/ (\d+) of them in \d+ strings/) || [0, 0])[1]);
      const middles = [];
      for (let index = large.count - strung; index < large.count; index++) {
        large.getMatrixAt(index, copy);
        middles.push(new THREE.Vector3().setFromMatrixPosition(copy));
      }
      for (let i = 0; i < middles.length; i++) for (let j = i + 1; j < middles.length && Math.floor(j / 5) === Math.floor(i / 5); j++) assert.ok(middles[i].distanceTo(middles[j]) >= 2 * reach * 0.999, `${id} ${mode}: two on a string meet`);
      assert.match(said, new RegExp(`entry ${parts.ribosome.entry}`), `${id} ${mode}: the panel names the entry`);
      if (factor > 1.05) assert.match(said, /enlarged [\d.]+ times, as the membrane's proteins are here, so fewer are drawn/);
      if (mode === "schematic" && factor <= 1.05) assert.match(said, /At their own size/);
    }
  }
});

test("the crowd of proteins: in the slab under the cut, at the density the file's numbers give, as scenery that cannot be chosen", () => {
  for (const id of ["syn3a", "mpneumoniae"]) {
    const { species, handles, kept, nm } = built(id, "real", without(id));
    const { count, membrane = 0 } = species.cell.parts.proteins;
    const crowd = handles.crowd;
    assert.equal(crowd.count, count);
    assert.equal(crowd.loose, Math.round((count - membrane) * crowd.share), `${id}: the slab's share of the cell's volume`);
    assert.equal(crowd.held, Math.round(membrane * crowd.ring), `${id}: the slab's ring of membrane`);
    assert.ok(crowd.share > 0.02 && crowd.share < 0.1, `${id}: a thin slab holds a small share (${crowd.share})`);
    // Drawn as neutral marks through the scenery, never as a part of the map.
    const marks = of(kept, "scenery").find((item) => item.isInstancedMesh && item.geometry.type === "IcosahedronGeometry");
    assert.equal(marks.count, crowd.loose + crowd.held);
    assert.ok(marks.material.userData.neutral, `${id}: neutral scenery`);
    assert.ok(Math.abs(marks.geometry.parameters.radius / nm - TO_SCALE.protein / 2) < 1e-9, `${id}: each about 5 nm across`);
    const copy = new THREE.Matrix4(), at = new THREE.Vector3();
    for (let index = 0; index < marks.count; index++) {
      marks.getMatrixAt(index, copy);
      at.setFromMatrixPosition(copy);
      assert.ok(at.y < CUT && at.y > CUT - TO_SCALE.slab * nm, `${id}: in the slab`);
    }
  }
  // Syn3A's membrane proteins are counted from its shelves; a slab of its cut face holds about 190 of 7,685.
  assert.ok(Math.abs(built("syn3a", "real", without("syn3a")).handles.crowd.held - 189) < 5);
});

/** How many faces a closed shape has, its volume, and how far it reaches from its middle. */
function measureOf({ index, attributes: { position } }) {
  const [a, b, c] = [0, 1, 2].map(() => new THREE.Vector3());
  let volume = 0, reach = 0;
  for (let at = 0; at < index.count; at += 3) {
    [a, b, c].forEach((point, k) => point.fromBufferAttribute(position, index.getX(at + k)));
    volume += a.dot(b.cross(c)) / 6;
  }
  for (let at = 0; at < position.count; at++) reach = Math.max(reach, a.fromBufferAttribute(position, at).length());
  return { faces: index.count / 3, volume, reach };
}

// 0.6 s, two builds: the placement's own promises, which no picture shows, and that no species is named in the code.
test("a cell whose file names its proteins by kind: each kind by its copies, sized by its length, apart from one another and from the ribosomes the slab touches", () => {
  // Another species, given kinds that are made up: the same picture, by the same rule.
  const other = without("mpneumoniae"), made = [["one", 40000, 150, "a", "inside"], ["two", 20000, 600, "b", "inside"], ["three", 6000, 300, "a", "in"], ["four", 1500, 250, "other", "outside"], ["five", 3, 900, "b", "not known"]];
  other.cell.parts.proteins.kinds = { jobs: ["a", "b", "other"].map((id) => ({ id, label: `Job ${id}` })), columns: ["name", "copies", "length", "job", "side"], rows: made, of: 6, no_estimate: 1, sources: [] };
  for (const [id, species] of [["syn3a", undefined], ["mpneumoniae", other]]) {
    const { species: { cell: { parts } }, handles, kept, nm } = built(id, "real", species);
    const { crowd } = handles, { rows } = parts.proteins.kinds, copies = (list) => list.reduce((sum, row) => sum + row[1], 0);
    // As many as the slab's share of the cell and of its membrane holds, and every one of them found a place.
    const held = rows.filter((row) => inMembrane(row[4])), loose = rows.filter((row) => !inMembrane(row[4]));
    assert.equal(crowd.held, Math.round(copies(held) * crowd.ring), id);
    assert.equal(crowd.loose, Math.round(copies(loose) * crowd.share), id);
    assert.equal(crowd.held + crowd.loose, crowd.wanted, `${id}: none dropped for want of room`);
    assert.ok(crowd.marks.every((mark, index) => inMembrane(mark.kind[4]) === index < crowd.held), `${id}: each on its own side`);
    // By lot in proportion to the copies: the ten kinds with the most copies are in the slab as chance would have them.
    for (const row of [...loose].sort((a, b) => b[1] - a[1]).slice(0, 10)) {
      const due = row[1] * crowd.share, there = crowd.marks.filter((mark) => mark.kind === row).length;
      assert.ok(Math.abs(there - due) <= 4 * Math.sqrt(due) + 1, `${id}: ${there} of ${row[0]}, where its copies make ${due.toFixed(1)}`);
    }
    // The ribosomes the slab touches, as the file measures them, uneven but no larger or smaller.
    const ribosomes = of(kept, "ribosomes").filter((item) => item.isInstancedMesh), [large] = ribosomes, placed = [], matrix = new THREE.Matrix4();
    for (let index = 0; index < large.count; index++) {
      large.getMatrixAt(index, matrix);
      const position = new THREE.Vector3(), turn = new THREE.Quaternion(), size = new THREE.Vector3();
      matrix.decompose(position, turn, size);
      placed.push({ position, back: turn.invert() });
      assert.ok(position.y < CUT + 6 * nm && position.y > CUT - (TO_SCALE.slab + 16) * nm, `${id}: a ribosome the slab touches`);
    }
    assert.ok(large.count >= 10 && large.count < parts.ribosomes * 0.3, `${id}: ${large.count} of ${parts.ribosomes}`);
    assert.equal(large.count, crowd.ribosomes.wanted, `${id}: every ribosome found a place`);
    const subunits = ["large", "small"].map((name, index) => {
      const { axes, across_nm: across, centre_nm } = parts.ribosome[name], { geometry } = ribosomes[index], point = new THREE.Vector3();
      const own = axes.map((axis) => new THREE.Vector3(...axis)), half = across.map((value) => value / 2), centre = new THREE.Vector3(...centre_nm);
      for (const { attributes: { position } } of [geometry, geometry.userData.finer()]) {
        const points = Array.from({ length: position.count }, (_, vertex) => own.map((axis) => point.fromBufferAttribute(position, vertex).divideScalar(nm).sub(centre).dot(axis)));
        for (const k of [0, 1, 2]) assert.ok(Math.abs(Math.max(...points.map((at) => at[k])) - Math.min(...points.map((at) => at[k])) - across[k]) < 0.01, `${id}: the ${name} subunit along its axis ${k}`);
        // Its lumps, at Standard and finer, stay within the room that its neighbours leave them (PROUD_LUMP, parts/proteins.js).
        assert.ok(points.every((at) => fromEllipsoid(point.set(...at), half) < 0.8), `${id}: the ${name} subunit's lumps`);
      }
      return { own, half, centre };
    });
    // Above Standard each has more faces and is the same thing: its volume, and no farther out than what the places were kept clear for.
    for (const { geometry } of [...crowd.part.meshes, ...ribosomes]) {
      const plain = measureOf(geometry), fine = measureOf(geometry.userData.finer());
      assert.ok(fine.faces >= 4 * plain.faces && Math.abs(fine.volume / plain.volume - 1) < 0.02 && fine.reach < plain.reach * 1.01, `${id}: ${JSON.stringify([plain, fine])}`);
    }
    // Every protein: its size, in the slab, and clear of the others and of the ribosomes.
    const { marks } = crowd, at = new THREE.Vector3();
    marks.forEach((mark, index) => {
      assert.ok(Math.abs(mark.radius / nm - acrossOf(mark.kind[2]) / 2) < 1e-9, `${id}: ${mark.kind[0]} as large as its length makes it`);
      assert.ok(mark.position.y + mark.radius < CUT && mark.position.y - mark.radius > CUT - TO_SCALE.slab * nm, `${id}: ${mark.kind[0]} in the slab`);
      for (let next = index + 1; next < marks.length; next++) assert.ok(marks[next].position.distanceTo(mark.position) > marks[next].radius + mark.radius, `${id}: ${mark.kind[0]} and ${marks[next].kind[0]} meet`);
      for (const { position, back } of placed) for (const { own, half, centre } of subunits) {
        if (at.copy(mark.position).sub(position).length() > 20 * nm) continue;
        at.applyQuaternion(back).divideScalar(nm).sub(centre);
        assert.ok(fromEllipsoid(new THREE.Vector3(...own.map((axis) => at.dot(axis))), half) > mark.radius / nm, `${id}: ${mark.kind[0]} in a ribosome`);
      }
    });
    assert.ok(!of(kept, "scenery").some((item) => item.isInstancedMesh && item.geometry.type === "IcosahedronGeometry"), `${id}: no grey marks beside them`);
    // What the page says: the key while the picture wears its colours, and a protein's own words.
    const lens = { species: { ...scene.species.find((item) => item.id === id), cell: { parts } }, cells: { real: handles }, sizeMode: "real", selected: null, model: { get: () => null } };
    const key = proteinKey(lens), [mesh] = crowd.part.meshes;
    assert.deepEqual(key.rows.map((row) => row.label), parts.proteins.kinds.jobs.map((job) => job.label), id);
    assert.equal(new Set(key.rows.map((row) => row.token)).size, key.rows.length, `${id}: a colour each`);
    assert.equal(key.ribosomes.count, `about ${parts.ribosomes.toLocaleString("en-US")}, counted`);
    mesh.userData.met = 3;
    assert.equal(proteinNamed(lens, { id: null, object: mesh }).name, mesh.userData.marks[3].kind[0], id);
    assert.equal(proteinKey({ ...lens, selected: "scale.cell" }), null);
    crowd.part.dim = 1;
    assert.deepEqual([proteinKey(lens), proteinNamed(lens, { id: null, object: mesh })], [null, null], `${id}: neither while they step back`);
    Object.assign(crowd.part, { dim: 0, seen: false });
    assert.equal(proteinKey(lens), null, `${id}: no key where none is in sight`);
  }
  // Neither does a cell of two membranes, whose slab holds tens of thousands (parts/proteins_many.js): one mesh, a ball for each protein.
  // Its two shells and what lies between them are places of their own, and its copies stand for a larger cell than the one drawn.
  {
    const { species: { cell: { parts } }, handles: { crowd, frame }, kept, nm } = built("ecoli", "real"), { proteins: { kinds, counted_in: grown }, envelope } = parts, { at, kind, count, wanted, placed, steps, machine, machines } = crowd.many;
    const outerAt = envelope.membrane_nm / 2 + envelope.between_nm + envelope.outer_nm / 2, sides = ["in", "outer", "on outer", "between", "outside", "inside", "not known"], sideOf = kinds.rows.map((row) => row[4]);
    assert.ok(count > 60000 && at.length === 4 * count && kind.length === count, `${count} stand`);
    assert.ok(steps < 10 * count, `${steps} places tried`); // and it ends: a page that looked for room without end would stand still
    const layout = makeLayout("real", { shape: scene.species.find((item) => item.id === "ecoli").levels[1].shape, parts, has: () => true, neighbours: false, notes: [] }), core = { at: layout.coreAt, radius: layout.coreRadius, reach: layout.coreReach };
    // In pieces, however long one looks for room: no more than some 2,000 places in one, each asked of the cell at most three times.
    {
      let asked = 0, most = 0;
      const env = { ...layout, cut: CUT, core, inside: (spot) => (asked++, layout.inside(spot)) }, list = proteinsInMany(env, kinds, crowd.ribosomes);
      for (let step = list.next(); ; step = list.next()) {
        most = Math.max(most, asked);
        asked = 0;
        if (step.done) break;
      }
      assert.ok(most <= 6100, `${most} questions in one piece`);
    }
    // As dense inside as the cell that was counted: its copies over its volume, less what its envelope takes (some 11 in a hundred).
    const inner = (where) => kinds.rows.reduce((sum, row) => sum + (where.includes(row[4]) ? row[1] : 0), 0), ring = frame.outline.ring(0, CUT, 16), area = Math.abs(ring.reduce((sum, a, i) => { const b = ring[(i + 1) % ring.length]; return sum + a.x * b.z - b.x * a.z; }, 0)) / 2 / nm ** 2;
    const dense = (wanted.inside + wanted["not known"]) / (area * 10 * 1e-9), counted = inner(["inside", "not known"]) / grown.volume_um3;
    assert.ok(dense / counted > 1.08 && dense / counted < 1.16, `${dense} in a cubic micrometre, where ${counted} were counted`);
    for (const side of sides) assert.ok(placed[side] === wanted[side] || (side === "outer" && placed[side] > 0.75 * wanted[side]), `${side}: ${placed[side]} of ${wanted[side]}`);
    // The machines whose chains stand together: each chain as far from the others as the published entry has them; as many as their scarcest chain makes up; the
    // polymerases' middles within the region that the chromosome fills and the ribosomes' outside it.
    const unit = new Uint32Array(count), region = nucleoidOf({ ...layout, core }), found = {};
    let units = 0, off = 0;
    for (let index = 0; index < count && machine[index]; ) {
      const { id, chains, reach } = machines[machine[index] - 1], place = (one) => new THREE.Vector3().fromArray(at, 4 * (index + one)), middle = chains.reduce((sum, _, one) => sum.add(place(one)), new THREE.Vector3()).divideScalar(chains.length);
      units++;
      chains.forEach((chain, one) => {
        unit[index + one] = units;
        if (Math.abs(place(one).distanceTo(place(0)) - chain.at.distanceTo(chains[0].at)) > 1e-3 * nm || kind[index + one] !== chain.kind || place(one).y + chain.radius > CUT + PROUD * reach) off++;
      });
      if (id === "rna-polymerase" && !region.holds(middle.multiplyScalar(0.98))) off++;
      found[id] = (found[id] ?? 0) + 1;
      index += chains.length;
    }
    assert.deepEqual([off, found], [0, Object.fromEntries(machines.map((item) => [item.id, item.wanted]))]);
    assert.deepEqual(kinds.together.map((item) => [item.id, item.copies]), [["rna-polymerase", 8190], ["chaperonin", 3750], ["clpxp", 695], ["dna-gyrase", 1235], ["lon", 640], ["porin-f", 14533], ["porin-c", 20866]]);
    assert.ok(crowd.ribosomes.placed.length > 600 && crowd.ribosomes.placed.every((item) => !region.holds(item.position)), "the ribosomes round the chromosome");
    // Every ball: its size, in the slab, in its own place, and no two meet but those of one machine (sorted along x, each is asked of those within its reach).
    const order = Uint32Array.from({ length: count }, (_, index) => index).sort((a, b) => at[4 * a] - at[4 * b]), point = new THREE.Vector3(), widest = at.reduce((most, value, o) => (o % 4 === 3 ? Math.max(most, value) : most), 0);
    let wrong = 0, meet = 0, astray = 0;
    order.forEach((index, turn) => {
      const o = 4 * index, radius = at[o + 3], out = -frame.inside(point.fromArray(at, o)) / nm, r = radius / nm, side = sideOf[kind[index]];
      if (Math.abs(r - acrossOf(kinds.rows[kind[index]][2]) / 2) > 1e-3 || (!unit[index] && (point.y + radius > CUT + 1e-6 || point.y - radius < CUT - 10.001 * nm))) wrong++;
      const there = { in: Math.abs(out) < 0.1, outer: Math.abs(out - outerAt) < (unit[index] ? 0.3 : 0.1), "on outer": out > envelope.membrane_nm / 2 + r && out < outerAt, between: out - r > envelope.membrane_nm / 2 - 0.1 && out + r < outerAt - envelope.outer_nm / 2 + 0.1, outside: out > outerAt }[side] ?? out + r < -envelope.membrane_nm / 2 + 0.1;
      if (!there) astray++;
      for (let next = turn + 1; next < count; next++) {
        const other = 4 * order[next];
        if (at[other] - at[o] > radius + widest) break;
        if (unit[index] && unit[index] === unit[order[next]]) continue;
        if (Math.hypot(at[other] - at[o], at[other + 1] - at[o + 1], at[other + 2] - at[o + 2]) < (radius + at[other + 3]) * 0.9999) meet++;
      }
    });
    assert.deepEqual({ wrong, meet, astray }, { wrong: 0, meet: 0, astray: 0 });
    // The pointer finds the ball nearest to it, and the page says whose it is and where it stands.
    const [mesh] = crowd.part.meshes, lens = { species: { ...scene.species.find((item) => item.id === "ecoli"), cell: { parts } }, cells: { real: { crowd } }, sizeMode: "real", selected: null, model: { get: () => null } }, first = sideOf.length && kind.findIndex((row) => sideOf[row] === "between");
    const over = new THREE.Vector3(at[4 * first], CUT + 1, at[4 * first + 2]), hits = [];
    mesh.updateMatrixWorld(true);
    mesh.raycast(new THREE.Raycaster(over, new THREE.Vector3(0, -1, 0)), hits);
    assert.equal(hits.length, 1);
    const named = proteinNamed(lens, { id: null, object: mesh }), topmost = Math.max(...Array.from(kind, (_, index) => (Math.hypot(at[4 * index] - over.x, at[4 * index + 2] - over.z) < at[4 * index + 3] ? at[4 * index + 1] + Math.sqrt(at[4 * index + 3] ** 2 - (at[4 * index] - over.x) ** 2 - (at[4 * index + 2] - over.z) ** 2) : -Infinity)));
    assert.ok(Math.abs(hits[0].point.y - topmost) < 1e-4 && named.name === kinds.rows[kind[mesh.userData.marks[0].index]][0], JSON.stringify(named.name));
    assert.ok(["Between the two membranes", "On the outer membrane's inner face"].includes(named.where), named.where);
    // The one that stands highest is a chain of a machine that stands whole: the page says which, and by whose structure.
    const high = Array.from(kind, (_, index) => at[4 * index + 1] + at[4 * index + 3]).reduce((best, value, index, all) => (value > all[best] ? index : best), 0);
    mesh.raycast(new THREE.Raycaster(new THREE.Vector3(at[4 * high], CUT + 1, at[4 * high + 2]), new THREE.Vector3(0, -1, 0)), []);
    assert.match(proteinNamed(lens, { id: null, object: mesh }).stands, /^In one (GroEL with GroES|RNA polymerase|ClpXP protease|DNA gyrase|Lon protease) \(.*\), where Protein Data Bank entry [0-9A-Z]{4} has it$/);
    assert.equal(named.stands, undefined, "one that stands singly says nothing of a machine");
    // One triangle a protein, and in its own light a ball's mean colour over what the cell's stop sees of it, high and low in the slab alike, is near the key's.
    assert.ok(mesh.geometry.instanceCount === count && mesh.geometry.attributes.position.count === 3 && mesh.geometry.attributes.ball.array === at, "one triangle each");
    const { uniforms, vertexShader, fragmentShader } = mesh.material;
    for (const name of Object.keys(uniforms)) assert.match(vertexShader + fragmentShader, new RegExp(`uniform \\w+ ${name}\\b`), `${name} is declared: else no ball is drawn, and only the page's log says so`);
    let seen = 0, tried = 0;
    for (const sun = new THREE.Vector3(40, 90, 55).normalize(), eye = new THREE.Vector3(0.4, 0.75, 0.75).normalize(); tried < 20000; tried++) {
      const facing = new THREE.Vector3(...[0.618034, 0.754878, 0.569840].map((step) => ((tried * step) % 1) * 2 - 1)), day = 0.5 + 0.5 * facing.normalize().dot(sun), turnedTo = facing.dot(eye);
      if (turnedTo > 0) seen += turnedTo * (LIGHT.shade + (LIGHT.sunny - LIGHT.shade) * day * day);
    }
    const mean = ((seen * 4) / tried) * ((1 + LIGHT.deep) / 2);
    assert.ok(mean > 0.9 && mean < 1.05, `a ball is ${mean} as bright as the key`);
    const key = proteinKey(lens);
    assert.equal(key.ribosomes.count, "about 28,500");
    assert.match(key.lead, /one K-12 BW25113 cell$/);
    assert.ok(key.words.length <= 251, "in a window of 1440 by 900 the key has seven lines for its words over the Scale card, and shows none of them where they take more");
    assert.match(key.words, /2,621 of the 4,403 kinds have no estimate and are left out\..*Other studies count fewer\.$/);
    assert.ok(!of(kept, "scenery").some((item) => item.isInstancedMesh && item.geometry.type === "IcosahedronGeometry"), "no grey marks beside them");
  }
  // Colour says one thing at a time.
  const calm = { colourBy: "biology" };
  assert.ok(jobsShow(calm));
  for (const said of [{ colourBy: "status" }, { flux: { flowing: true } }, { machine: { open: "ribosome" } }, { stagePlayer: { playing: true } }]) assert.ok(!jobsShow({ ...calm, ...said }), JSON.stringify(said));
});

test("the schematic picture of a bacterium stays as it was, but for its ribosomes: enlarged with the proteins, few, and round", () => {
  for (const id of BACTERIA) {
    const { handles, kept } = built(id, "schematic");
    assert.ok(!handles.scale.fine, `${id}: the schematic picture is not drawn to scale`);
    assert.ok(handles.crowd === null, `${id}: no crowd`); // never `equal` on something built: to say how it differs, Node writes all of it out, tens of gigabytes
    assert.ok(of(kept, "chromatin").some((item) => item.geometry.type === "TubeGeometry"), `${id}: the chromosome a thread, as before`);
    const ribosomes = of(kept, "ribosomes").filter((item) => item.isInstancedMesh);
    const factor = handles.scale.ribosome.factor;
    assert.ok(factor > 1.05 ? triangles(ribosomes[0]) / ribosomes[0].count >= 300 : triangles(ribosomes[0]) / ribosomes[0].count <= 80, `${id}: the large subunit's faces at ${factor.toFixed(2)} times`);
  }
});

test("what a frame costs at the cell's stop: draw calls and triangles under a ceiling, in each mode", () => {
  // The ceilings stand a little above what each draws on 17 November 2026; the human cell's own (about 125 draws, 0.39 million triangles) for scale.
  const CEILINGS = {
    "ecoli/schematic": { draws: 80, triangles: 850000, points: 0, segments: 1000 },
    // Its proteins by kind, one triangle each at every level and drawn twice (parts/proteins_crowd.js), are 129,000 of it; its ribosomes 330,000.
    "ecoli/real": { draws: 105, triangles: 700000, points: 12000, segments: 12000 },
    "syn3a/schematic": { draws: 70, triangles: 200000, points: 0, segments: 1000 },
    // Its proteins by kind, 180 triangles each at Standard, are most of it (379,000), and the ribosomes among them about 100,000.
    "syn3a/real": { draws: 90, triangles: 620000, points: 12000, segments: 6000 },
    "mpneumoniae/schematic": { draws: 70, triangles: 500000, points: 0, segments: 1000 },
    "mpneumoniae/real": { draws: 90, triangles: 300000, points: 12000, segments: 12000 },
  };
  for (const [key, ceiling] of Object.entries(CEILINGS)) {
    const [id, mode] = key.split("/");
    const spent = cost(built(id, mode).kept);
    for (const [what, most] of Object.entries(ceiling)) assert.ok(spent[what] <= most, `${key}: ${what} ${spent[what]}, above ${most}`);
  }
});

test("the card says in a short line what each mode draws of a bacterium, its panel says it in full, and a large cell's card keeps its words", () => {
  const made = new Map(), once = (id, mode) => made.get(id + mode) || made.set(id + mode, built(id, mode).handles).get(id + mode);
  const lensOf = (id, mode) => {
    const schematic = once(id, "schematic"), real = once(id, "real");
    return { ...planned(scene.species.find((item) => item.id === id)), cells: { schematic, real }, sizeMode: mode };
  };
  const note = (id, mode) => CellLens.prototype.sizeNote.call({ ...lensOf(id, mode), sizeWords: CellLens.prototype.sizeWords });
  const said = (id) => Object.fromEntries(CellLens.prototype.sizeWords.call(lensOf(id, "real")).drawn);
  // The card: one short line, at most about a hundred letters with its link, so that it shows whole (tools/check_species.mjs holds what shows).
  for (const id of BACTERIA) for (const mode of ["schematic", "real"]) {
    const { text, more, open } = note(id, mode);
    assert.ok(text.length <= 90 && open === "scale.cell" && more === "What each mode draws", `${id} ${mode}: ${text}`);
  }
  assert.equal(note("ecoli", "schematic").text, "Enlarged to be seen: membrane about 5 times, proteins and ribosomes about 6.");
  assert.equal(note("syn3a", "schematic").text, "Enlarged to be seen: the membrane, its proteins and ribosomes about twice their size.");
  assert.equal(note("mpneumoniae", "schematic").text, "Enlarged to be seen: in a cell this thin, only the small molecules.");
  assert.equal(note("ecoli", "real").text, "To scale, a cell about 1 µm across; small molecules are dots.");
  assert.equal(note("syn3a", "real").text, "To scale, a cell about 400 nm across; small molecules are dots.");
  // The panel: nothing of the longer words is dropped.
  assert.match(said("ecoli").Schematic, /membrane is drawn about 5 times as thick as it is and its proteins about 6 times their size/);
  assert.match(said("syn3a").Schematic, /membrane is drawn about twice as thick as it is and its proteins about twice their size/);
  assert.match(said("mpneumoniae").Schematic, /near their own size.*The two pictures differ mainly in the crowd of proteins and the small molecules\./);
  assert.match(said("ecoli")["To scale"], /two membranes and its wall at the widths one paper measured, its channels 7\.4 nm and its pumps 8\.4 nm across, its ribosomes as the viewer measured it from the Protein Data Bank's entry 7K00, about 26 by 21 by 17 nm, its flagella and type 1 fimbriae as its file gives them\./);
  assert.match(said("syn3a")["To scale"], /its ribosomes as the ribosome of Escherichia coli, as the viewer measured it from the Protein Data Bank's entry 7K00/);
  assert.match(said("ecoli").Schematic, /its ribosomes enlarged as its proteins are, and so fewer/);
  assert.match(said("ecoli")["In a slab under the cut, to scale"], /[\d,]+ proteins of 1,\d{3} kinds stand there, one ball for each: none stands for others\./);
  assert.match(said("ecoli")["Whose copies"], /one K-12 BW25113 cell of 3\.2 µm³, 3 by 1\.4 µm, grown in a minimal medium \(M9\) with 0\.5% glucose/);
  assert.match(said("ecoli")["Sources that differ"], /^Of the 7 studies .* this one counts the most: they give from about 95,000 to 11 million proteins in a cell.*So the slice may be drawn too full\. .*Arike and others \(2012\).*Wiśniewski and Rakus \(2014\)/);
  assert.match(said("ecoli")["Left out"], /^2,621 of the 4,403 kinds.* of the 2,291 that belong in the outer membrane found no room, standing singly\./);
  assert.match(said("ecoli")["Machines that stand whole"], /\d+ RNA polymerases \(two alpha chains, beta and beta'; entry 6P1K\).*There are as many as the scarcest of its chains makes up/);
  assert.match(said("ecoli")["Round the chromosome"], /^The ribosomes stand outside the region that the chromosome fills, and the RNA polymerases inside it, as seen in growing cells \(Zhu, Mustafi and Weisshaar \(2020\)\)\./);
  assert.match(said("ecoli")["Ribosomes in the slice"], /about 28,500 copies in that cell, at the median of 52 of them\. The 6,800 of the species' file, from another source/);
  assert.match(said("syn3a")["To scale"], /its membrane a textbook 4\.5 nm thick, its pumps 8\.4 nm across/);
  assert.match(said("syn3a")["In a slab under the cut, to scale"], /2,106 proteins of 302 kinds stand there: the slice's share of the 60,400 that the estimates of 380 kinds come to/);
  assert.match(said("syn3a")["Left out"], /^27 of the 455 kinds, which have no estimate\. The ribosome's own 52 kinds too: the ribosomes hold them\. 4 kinds whose side/);
  assert.match(said("syn3a")["Proteins estimated, ribosomes counted"], /about 280 copies at the median, where 503 or 684 ribosomes were counted in the tomograms of one small cell\. The picture takes the 500 /);
  assert.match(said("mpneumoniae")["In a slab under the cut, to scale"], /: of its 120,700 protein molecules, 7,649 stand there\./);
  const human = { cells: { schematic: built("human", "schematic").handles, real: built("human", "real").handles }, sizeMode: "real" };
  assert.equal(CellLens.prototype.sizeNote.call({ ...human, sizeWords: CellLens.prototype.sizeWords }), null);
});

test("a channel's and a pump's words follow their shapes: one size each, read by the close-up, the cut edge, the skin and the words", () => {
  assert.deepEqual([CHANNEL.across, PUMP.across, TO_SCALE.channel, TO_SCALE.pump], [7.4, 8.4, 7.4, 8.4]);
  for (const id of ["ecoli", "syn3a", "human"]) {
    const { handles, kept, nm } = built(id, "real");
    const close = of(kept, "channels", "molecules").find((item) => item.isInstancedMesh);
    if (close) {
      const { radius, length } = close.geometry.parameters;
      assert.ok(Math.abs(radius / nm - CHANNEL.wall) < 1e-9 && Math.abs((length + 2 * radius) / nm - CHANNEL.length) < 1e-9, `${id}: the close-up's channel walls`);
    }
    const lobes = [...of(kept, "pumps", "molecules")].filter((item) => item.isMesh && !item.isInstancedMesh).map((item) => item.geometry.parameters.radius / nm);
    assert.ok(Math.abs(Math.max(...lobes) * 2 - PUMP.across) < 1e-9, `${id}: the close-up's pump, ${PUMP.across} nm across`);
    if (handles.scale.fine) {
      assert.match(handles.molecule.note, id === "ecoli" ? /inner membrane 5\.84 nm thick/ : new RegExp(`the pump ${PUMP.across} nm across`));
      const ring = of(kept, "channels", "studs").find((item) => item.geometry.type === "TorusGeometry");
      if (ring) assert.ok(Math.abs((ring.geometry.parameters.radius + ring.geometry.parameters.tube) * 2 / nm - CHANNEL.across) < 1e-9, `${id}: a ring on the skin as wide as the channel`);
      const dome = of(kept, "pumps", "studs").find((item) => item.isInstancedMesh);
      assert.ok(Math.abs((dome.geometry.parameters.radius * 2) / nm - PUMP.across) < 1e-9, `${id}: a dome on the skin as wide as the pump`);
    }
  }
});

test("to scale, the close-up's stretch of the cut gives way to the close-up as the camera comes to it, so the membrane is drawn once there; the rest of the cut stays", () => {
  const flat = (item) => item.isMesh && !item.isInstancedMesh && (item.geometry.computeBoundingBox(), item.geometry.boundingBox.max.y - item.geometry.boundingBox.min.y < 1e-9);
  const giving = (items) => items.filter((item) => item.material.userData.dust === true).length;
  for (const id of BACTERIA) {
    const { kept, nm, handles } = built(id, "real");
    const bands = of(kept, "membrane", "cell").filter(flat), lines = of(kept, "membrane", "cell").filter((item) => item.isLine);
    assert.ok(bands.length === 2 && giving(bands) === 1, `${id}: the band in two pieces, one of which gives way`);
    assert.ok(lines.length === 2 && giving(lines) === 1, `${id}: and its line`);
    // The piece that gives way lies along the close-up's stretch, about 150 nm of the cut, round the close-up's middle.
    const away = bands.find((item) => item.material.userData.dust === true);
    away.geometry.computeBoundingSphere();
    const middle = handles.molecule.centre;
    assert.ok(away.geometry.boundingSphere.center.distanceTo(middle) / nm < 20 && away.geometry.boundingSphere.radius / nm < 80, `${id}: about the close-up`);
  }
  const shells = of(built("ecoli", "real").kept, "scenery", "cell").filter(flat);
  assert.ok(shells.length === 4 && giving(shells) === 2, "E. coli's wall and outer membrane at the cut: the close-up's stretch of each gives way");
  // A large cell's cut is as it was.
  assert.ok(of(built("human", "real").kept, "membrane", "cell").every((item) => item.material.userData.dust !== true));
});

test("a species' file may keep a capability out of its picture for now: the bacteria's molecular machines are not drawn, and taking the flag out draws them again", () => {
  for (const id of BACTERIA) {
    const species = scene.species.find((item) => item.id === id);
    const entry = species.cell.capabilities["cap.machines"];
    assert.ok(entry.place === "present" && entry.note && entry.left_out.since === "2026-11-17" && entry.left_out.reason && /^On 17 November 2026 the user asked for /.test(entry.left_out.why), `${id}: the flag, with its place and note kept`);
    for (const mode of ["schematic", "real"]) {
      const { kept, lens } = built(id, mode);
      assert.equal(of(kept, "machine").length, 0, `${id} ${mode}: no barrel and no dots`);
      assert.ok(!lens.draws("machine") && lens.leftHere.has("cap.machines") && !lens.absent.has("cap.machines"), `${id} ${mode}: left out, not absent`);
      assert.ok(of(kept, "ribosomes").length > 0, `${id} ${mode}: its ribosomes are still drawn`);
    }
    // Without the flag the barrel is drawn again, as it was.
    const bare = structuredClone(species);
    for (const holder of [bare.cell, ...(bare.cell_types || [])]) delete holder.capabilities?.["cap.machines"]?.left_out; // the species' own cell type carries the same places
    for (const mode of ["schematic", "real"]) {
      const { kept, lens } = built(id, mode, bare);
      assert.ok(lens.draws("machine") && !lens.leftHere.has("cap.machines"), `${id} ${mode}: drawn again`);
      assert.ok(of(kept, "machine").some((item) => item.isInstancedMesh), `${id} ${mode}: the barrel is back`);
    }
  }
  // A large cell keeps its machines (tests/cell_build.test.mjs holds its numbers).
  for (const id of ["human", "planarian"]) assert.ok(of(built(id, "schematic").kept, "machine").length > 0 && !built(id, "real").lens.leftHere.size, id);
});

test("to scale, a small cell's close-up and dots give way at distances of its own stop; a large cell's are as they were", () => {
  const ranges = (u, cellStop) => {
    const stub = { u, levels: { cell: {} }, modes: ["schematic", "real"], stops: { schematic: [{ id: "molecule", size: [1, 1] }, { id: "cell", size: [cellStop * 2 * Math.tan((34 * Math.PI) / 360), cellStop * 2 * Math.tan((34 * Math.PI) / 360)] }] }, zones: [{ name: "molecules", mode: "real" }, { name: "studs", mode: "real" }, { name: "cell", mode: "real" }], cells: { schematic: { frame: { long: 1 }, reach: 0 } } };
    CellLens.prototype.setRanges.call(stub);
    return { dust: stub.dustRange, molecules: stub.zones[0].range.out };
  };
  assert.deepEqual(ranges(1, 50.7), { dust: [0.5, 1.6], molecules: [0.45, 1.2] }, "a cell 20 µm across: as before");
  const syn3a = ranges(0.0218, 1.1);
  assert.ok(syn3a.dust[1] < 1.1 * 0.5 && syn3a.molecules[1] < 1.1 * 0.5, `Syn3A's dots stay whole at its stop, 1.1 µm out: ${JSON.stringify(syn3a)}`);
  assert.ok(syn3a.dust[0] > 0.1 && syn3a.molecules[0] > 0.1, "and give way to the close-up, about 0.1 µm out");
  // A bacterium's channels and pumps on the skin are shapes to scale: they do not fade as the camera comes close.
  const stub = { u: 0.0218, levels: { cell: {} }, modes: ["schematic", "real"], stops: { schematic: [{ id: "molecule", size: [1, 1] }, { id: "cell", size: [0.67, 0.67] }] }, zones: [{ name: "studs", mode: "real" }], cells: { schematic: { frame: { long: 1 }, reach: 0 }, real: { scale: { fine: true } } } };
  CellLens.prototype.setRanges.call(stub);
  assert.equal(stub.zones[0].range.in, undefined);
});

test("between the cells, where a loose ion may be is looked up by squares, and is the same as asked at the place itself", () => {
  for (const id of ["human", "thalecress"]) for (const mode of ["schematic", "real"]) {
    const { layout } = built(id, mode).handles.walls, { at, asked, corners, wide } = gapsRoom({ layout, clear: mode === "real" ? 0.0035 : 0.175 }), random = seeded(5), far = layout.pack.radius + wide, places = [];
    // Everywhere round the cell, and as many again about its corners, where nearly all of them are.
    for (let k = 0; k < 40000; k++) {
      const corner = corners[k % corners.length], [x, z] = k % 2 ? [corner.x, corner.z].map((c) => c + 1.1 * wide * (2 * random() - 1)) : [far * (2 * random() - 1), far * (2 * random() - 1)];
      places.push([x, layout.BASE + (CUT + 0.3 - layout.BASE) * (k % 3 ? random() : 1 - 0.2 * random()), z]);
    }
    const [all, wrong] = [new Map(), places.filter((place) => at(...place) !== asked(...place))];
    for (const place of places) all.set(at(...place), (all.get(at(...place)) ?? 0) + 1);
    assert.deepEqual([wrong.length, all.has(1), all.has(2)], [0, true, true], `${id}, ${mode}: ${wrong.slice(0, 3).join(" | ")}`);
  }
  // To scale each corner is a room by itself, though all have the same name: a step so long that it would end in another one is refused (seen to fail where the room does not say how wide it is).
  const { layout } = built("human", "real").handles.walls, room = gapsRoom({ layout, clear: 0.0035 }), { corners } = room, home = Array.from({ length: 1600 }, (_, k) => [corners[k % corners.length].x, CUT - 1, corners[k % corners.length].z]).flat();
  const strays = [room, { ...room, across: Infinity }].map((own) => { const w = new UprightWalkers(home, { pace: PACES.ion, reach: 0.25, most: 1, seed: 2, room: own }); for (const _ of w.settle()); const first = Array.from(w.at); for (let n = 0; n < 20; n++) w.step(0.05); return w.at.filter((x, i) => i % 3 !== 1 && Math.abs(x - first[i]) > 2 * room.wide).length; });
  assert.ok(strays[0] === 0 && strays[1] > 0, `${strays} went into another corner`);
});

test("an ion that is followed has the whole space between the cells, and only their walls: it keeps its measured pace along a cleft of 40 nm, gets under what the picture draws, and is in no cell; and where the cell stands before a way is known", () => {
  for (const mode of ["schematic", "real"]) {
    const { layout } = built("human", mode).handles.walls, { outline } = layout, clear = mode === "real" ? 0.0035 : 0.175, reach = mode === "real" ? BETWEEN : 0.07, room = betweenCells({ layout, clear }), gaps = gapsRoom({ layout, clear }), dt = 1 / 500 / 60, random = seeded(3), starts = [];
    // Wherever one of the crowd may be, one alone may be too, but for the rounding of a chart.
    for (let k = 0; k < 60000 && starts.length < 200; k++) { const spot = [13 * (2 * random() - 1), CUT - 3 * random(), 13 * (2 * random() - 1)]; if (gaps.at(...spot)) starts.push(spot); }
    const near = ([x, y, z]) => [0, 1, -1].some((a) => [0, 1, -1].some((b) => room.at(x + 1e-4 * a, y, z + 1e-4 * b)));
    assert.ok(starts.length === 200 && starts.every(near));
    // Along the middle of a side: the mean square way there is 2 D t, and without the walls' mirrors it is not.
    const s = outline.reach(Math.PI / 3 + 0.13), { facing } = outline.at(s), from = outline.spot(s, layout.style.neighbourGap / 2, CUT - 3).toArray(), pace = (own) => {
      let sum = 0;
      for (let k = 0; k < 400; k++) { const one = new Alone(from, { pace: PACES.ion, reach, seed: k + 1, room: own }); for (let n = 0; n < 3; n++) one.step(dt); sum += ((one.at[2] - from[2]) * Math.cos(facing) - (one.at[0] - from[0]) * Math.sin(facing)) ** 2; }
      return sum / 400 / (6 * PACES.ion * dt);
    };
    const kept = pace(room);
    assert.ok(Math.abs(kept - 1) < 4.5 * Math.sqrt(2 / 400), `${mode}: ${kept}`);
    if (mode === "real") assert.ok(pace({ at: room.at }) < 0.8);
    // At the fastest speed too a picture's whole time is walked in it, at 15 a second.
    const quick = new Alone(from, { pace: PACES.ion, reach, seed: 1, room });
    quick.step(1 / 40 / 15);
    assert.deepEqual([quick.time, quick.owed], [1 / 40 / 15, 0]);
    let low = CUT;
    for (const [k, spot] of starts.slice(0, 8).entries()) {
      const one = new Alone(spot, { pace: PACES.ion, reach, seed: 50 + k, room });
      for (let n = 0; n < 160 && !one.gone; n++) one.step(2 * dt), (low = Math.min(low, one.at[1])), assert.ok(one.gone || room.at(...one.at), `${mode}: in a wall at ${one.at}`);
    }
    assert.ok(low < CUT - 3.5, `${mode}: ${low}`);
    // Seen from before the cell and above it: what the cell hides of a way (outside it before, behind, and behind but over the edge of the cut; within near the cut, deep in the gel, low by the clear side, behind the nucleus).
    const rooms = new Cytoplasm(built("human", mode).handles.walls), { x, z } = layout.NUCLEUS;
    for (const _ of rooms.making());
    const ways = [[0, 0, 9.3], [-8.5, -5.5, -5.4], [0, CUT + 0.05, -9.2], [-1, CUT - 0.3, 6], [-1, CUT - 4, 4], [0, -2, 8.2], [x - 2, CUT - 0.8, z - layout.style.nucleusRadius - 0.3]];
    assert.deepEqual(ways.map((spot) => rooms.hides(spot, [10, 33, 37])), [false, true, false, false, true, false, true], mode);
    assert.deepEqual([4, 6].map((k) => rooms.hides(ways[k], [10, 33, 37], Infinity)), [false, true], `${mode}: a press asks what stands before it, not how deep in the gel it is`);
  }
});

test("in the schematic picture the ions go on past the channels and the pumps, on their outside, along clefts and corners alike, and keep as many near the cut; the wound, the junction and the close-up stay clear", () => {
  const { handles, kept } = built("human", "schematic"), { layout } = handles.walls, { outline } = layout, { item } = kept.find((one) => one.item.isInstancedMesh && one.item.material.userData.moves === "ion"), matrix = new THREE.Matrix4();
  const places = Array.from({ length: item.count }, (_, k) => (item.getMatrixAt(k, matrix), [12, 13, 14].map((i) => matrix.elements[i]))).flat(), rim = CUT - 1.06, close = outline.reach(SPOT.channels[1]), stands = [...SPOT.channels, ...SPOT.pumps].map((angle) => outline.reach(angle)), room = gapsRoom({ layout, clear: 0.175 });
  const walkers = new UprightWalkers(places, { pace: PACES.ion, reach: 0.2, most: 200, seed: 2, room }), s = (k) => outline.reach(Math.atan2(walkers.at[3 * k + 2], walkers.at[3 * k])), all = Array.from({ length: item.count }, (_, k) => k);
  for (const _ of walkers.settle());
  const high = () => all.filter((k) => walkers.at[3 * k + 1] > rim).length, before = [walkers.lost, high()], side = (k, at) => { const far = ((s(k) - at + 1.5 * outline.length) % outline.length) - outline.length / 2; return Math.abs(far) < 1.5 ? Math.sign(far) : 0; };
  let last = all.map((k) => stands.map((at) => side(k, at))), past = 0, wrong = 0;
  for (let n = 0; n < 1200; n++) {
    walkers.step(1 / 5000 / 15); // some 80 seconds of the page
    const now = all.map((k) => stands.map((at) => side(k, at)));
    for (const k of all) {
      past += now[k].filter((one, n) => one * last[k][n] < 0).length;
      const [x, y, z] = walkers.at.slice(3 * k), out = -outline.depth(x, z), near = (at, stretch) => outline.apart(s(k), at) < stretch;
      // A hundredth to spare: a place's way out of the cell is read from a chart.
      if (y > rim && (near(close, 2.95) || (out < 0.89 && (near(outline.reach(SPOT.wound), 0.3) || near(outline.reach(SPOT.junction), 0.85))) || (out < 0.49 && stands.some((at) => near(at, 0.3))))) wrong++;
    }
    last = now;
  }
  assert.deepEqual([before[0], wrong, high()], [0, 0, before[1]]);
  assert.ok(past > 100, `${past} went past one`);
  // At the fastest speed, where a picture's way is longer than the gaps are wide: 4,000 spread evenly stay so, however near a cell; planted, a side that keeps what comes to it and does not turn it back.
  const random = seeded(9), spread = [], gap = (at, k) => 0.175 + Math.max(...layout.cells.map((one) => outline.depth(at[3 * k] - one.x, at[3 * k + 2] - one.z))), beside = (at) => { let n = 0; for (let k = 0; k < 4000; k++) n += gap(at, k) > -0.1; return n; };
  while (spread.length < 12000) { const spot = [13 * (2 * random() - 1), CUT + 0.2 - 10 * random(), 13 * (2 * random() - 1)]; if (room.at(...spot)) spread.push(...spot); }
  const first = beside(spread), after = [room, { ...room, back: (x, z, into) => room.back(x, z, into, 1.01) }].map((own) => { const many = new UprightWalkers(spread, { pace: PACES.ion, reach: 0.2, most: 200, seed: 4, room: own }); for (const _ of many.settle()); for (let n = 0; n < 30; n++) many.step(1 / 40 / 60); return beside(many.at); });
  assert.ok(Math.abs(after[0] / first - 1) < 0.12 && after[1] / first > 1.4, `beside a cell ${first}, then ${after}`);
  // What is shown of them, a tenth of a second behind, goes round the cells and not through them; planted, the same without that.
  const shown = [Crowd.prototype.keep, () => {}].map((keep) => { const crowd = new Crowd(new UprightWalkers(places, { pace: PACES.ion, reach: 0.2, most: 200, seed: 6, room })); let bad = 0; for (const _ of crowd.walkers.settle()); Object.assign(crowd, { write: () => {}, keep }); for (let n = 0; n < 240; n++) { crowd.step(1 / 40 / 60, 1 / 60, 0.1, 0); for (const k of all) bad += !room.at(...crowd.spot(k)); } return bad / 240 / all.length; });
  assert.ok(shown[0] < 0.015 && shown[1] > 0.04, `${shown.map((one) => (100 * one).toFixed(2))} % shown in a cell`);
});

test("to scale, the fuel's steps lead through no sheet of the ER or the Golgi unseen, however long, and over next to no organelle", () => {
  const { handles: { walls, frame }, kept } = built("human", "real"), { item } = kept.find((one) => one.item.isPoints && one.item.material.userData.moves === "atp"), rooms = new Cytoplasm(walls);
  for (const _ of rooms.making());
  const room = rooms.room({ clear: 0.01, high: CUT + 0.2 }), walkers = new Walkers(item.geometry.attributes.position.array, { pace: PACES.atp / frame.u ** 2, reach: FUEL_STEP.real, most: 6, seed: 2, room }), { crosses } = room, met = [0, 0], over = [0, 0], within = (x, y, z) => rooms.bodies.some((one) => one.off(x, y, z) < 0);
  for (const _ of walkers.settle());
  // Each step is also put to every sheet, near or not, in short pieces: that is what the room is held to.
  room.crosses = (...way) => {
    const turned = crosses(...way);
    const [x, y, z, a, b, c] = way, many = Math.ceil(Math.hypot(a - x, b - y, c - z) / 0.15), on = (n) => [x + (n / many) * (a - x), y + (n / many) * (b - y), z + (n / many) * (c - z)];
    for (let n = 0; n < many; n++) if (((rooms.asked = 255), (rooms.last = -1), rooms.crosses(...on(n), ...on(n + 1)))) { met[turned ? 0 : 1] += 1; break; }
    if (++steps % 40 === 0 && !within(x, y, z) && !within(a, b, c)) for (let n = 1; n < many; n++) if (within(...on(n))) { over[turned ? 0 : 1] += 1; break; }
    return turned;
  };
  let steps = 0;
  for (let n = 0; n < 136; n++) walkers.step(4e-3, n % 8, 8); // six times as long as a picture at the fastest speed asks: longer ones never come
  assert.ok(met[0] > 200 && met[1] === 0, `${met[0]} turned back, ${met[1]} went through`);
  assert.ok(over[0] > 100 && over[1] < 0.1 * over[0], `over an organelle: ${over[0]} turned back, ${over[1]} went`);
});
