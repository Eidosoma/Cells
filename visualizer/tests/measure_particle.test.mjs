// The viewer's own measure of a ribosome, or any machine, from a Protein Data Bank entry
// (tools/measure_particle.py): what it measures on small made-up files whose answers are known
// (two subunits, a eukaryote's names; a machine's whole, named parts, chains, frame, entities and
// a biological assembly's file), what it refuses, and that the record the bacteria are drawn from
// (data/measures/ecoli.ribosome.json) is what the tool gives from the two entries saved with the
// downloads.
//
//   node --test tests/measure_particle.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import path from "node:path";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TOOL = path.join(ROOT, "tools", "measure_particle.py");
const RECORD = path.join(ROOT, "data", "measures", "ecoli.ribosome.json");
const ENTRIES = process.env.ECOLI_RIBOSOME || "/mnt/datasets/Cells/ecoli/wwpdb-ribosome";

/** A made-up mmCIF file: a large and a small subunit, each six atoms on its own axes, a messenger beside them, and rows the tool must pass over. */
function madeUp(large = "23S ribosomal RNA", small = "16S ribosomal RNA") {
  const atoms = [];
  const add = (group, entity, [x, y, z], model = 1) => atoms.push(`${group} ${atoms.length + 1} C CA . ALA A ${entity} 1 ? ${x.toFixed(3)} ${y.toFixed(3)} ${z.toFixed(3)} 1.0 0.0 ${model}`);
  // The large subunit round the origin: 60, 40 and 20 Å from end to end along x, z and y.
  for (const [x, y, z] of [[30, 0, 0], [-30, 0, 0], [0, 10, 0], [0, -10, 0], [0, 0, 20], [0, 0, -20]]) add("ATOM", 1, [x, y, z]);
  // The small subunit 100 Å up: 80, 30 and 10 Å along x, z and y.
  for (const [x, y, z] of [[40, 100, 0], [-40, 100, 0], [0, 105, 0], [0, 95, 0], [0, 100, 15], [0, 100, -15]]) add("ATOM", 2, [x, y, z]);
  add("ATOM", 3, [500, 500, 500]); // the messenger: reported, left out
  add("HETATM", 1, [900, 0, 0]); // a ligand: not a polymer atom
  add("ATOM", 1, [-900, 0, 0], 2); // a second model: passed over
  return [
    "data_MADE",
    "#",
    "_struct.title 'A made-up particle'",
    "_exptl.method 'ELECTRON MICROSCOPY'",
    "#",
    "loop_",
    "_entity.id",
    "_entity.pdbx_description",
    `1 '${large}'`,
    `2 '${small}'`,
    "3 mRNA",
    "#",
    "loop_",
    ...["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "pdbx_PDB_model_num"].map((name) => `_atom_site.${name}`),
    ...atoms,
    "#",
    "",
  ].join("\n");
}

const run = (...args) => spawnSync("python3", ["-I", TOOL, ...args], { encoding: "utf8" });
const COLUMNS = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "auth_asym_id", "pdbx_PDB_model_num"];
const AROUND = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
/**
 * A made-up machine: chains, each six atoms round its middle (`size` Å out along x, y and z), two atoms to a residue;
 * `sequences` the entity's length in `_entity_poly_seq`. Rows the tool must pass over beside them: a ligand, a second model,
 * an atom's second place.
 */
function madeMachine(entities, chains, sequences) {
  const atoms = [];
  for (const { chain, entity, at, size } of chains) {
    AROUND.forEach(([x, y, z], k) => atoms.push(["ATOM", atoms.length + 1, "C", "CA", ".", "ALA", chain, entity, 1 + Math.floor(k / 2), "?", at[0] + x * size[0], at[1] + y * size[1], at[2] + z * size[2], 1, 0, chain, 1].join(" ")));
  }
  atoms.push(["HETATM", atoms.length + 1, "C", "C1", ".", "LIG", "Z", 9, ".", "?", 900, 0, 0, 1, 0, "Z", 1].join(" "));
  atoms.push(["ATOM", atoms.length + 1, "C", "CA", ".", "ALA", chains[0].chain, chains[0].entity, 1, "?", -900, 0, 0, 1, 0, chains[0].chain, 2].join(" "));
  atoms.push(["ATOM", atoms.length + 1, "C", "CA", "B", "ALA", chains[0].chain, chains[0].entity, 1, "?", 0, 900, 0, 1, 0, chains[0].chain, 1].join(" "));
  return [
    "data_MADE", "#", "_struct.title 'A made-up machine'", "_exptl.method 'X-RAY DIFFRACTION'", "_refine.ls_d_res_high 2.5", "#",
    "loop_", "_entity.id", "_entity.type", "_entity.pdbx_description", ...entities.map(([id, description]) => `${id} polymer '${description}'`), "#",
    "loop_", "_entity_poly_seq.entity_id", "_entity_poly_seq.num", "_entity_poly_seq.mon_id", ...Object.entries(sequences).flatMap(([id, length]) => Array.from({ length }, (_, k) => `${id} ${k + 1} ALA`)), "#",
    "loop_", ...COLUMNS.map((name) => `_atom_site.${name}`), ...atoms, "#", "",
  ].join("\n");
}
const across = (half) => Math.round(((2 * Math.sqrt((5 * half * half) / 3)) / 10) * 10) / 10; // six atoms at ±half Å: the ellipsoid of the same spread, in nm

test("the tool measures each subunit as the ellipsoid of the same spread, and how the small one lies on the large one", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const file = path.join(folder, "made.cif");
    writeFileSync(file, madeUp());
    const done = run(file);
    assert.equal(done.status, 0, done.stderr);
    const measured = JSON.parse(done.stdout).measured.MADE;
    // Six atoms at ±a along an axis have a variance of a²/3 there: the half-width is the square root of five times that.
    const across = (a) => Math.round((2 * Math.sqrt((5 * a * a) / 3)) / 10 * 10) / 10;
    assert.deepEqual(measured.large.across_nm, [across(30), across(20), across(10)]);
    assert.deepEqual(measured.small.across_nm, [across(40), across(15), across(5)]);
    assert.deepEqual(measured.large.farthest_nm, [6, 4, 2]);
    assert.equal(measured.between_centres_nm, 10);
    // In the particle's own frame the large subunit is below its middle and the small one above, on y.
    assert.deepEqual(measured.large.centre_nm, [0, -5, 0]);
    assert.deepEqual(measured.small.centre_nm, [0, 5, 0]);
    // Each subunit's own axes, in that frame: its longest along x, then z, then y; right-handed, never mirrored.
    for (const part of [measured.large, measured.small]) {
      const [a, b, c] = part.axes;
      const det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
      assert.ok(Math.abs(det - 1) < 1e-3, `right-handed: ${det}`);
      assert.ok(Math.abs(Math.abs(a[0]) - 1) < 1e-3 && Math.abs(Math.abs(b[2]) - 1) < 1e-3, JSON.stringify(part.axes));
    }
    assert.deepEqual(measured.left_out, ["mRNA"], "what is in neither subunit is reported and left out");
    assert.equal(measured.large.atoms + measured.small.atoms, 12, "only model 1's polymer atoms are read");
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test("the tool refuses a file with no atoms, and writes nothing", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const file = path.join(folder, "empty.cif"), out = path.join(folder, "out.json");
    writeFileSync(file, "data_EMPTY\n#\nloop_\n_entity.id\n_entity.pdbx_description\n1 '23S ribosomal RNA'\n#\n");
    const done = run(file, "--out", out);
    assert.notEqual(done.status, 0);
    assert.match(done.stderr, /no atoms of a large subunit were found; nothing is measured/);
    assert.equal(existsSync(out), false);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test("a eukaryote's ribosome is named too: its 28S and 18S make the two subunits", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const file = path.join(folder, "made.cif");
    writeFileSync(file, madeUp("28S ribosomal RNA", "18S ribosomal RNA"));
    const done = run(file);
    assert.equal(done.status, 0, done.stderr);
    assert.equal(JSON.parse(done.stdout).measured.MADE.between_centres_nm, 10);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test("any machine: the whole but for what is left out, named parts, each chain, a frame from one part to another, and how whole each entity is", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const file = path.join(folder, "made.cif");
    // Two copies of a motor protein, 100 Å apart on y, a rotor between them, and a strand of DNA to leave out.
    writeFileSync(file, madeMachine([["1", "Motor protein"], ["2", "Rotor"], ["3", "DNA"]], [
      { chain: "A", entity: 1, at: [0, 0, 0], size: [30, 10, 20] },
      { chain: "B", entity: 1, at: [0, 100, 0], size: [30, 10, 20] },
      { chain: "C", entity: 2, at: [0, 50, 0], size: [30, 10, 20] },
      { chain: "D", entity: 3, at: [500, 500, 500], size: [1, 1, 1] },
    ], { 1: 4, 2: 3, 3: 3 }));
    const out = path.join(folder, "out.json");
    const done = run("--machine", file, "--exclude", "3", "--part", "motor=1", "--part", "rotor=2", "--part", "low=chains:A", "--part", "high=chains:B", "--frame-from", "low", "--frame-to", "high", "--out", out);
    assert.equal(done.status, 0, done.stderr);
    const record = JSON.parse(readFileSync(out, "utf8"));
    assert.equal(record.format, "cells.visualizer.machine-measure@1");
    assert.match(record.frame, /y from the part low's centre to the part high's/);
    const measured = record.measured.MADE;
    assert.deepEqual(measured.left_out, [{ entity: "3", description: "DNA" }]);
    assert.equal(measured.whole.atoms, 18, "model 1's polymer atoms, one place each, the DNA left out");
    assert.deepEqual(measured.frame, { from: "low", to: "high", between_centres_nm: 10 });
    // Parts by entity and by chain, in the frame: y from the low part's middle to the high one's, x the whole's longest axis square to it.
    assert.deepEqual(measured.parts.low.centre_nm, [0, -5, 0]);
    assert.deepEqual(measured.parts.high.centre_nm, [0, 5, 0]);
    assert.deepEqual(measured.parts.rotor.centre_nm, [0, 0, 0]);
    assert.deepEqual([measured.parts.motor.by, measured.parts.motor.ids, measured.parts.low.by, measured.parts.low.ids], ["entities", ["1"], "chains", ["A"]]);
    assert.deepEqual(measured.parts.low.across_nm, [across(30), across(20), across(10)]);
    assert.deepEqual(measured.parts.low.farthest_nm, [6, 4, 2]);
    assert.deepEqual(measured.parts.low.axes, [[1, 0, 0], [0, 0, 1], [0, -1, 0]], "its own axes, longest first, in the frame, right-handed");
    assert.equal(measured.parts.motor.atoms, 12);
    // Each chain's own body.
    assert.deepEqual(measured.chains.map((chain) => [chain.chain, chain.entity, chain.description, chain.atoms]), [["A", "1", "Motor protein", 6], ["B", "1", "Motor protein", 6], ["C", "2", "Rotor", 6]]);
    assert.deepEqual(measured.chains[2].across_nm, [across(30), across(20), across(10)]);
    // How whole each entity is: copies, residues modelled against the sequence, atoms to a residue.
    assert.deepEqual(measured.entities, [
      { entity: "1", description: "Motor protein", copies: 2, sequence_length: 4, residues_modelled_per_copy: 3, modelled_share: 0.75, atoms_per_modelled_residue: 2 },
      { entity: "2", description: "Rotor", copies: 1, sequence_length: 3, residues_modelled_per_copy: 3, modelled_share: 1, atoms_per_modelled_residue: 2 },
    ]);
    // Without a frame, the whole's own axes.
    const plain = JSON.parse(run("--machine", file, "--exclude", "3").stdout);
    assert.match(plain.frame, /its own axes, longest first/);
    assert.equal(plain.measured.MADE.frame, undefined);
    // Laid along a part (--frame-along, 16 December 2026): that part's longest axis is the frame's x, the tray's, and y runs from
    // the one part to the other made square to it, so that the rest stands on that part. Here the rotor (30 Å long along the
    // file's x) lies along x, and y still runs from the low motor to the high one.
    const laid = JSON.parse(run("--machine", file, "--exclude", "3", "--part", "rotor=2", "--part", "low=chains:A", "--part", "high=chains:B", "--frame-from", "low", "--frame-to", "high", "--frame-along", "rotor").stdout);
    assert.match(laid.frame, /x along the part rotor's longest axis; y from the part low's centre to the part high's, made square to x/);
    assert.deepEqual(laid.measured.MADE.frame, { from: "low", to: "high", along: "rotor", between_centres_nm: 10 });
    assert.deepEqual(laid.measured.MADE.parts.rotor.axes[0], [1, 0, 0]);
    assert.deepEqual([laid.measured.MADE.parts.low.centre_nm, laid.measured.MADE.parts.high.centre_nm], [[0, -5, 0], [0, 5, 0]]);
    // Planted: a part laid along that is not given, and a part laid along with no frame to stand in.
    let refused = run("--machine", file, "--part", "rotor=2", "--part", "low=chains:A", "--part", "high=chains:B", "--frame-from", "low", "--frame-to", "high", "--frame-along", "stalk");
    assert.notEqual(refused.status, 0);
    assert.match(refused.stderr, /--frame-along names a part given with --part, with --frame-from and --frame-to: stalk is not/);
    refused = run("--machine", file, "--part", "rotor=2", "--frame-along", "rotor");
    assert.notEqual(refused.status, 0);
    assert.match(refused.stderr, /--frame-along names a part given with --part, with --frame-from and --frame-to/);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

/**
 * A made-up channel: four like chains of twelve residues, each climbing 60 Å along an axis that lies askew in the file, a
 * quarter turn one from the next about it. `askew` turns the last chain about another axis (a planted fault).
 */
function madeChannel({ askew = false } = {}) {
  const u = [2 / 3, 1 / 3, 2 / 3], v = [-1 / 3, -2 / 3, 2 / 3], w = [2 / 3, -2 / 3, -1 / 3]; // the axis and two square to it
  const atoms = [];
  [0, 1, 2, 3].forEach((k) => {
    for (let n = 0; n < 12; n++) {
      const angle = (k * Math.PI) / 2 + n * 0.1, radius = 12 + n, height = -30 + (60 * n) / 11;
      let [a, b, c] = [height, radius * Math.cos(angle), radius * Math.sin(angle)];
      if (askew && k === 3) [a, b] = [b, a];
      atoms.push(["ATOM", atoms.length + 1, "C", "CA", ".", "ALA", "ABCD"[k], 1, n + 1, "?", ...[0, 1, 2].map((i) => (50 + a * u[i] + b * v[i] + c * w[i]).toFixed(4)), 1, 0, "ABCD"[k], 1].join(" "));
    }
  });
  return ["data_MADE", "#", "_struct.title 'A made-up channel'", "_exptl.method 'ELECTRON MICROSCOPY'", "#", "loop_", "_entity.id", "_entity.type", "_entity.pdbx_description", "1 polymer 'Channel'", "#", "loop_", ...COLUMNS.map((name) => `_atom_site.${name}`), ...atoms, "#", ""].join("\n");
}

test("a machine of like chains stands on the axis they turn about, the end the caller names up; refused where they turn about no one axis, or that end is neither", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const file = path.join(folder, "made.cif"), out = path.join(folder, "out.json");
    writeFileSync(file, madeChannel());
    const by = (...end) => run("--machine", file, "--frame-turn", "1", ...end);
    const high = JSON.parse(by("--frame-up", "1:10-12").stdout), low = JSON.parse(by("--frame-down", "1:10-12").stdout);
    assert.match(high.frame, /y the axis that the chains of 1 turn about, towards 1:10-12; x the whole's longest axis made square to y/);
    assert.match(low.frame, /turn about, away from 1:10-12;/);
    const { frame, chains, whole } = high.measured.MADE;
    assert.deepEqual([frame.turn.chains, frame.turn.turns_deg, frame.turn.axes_apart_deg], [["A", "B", "C", "D"], [90, 180, 90], 0]);
    assert.deepEqual(frame.up, { entity: "1", residues: [[10, 12]], from_the_middle_nm: 2.5 });
    // The four chains stand round the axis at one height, and each leans the same way up; turned over, the other way.
    for (const chain of chains) assert.ok(Math.abs(chain.centre_nm[1]) < 0.02 && Math.abs(Math.hypot(chain.centre_nm[0], chain.centre_nm[2]) - Math.hypot(chains[0].centre_nm[0], chains[0].centre_nm[2])) < 0.02, JSON.stringify(chain.centre_nm));
    const outward = ({ centre_nm: [x, , z], axes: [[a, b, c]] }) => Math.sign(b * (a * x + c * z));
    assert.ok(high.measured.MADE.chains.every((chain) => outward(chain) > 0) && low.measured.MADE.chains.every((chain) => outward(chain) < 0), "the wider end up, and down");
    // No size moves with the frame: the whole's own axes are as wide in any.
    const plain = JSON.parse(run("--machine", file).stdout).measured.MADE.whole;
    assert.deepEqual([whole.across_nm, whole.farthest_nm], [plain.across_nm, plain.farthest_nm]);
    // Planted: an end that lies in the middle; no end; an end with no axis; and a chain turned about another axis.
    for (const [given, said] of [
      [["--frame-turn", "1", "--frame-up", "1:6-7"], /--frame-up's residues lie 0\.\d+ nm from the chains' middle along the axis, at neither end/],
      [["--frame-turn", "1"], /--frame-turn goes with --frame-up or --frame-down, one of the two/],
      [["--frame-up", "1:10-12"], /--frame-turn goes with --frame-up or --frame-down/],
      [["--frame-turn", "chains:A", "--frame-up", "1:10-12"], /--frame-turn needs two like chains or more; it has 1/],
    ]) {
      const done = run("--machine", file, ...given, "--out", out);
      assert.notEqual(done.status, 0, given.join(" "));
      assert.match(done.stderr, said);
    }
    writeFileSync(file, madeChannel({ askew: true }));
    const done = by("--frame-up", "1:10-12", "--out", out);
    assert.notEqual(done.status, 0);
    assert.match(done.stderr, /the chains A,B,C,D do not turn about one axis/);
    assert.equal(existsSync(out), false);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test("a biological assembly's file is the machine: its id and assembly named, its copies counted as the chains it holds", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const file = path.join(folder, "made-assembly1.cif");
    writeFileSync(file, madeMachine([["1", "Protease"]], [
      { chain: "A", entity: 1, at: [0, 0, 0], size: [30, 10, 20] },
      { chain: "A-2", entity: 1, at: [0, 0, 80], size: [30, 10, 20] },
    ], { 1: 3 }));
    const done = run("--machine", file);
    assert.equal(done.status, 0, done.stderr);
    const measured = JSON.parse(done.stdout).measured["MADE-assembly1"];
    assert.deepEqual([measured.entry, measured.assembly, measured.entities[0].copies, measured.chains.map((chain) => chain.chain)], ["MADE", "1", 2, ["A", "A-2"]]);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test("the machine mode refuses, and writes nothing, where a part names no atom or a frame's part is not given", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const file = path.join(folder, "made.cif"), out = path.join(folder, "out.json");
    writeFileSync(file, madeMachine([["1", "Motor protein"]], [{ chain: "A", entity: 1, at: [0, 0, 0], size: [30, 10, 20] }], { 1: 3 }));
    let done = run("--machine", file, "--part", "nothing=7", "--out", out);
    assert.notEqual(done.status, 0);
    assert.match(done.stderr, /the part nothing \(entities 7\) names no atom; nothing is measured/);
    done = run("--machine", file, "--part", "head=1", "--frame-from", "head", "--frame-to", "ring", "--out", out);
    assert.notEqual(done.status, 0);
    assert.match(done.stderr, /the frame's part ring is not given with --part; nothing is measured/);
    done = run(file, "--part", "head=1", "--out", out);
    assert.notEqual(done.status, 0, "a part is for the machine mode");
    assert.equal(existsSync(out), false);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

/**
 * A made-up ring: one unit (its atoms 30 to 60 Å from an axis through (100, 100) along z, from z = -20 to +20 Å) and the
 * operators of its first assembly, each a quarter turn more about that axis, one a row as a large entry gives them. `turn`
 * gives an operator's axis another tilt (a planted fault). `twice` lists the three turned copies over again, as 9SOB does.
 */
function madeRing({ tilt = false, oneList = false, twice = false } = {}) {
  const atoms = [];
  for (const [r, z] of [[30, -20], [60, 20], [45, 0], [40, 10]]) atoms.push(["ATOM", atoms.length + 1, "C", "CA", ".", "ALA", "A", 1, atoms.length + 1, "?", 100 + r, 100, z, 1, 0, "A", 1].join(" "));
  const operators = (twice ? [0, 1, 2, 3, 1, 2, 3] : [0, 1, 2, 3]).map((k, at) => {
    const a = (k * Math.PI) / 2, c = Math.round(Math.cos(a)), sn = Math.round(Math.sin(a));
    // A rotation about z by k quarter turns, its axis kept at (100, 100): t = p - R p. Planted: the last one about x instead.
    const R = tilt && k === 3 ? [[1, 0, 0], [0, 0, -1], [0, 1, 0]] : [[c, -sn, 0], [sn, c, 0], [0, 0, 1]];
    const t = [100 - (R[0][0] * 100 + R[0][1] * 100), 100 - (R[1][0] * 100 + R[1][1] * 100), -(R[2][0] * 100 + R[2][1] * 100)];
    return `${at + 1} 'point symmetry operation' ${R[0][0]} ${R[0][1]} ${R[0][2]} ${t[0]} ${R[1][0]} ${R[1][1]} ${R[1][2]} ${t[1]} ${R[2][0]} ${R[2][1]} ${R[2][2]} ${t[2]}`;
  });
  return [
    "data_MADE", "#", "_struct.title 'A made-up ring'", "_exptl.method 'ELECTRON MICROSCOPY'", "#",
    "loop_", "_entity.id", "_entity.type", "_entity.pdbx_description", "1 polymer 'Spoke protein'", "#",
    "loop_", "_pdbx_struct_assembly_gen.assembly_id", "_pdbx_struct_assembly_gen.oper_expression", "_pdbx_struct_assembly_gen.asym_id_list",
    ...(oneList ? [twice ? "1 '(1-7)' A" : "1 '(1-4)' A"] : ["1 1 A", "1 2 A", "1 3 A", "1 4 A"]), "#",
    "loop_", ...["id", "type", "matrix[1][1]", "matrix[1][2]", "matrix[1][3]", "vector[1]", "matrix[2][1]", "matrix[2][2]", "matrix[2][3]", "vector[2]", "matrix[3][1]", "matrix[3][2]", "matrix[3][3]", "vector[3]"].map((name) => `_pdbx_struct_oper_list.${name}`), ...operators, "#",
    "loop_", ...COLUMNS.map((name) => `_atom_site.${name}`), ...atoms, "#", "",
  ].join("\n");
}

test("the ring mode: a ring of copies of the deposited unit, its axis the one its assembly's operators turn about; across, opening and height; refused where the operators turn about no one axis", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    // Listed twice over (the last pair), a place is one copy: four, not seven.
    for (const [oneList, twice] of [[false, false], [true, false], [true, true]]) {
      const file = path.join(folder, "made.cif");
      writeFileSync(file, madeRing({ oneList, twice }));
      const done = run("--ring", file);
      assert.equal(done.status, 0, done.stderr);
      const record = JSON.parse(done.stdout);
      assert.equal(record.format, "cells.visualizer.ring-measure@1");
      const ring = record.measured.MADE.ring;
      // Across: twice the farthest atom's distance from the axis (60 Å); the opening twice the nearest's (30 Å); the height 40 Å.
      assert.deepEqual([ring.copies, ring.atoms_in_unit, ring.across_nm, ring.opening_nm, ring.height_nm, ring.axis_point_nm.slice(0, 2)], [4, 4, 12, 6, 4, [10, 10]], `operators ${oneList ? "in one list" : "one a row"}${twice ? ", twice over" : ""}`);
      assert.deepEqual(ring.axis.map(Math.abs), [0, 0, 1]);
    }
    // Planted: one operator turning about another axis; and a biological assembly's file, which is no deposited unit.
    const tilted = path.join(folder, "made.cif"), out = path.join(folder, "out.json");
    writeFileSync(tilted, madeRing({ tilt: true }));
    let done = run("--ring", tilted, "--out", out);
    assert.notEqual(done.status, 0);
    assert.match(done.stderr, /its operators do not turn about one axis; no ring is measured/);
    const assembly = path.join(folder, "made-assembly1.cif");
    writeFileSync(assembly, madeRing());
    done = run("--ring", assembly, "--out", out);
    assert.match(done.stderr, /a ring is measured from the deposited unit and its operators, not from an assembly's file/);
    done = run("--ring", "--machine", tilted, "--out", out);
    assert.match(done.stderr, /--ring measures a ring alone/);
    assert.equal(existsSync(out), false, "nothing is written");
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test("the two-subunit mode takes an entity the caller names for a subunit (by its id), whatever its description, and says how it placed each chain", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const file = path.join(folder, "made.cif");
    // The messenger's place taken by a small-subunit protein whose name says neither subunit (as RACK1's does).
    writeFileSync(file, madeUp().replace("3 mRNA", "3 'Receptor of activated protein C kinase 1'"));
    let done = run(file);
    assert.equal(done.status, 0, done.stderr);
    assert.deepEqual(JSON.parse(done.stdout).measured.MADE.left_out, ["Receptor of activated protein C kinase 1"]);
    assert.match(done.stderr, /chain A \(entity 3, Receptor of activated protein C kinase 1\): left out/);
    done = run(file, "--small", "3");
    assert.equal(done.status, 0, done.stderr);
    const measured = JSON.parse(done.stdout).measured.MADE;
    assert.deepEqual([measured.left_out, measured.placed_by_the_caller, measured.small.atoms], [[], { 3: { subunit: "small", description: "Receptor of activated protein C kinase 1" } }, 7]);
    assert.match(done.stderr, /\(entity 3, Receptor of activated protein C kinase 1\): small, by the caller/);
    assert.match(done.stderr, /\(entity 1, 23S ribosomal RNA\): large, by its description/);
    // Refused: an entity the entry does not hold, and one named for both subunits.
    assert.match(run(file, "--small", "9").stderr, /the entity 9 named for a subunit is not in the entry; nothing is measured/);
    assert.match(run(file, "--small", "3", "--large", "3").stderr, /the entity 3 is named for both subunits/);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test("the record the bacteria are drawn from is the tool's measure of the two entries saved with the downloads", { skip: !existsSync(path.join(ENTRIES, "7K00.cif.gz")) && "the entries are not on this machine" }, async (t) => {
  // Skipped where it passed before on the same inputs, its tool, what it reads and its outputs (tests/lib/test_cache.mjs); npm run test:release always runs it.
  const { passedBefore } = await import("./lib/test_cache.mjs");
  if (await passedBefore(t, { downloads: [ENTRIES], files: [path.join(ENTRIES, "7K00.cif.gz"), path.join(ENTRIES, "5MDZ.cif.gz")], env: ["ECOLI_RIBOSOME"] })) return;
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const out = path.join(folder, "record.json");
    const done = run(path.join(ENTRIES, "7K00.cif.gz"), path.join(ENTRIES, "5MDZ.cif.gz"), "--out", out);
    assert.equal(done.status, 0, done.stderr);
    assert.equal(readFileSync(out, "utf8"), readFileSync(RECORD, "utf8"));
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

// The nuclear pore's ring (data/catalogue/measures/human.nuclear-pore.json, 16 December 2026): the tool's ring measure of the
// three models saved with the planarian's downloads, the same bytes. About 40 s: three models of 617,133, 617,133 and 95,884
// atoms are read (skipped where it passed before on the same inputs).
// The datasets' folder: CELLS_DATASETS, else the one the E. coli entries above stand in.
const PORES = path.join(process.env.CELLS_DATASETS || path.dirname(path.dirname(ENTRIES)), "planarian", "wwpdb-nuclear-pore-m");
test("the nuclear pore's ring is the tool's ring measure of the three models saved with the downloads", { skip: !existsSync(path.join(PORES, "7R5K.cif.gz")) && "the models are not on this machine" }, async (t) => {
  const { passedBefore } = await import("./lib/test_cache.mjs");
  const models = ["7R5K", "7R5J", "5A9Q"].map((entry) => path.join(PORES, `${entry}.cif.gz`));
  if (await passedBefore(t, { downloads: [PORES], files: models, env: ["CELLS_DATASETS"] })) return;
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const out = path.join(folder, "pore.json");
    const done = run("--ring", ...models, "--out", out);
    assert.equal(done.status, 0, done.stderr);
    assert.equal(readFileSync(out, "utf8"), readFileSync(path.join(ROOT, "data", "catalogue", "measures", "human.nuclear-pore.json"), "utf8"));
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});


/**
 * A made-up filament: a unit of twelve residues 20 to 40 Å from an axis through (100, 100) along z, and copies of it, each
 * carried by a screw of `twist` degrees about the axis and `rise` Å along it; chains A, B, C are the unit, the next and the one
 * after. `other` puts chain B in another entity (a planted fault).
 */
function madeFilament({ twist = -166.6, rise = 27.5, other = false, residues = 12, tilted = false } = {}) {
  const unit = Array.from({ length: residues }, (_, k) => [20 + (k % 4) * 5, (k % 3) * 4 - 4, (k - residues / 2) * 1.5]);
  const atoms = [];
  for (const [index, chain] of ["A", "B", "C"].entries()) {
    const a = (index * twist * Math.PI) / 180, c = Math.cos(a), sn = Math.sin(a);
    let placed = unit.map(([x, y, z]) => [100 + c * x - sn * y, 100 + sn * x + c * y, z + index * rise]);
    // `tilted`: the one after (C) is the unit turned 3° about a line along x through its own centre, then moved 55 Å along z, so
    // that its centre moves 55 Å along the axis while the fit's shift (the file origin's move) does not.
    if (tilted && chain === "C") {
      const first = unit.map(([x, y, z]) => [100 + x, 100 + y, z]);
      const middle = [0, 1, 2].map((i) => first.reduce((sum, p) => sum + p[i], 0) / first.length);
      const t = (3 * Math.PI) / 180;
      placed = first.map(([x, y, z]) => [x, middle[1] + Math.cos(t) * (y - middle[1]) - Math.sin(t) * (z - middle[2]), middle[2] + Math.sin(t) * (y - middle[1]) + Math.cos(t) * (z - middle[2]) + 55]);
    }
    placed.forEach(([x, y, z], k) => atoms.push(["ATOM", atoms.length + 1, "C", "CA", ".", "ALA", chain, other && chain === "B" ? 2 : 1, k + 1, "?", x.toFixed(4), y.toFixed(4), z.toFixed(4), 1, 0, chain, 1].join(" ")));
  }
  return [
    "data_MADE", "#", "_struct.title 'A made-up filament'", "_exptl.method 'ELECTRON MICROSCOPY'", "#",
    "loop_", "_entity.id", "_entity.type", "_entity.pdbx_description", "1 polymer 'Filament protein'", "2 polymer 'Another protein'", "#",
    "_em_helical_entity.id 1", "_em_helical_entity.angular_rotation_per_subunit -166.6", "_em_helical_entity.axial_rise_per_subunit 27.5", "_em_helical_entity.axial_symmetry C1", "#",
    "loop_", ...COLUMNS.map((name) => `_atom_site.${name}`), ...atoms, "#", "",
  ].join("\n");
}

test("the repeat mode: the screw from a filament's unit to the next, its rise and twist about its axis, the unit on the axis, the filament's width; refused where the unit and the next differ", () => {
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    const file = path.join(folder, "made.cif");
    writeFileSync(file, madeFilament());
    let done = run("--repeat", "A", "B", "--along", "C", file);
    assert.equal(done.status, 0, done.stderr);
    const record = JSON.parse(done.stdout);
    assert.equal(record.format, "cells.visualizer.repeat-measure@1");
    const made = record.measured.MADE;
    // The screw as made (a right-handed twist about the axis the way it rises), the axis through (100, 100) along z.
    assert.deepEqual([made.screw.rise_nm, made.screw.twist_deg, made.screw.fit_rms_nm], [2.75, -166.6, 0]);
    assert.deepEqual([made.along.rise_nm, Math.abs(made.along.twist_deg)], [5.5, 26.8], "the one after: two screws on");
    assert.deepEqual([made.helical_record.rise_nm, made.helical_record.twist_deg], [2.75, -166.6], "the entry's own record, beside it");
    // The width: twice the farthest atom's distance from the axis; the opening, twice the nearest's.
    const farthest = Math.max(...[0, 1, 2, 3].flatMap((i) => [0, 1, 2].map((j) => Math.hypot(20 + i * 5, j * 4 - 4))));
    assert.ok(Math.abs(made.width_nm - Math.round(2 * farthest) / 10) <= 0.1, String(made.width_nm));
    // The step along is the unit's centre's: a next unit along that is turned about another axis than the screw's, far from the
    // file's origin, still steps 5.5 nm (the fit's shift alone read 8.299 nm for a microtubule whose centre moves 8.159).
    writeFileSync(file, madeFilament({ tilted: true }));
    const tilted = JSON.parse(run("--repeat", "A", "B", "--along", "C", file).stdout).measured.MADE.along;
    assert.equal(tilted.rise_nm, 5.5, JSON.stringify(tilted));
    // Planted: the next unit of another entity; a twist the other way gives that twist, not this one; too few residues.
    writeFileSync(file, madeFilament({ other: true }));
    done = run("--repeat", "A", "B", file);
    assert.notEqual(done.status, 0);
    assert.match(done.stderr, /are not of one entity/);
    writeFileSync(file, madeFilament({ twist: 166.6 }));
    assert.equal(JSON.parse(run("--repeat", "A", "B", file).stdout).measured.MADE.screw.twist_deg, 166.6);
    writeFileSync(file, madeFilament({ residues: 4 }));
    done = run("--repeat", "A", "B", file);
    assert.notEqual(done.status, 0);
    assert.match(done.stderr, /too few for their screw/);
    // The mode alone, on one entry.
    writeFileSync(file, madeFilament());
    done = run("--repeat", "A", "B", "--machine", file);
    assert.notEqual(done.status, 0);
    assert.match(done.stderr, /--repeat measures a filament's repeat alone/);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

// The filaments (data/catalogue/measures/human.microtubule.json and human.actin-filament.json, 16 December 2026): the tool's
// repeat measure of the two entries saved with the planarian's downloads, by the calls the overlay's choices name, the same
// bytes. A few seconds (skipped where it passed before on the same inputs).
const FILAMENTS = path.join(process.env.CELLS_DATASETS || path.dirname(path.dirname(ENTRIES)), "planarian", "wwpdb-filaments-m");
test("the filaments' repeats are the tool's repeat measures of the two entries saved with the downloads", { skip: !existsSync(path.join(FILAMENTS, "7SJ7.cif.gz")) && "the entries are not on this machine" }, async (t) => {
  const { passedBefore } = await import("./lib/test_cache.mjs");
  const entries = ["7SJ7", "8V2O"].map((entry) => path.join(FILAMENTS, `${entry}.cif.gz`));
  if (await passedBefore(t, { downloads: [FILAMENTS], files: entries, env: ["CELLS_DATASETS"] })) return;
  const folder = mkdtempSync(path.join(tmpdir(), "particle-"));
  try {
    for (const [name, args] of [["human.microtubule.json", ["--repeat", "H,A", "I,C", "--along", "B,K", entries[0]]], ["human.actin-filament.json", ["--repeat", "A", "B", entries[1]]]]) {
      const out = path.join(folder, name);
      const done = run(...args, "--out", out);
      assert.equal(done.status, 0, done.stderr);
      assert.equal(readFileSync(out, "utf8"), readFileSync(path.join(ROOT, "data", "catalogue", "measures", name), "utf8"), name);
    }
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});
