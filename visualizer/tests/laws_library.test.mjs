// The Laws library (schema/LAWS_LIBRARY.md): its list held to the contract and, where the main
// checkout is there to ask, to the code it was read from; and its view driven as the page drives
// a view, with stand-ins for the stage and the labels. No WebGL: the view only makes objects.

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { ROOT } from "../tools/lib/build_page.mjs";
import { LAWS_FORMAT, Library, problemsOf, namespaced } from "../src/lenses/laws_data.js";
import { LawsLens, LAWS_LOOK, LAWS_BLOOM, LAWS_BLOOM_LIGHT, MARKS } from "../src/lenses/laws.js";
import { plaquesOf, longDate } from "../src/lenses/laws_marks.js";
import { PER_BAND, layoutOf } from "../src/lenses/laws_layout.js";
import { LawConnections, bridgeKey, fieldKey } from "../src/lenses/laws_connections.js";
import { AtlasDrawing, atlasColours, drawAtlas } from "../src/lenses/laws_atlas_scene.js";
import { drawStars, starLayout } from "../src/lenses/laws_star_scene.js";
import { StarLight } from "../src/lenses/laws_starlight.js";
import { LAWS_CSS } from "../src/lenses/laws_styles.js";
import { sections as listSections } from "../src/lenses/laws_card.js";
import { LAW_PORT_FORMAT, MOVED_SINCE, PORT_PHRASES, phraseOf, portLines, portTable } from "../src/lenses/law_port.js";
import { NOT_STATED, standingOf, standingProblems } from "../src/lenses/laws_standing.js";
import { CLAIMS_FORMAT, CLAIM_SWATCH, Claims, LIST_ID, NO_DIRECT, PROOFS_TITLE, RESULT_TITLE, claimPageId, claimsSeen, claimsState, numericalWords, problemsOf as claimsProblems, tally } from "../src/lenses/laws_claims.js";

const raw = JSON.parse(readFileSync(path.join(ROOT, "data", "laws", "pieces.json"), "utf8"));
const overlay = JSON.parse(readFileSync(path.join(ROOT, "data", "laws", "overlay.json"), "utf8"));
// The tests' oracle is the engine's own file, not the list made from it.
const MANIFEST_PATH = path.join(ROOT, "data", "engine", "declarations.json");
const manifest = JSON.parse(readFileSync(MANIFEST_PATH, "utf8"));
const contract = readFileSync(path.join(ROOT, "schema", "LAWS_LIBRARY.md"), "utf8");
const MACHINE = /\/home\/|\/mnt\/|\/Users\/|\/tmp\//;
const library = new Library(raw);
const byId = new Map(library.pieces.map((piece) => [piece.id, piece]));
const frameById = new Map(library.frames.map((frame) => [frame.id, frame]));
const tool = (args) => spawnSync("python3", ["-I", path.join(ROOT, "tools", "extract_laws.py"), ...args], { encoding: "utf8" });
// The law-port inventory's table (data/laws/law_port.json), and the tool that makes it from the inventory.
const PORT_PATH = path.join(ROOT, "data", "laws", "law_port.json");
const port = JSON.parse(readFileSync(PORT_PATH, "utf8"));
const portTool = (args) => spawnSync("python3", ["-I", path.join(ROOT, "tools", "extract_law_port.py"), ...args], { encoding: "utf8" });
// The Lean project's claims as the library reads them (data/laws/claims.json), and the tool that makes them from lean/.
const CLAIMS_PATH = path.join(ROOT, "data", "laws", "claims.json");
const claimsRaw = JSON.parse(readFileSync(CLAIMS_PATH, "utf8"));
const claimsTool = (args) => spawnSync("python3", ["-I", path.join(ROOT, "tools", "extract_lean_claims.py"), ...args], { encoding: "utf8", maxBuffer: 1 << 26 });

// ------------------------------------------------------------ the list, held to the manifest

test("the list is the manifest's: every piece and model of the engine's file, carried unchanged, and nothing else declared", () => {
  assert.equal(raw.format, LAWS_FORMAT);
  assert.deepEqual(problemsOf(raw), []);
  assert.equal(raw.stamp.generator, "visualizer/tools/extract_laws.py");
  assert.deepEqual(raw.stamp.manifest, { path: "data/engine/declarations.json", kind: manifest.kind, revision: manifest.revision, short: manifest.revision.slice(0, 8), dirty: false, origin: manifest.origin });
  assert.equal(raw.stamp.read, `Read from the engine's declarations at main ${manifest.revision.slice(0, 8)}`);
  assert.ok(!MACHINE.test(JSON.stringify(raw)), "a machine path leaked into the list");
  // Every piece of the manifest, once, unchanged; every declared piece of the list is one of them.
  const declared = raw.pieces.filter((piece) => piece.where === "declared");
  assert.deepEqual(declared.map((piece) => piece.declared), manifest.pieces);
  assert.deepEqual(declared.map((piece) => piece.id), manifest.pieces.map((piece) => piece.declared_id));
  assert.deepEqual(raw.models.map((model) => model.declared), manifest.models);
  assert.deepEqual([raw.legacy, raw.not_extracted], [manifest.legacy, manifest.not_extracted]);
  // Anything else on the wall is a design note's, and declares nothing.
  for (const piece of raw.pieces.filter((item) => item.where !== "declared")) assert.ok(piece.where === "design" && piece.declared === null, piece.id);
  assert.equal(raw.counts.pieces, manifest.pieces.length);
  assert.equal(library.counts().declared, manifest.pieces.length);
  for (const family of raw.families) assert.equal(raw.counts.by_family[family.id], raw.pieces.filter((piece) => piece.family === family.id).length, family.id);
  // No level from any other record: the manifest gives none today, and the list adds none.
  for (const piece of raw.pieces) assert.ok(!("status" in piece) && !piece.box?.level, `${piece.id}: a level that is not the manifest's`);
  assert.ok(contract.includes(LAWS_FORMAT), "the contract names the list's format");
});

test("making the list again from the manifest gives the committed bytes", () => {
  const run = tool(["--out", "-"]);
  assert.equal(run.status, 0, run.stderr);
  assert.equal(run.stdout, readFileSync(path.join(ROOT, "data", "laws", "pieces.json"), "utf8"));
});

// ------------------------------------------------------------ the names the wall's own files give the engine
//
// The engine's second source move (D188's move 2) gave 28 pieces and 9 models a new module and file. The list's
// tests passed on the moved manifest unchanged, because nothing held a name the wall's own files write to the
// manifest as it stands: a model's words keyed by its ID, a box of the map by its ID, a file a check expects in a
// panel. These hold them, so that a name left behind by a move or a rename fails here, by name.
const WALL_FILES = ["tools/extract_laws.py", "data/laws/overlay.json", "src/lenses/laws.js", "src/lenses/laws_card.js", "src/lenses/laws_data.js", "src/lenses/laws_layout.js", "src/lenses/laws_marks.js", "src/lenses/laws_styles.js", "src/lenses/law_port.js", "src/standalone/laws.page.json", "tools/check_laws.mjs", "tests/laws_library.test.mjs"];

test("every engine file and module the wall's own files name is one the manifest names", () => {
  const files = new Set(), modules = new Set();
  for (const item of [...manifest.pieces, ...manifest.models]) {
    if (item.module_path) files.add(item.module_path);
    if (item.module) modules.add(item.module);
    for (const kernel of Object.values(item.kernels || {})) {
      if (kernel.module_path) files.add(kernel.module_path);
      modules.add(kernel.function.split(".").slice(0, -1).join("."));
    }
  }
  const namesIn = (file, text) => {
    const found = [];
    for (const match of text.matchAll(/\bsrc\/cells\/[\w/]+\.py\b/g)) found.push([file, match[0], files.has(match[0])]);
    // A dotted module of the engine: cells and two names or more, not an ID (a format's or a piece's, which ends in @<major>).
    for (const match of text.matchAll(/(?<![\w.])cells(?:\.[a-z_][a-z0-9_]*){2,}(?![\w@])/g)) found.push([file, match[0], modules.has(match[0])]);
    return found;
  };
  // Planted: a module of the folder move 2 dissolved, as a file and as a dotted name (put together here, so that this
  // file's own text does not name it). Both are found, and neither is the manifest's.
  const gone = { file: ["src", "cells", "processes", "kinetic_pump.py"].join("/"), module: ["cells", "processes", "kinetic_pump"].join(".") };
  const planted = namesIn("planted", `${gone.file}, ${gone.module}`);
  assert.deepEqual(planted.map(([, name, known]) => [name, known]), [[gone.file, false], [gone.module, false]]);
  // Since seam F's laws as modules moved twelve pieces' files (main 4dda2285), the click check takes a piece's file and
  // line from the manifest, so no move leaves a name of it behind; a name it writes itself is held below as any other.
  assert.match(readFileSync(path.join(ROOT, "tools", "check_laws.mjs"), "utf8"), /\.module_path\b/, "the click check reads the file a piece's panel names from the manifest");
  const named = WALL_FILES.flatMap((file) => namesIn(file, readFileSync(path.join(ROOT, file), "utf8")));
  for (const [file, name, known] of named) assert.ok(known, `${file} names ${name}, which the manifest at ${manifest.revision.slice(0, 8)} does not name`);
});

test("the overlay's words are keyed by names the manifest and the map hold: each model it names, and each Engine view box; and every model is reached from a part of the map, and it from the model", async () => {
  const models = new Set(manifest.models.map((model) => model.declared_id));
  const map = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "overlay.json"), "utf8"));
  const boxes = new Set((map.components || []).map((component) => component.id));
  for (const [id, words] of Object.entries(overlay.models)) {
    assert.ok(models.has(id), `the overlay gives words to ${id}, which the manifest does not list as a model`);
    for (const box of words.boxes || []) assert.ok(boxes.has(box), `${id}: the map has no box ${box} (the list would drop it without a word)`);
    assert.deepEqual(raw.models.find((model) => model.id === id).boxes.map((box) => box.id), words.boxes || [], `${id}: every box it names reaches the list`);
  }
  // Both ways, for every active model (22 December 2026): its card names a part of the map, and that part has a door to the card,
  // beside the model's own standing where the part is exactly that model (`engine_id`). Planted: a model with no part, and a
  // part said to be the model with nothing beside it, are each found.
  const { doorsFor } = await import("../src/lenses/laws_card.js");
  const { standingBeside } = await import("../src/lenses/map_standing.js");
  const parts = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8")).entities;
  const unreached = (laws, beside = standingBeside) => laws.models.filter((model) => !model.boxes.length || !model.boxes.every((box) => {
    const part = parts.find((item) => item.id === box.id);
    return part && [...doorsFor(part, { laws }), ...(beside(part, { laws })?.doors || [])].filter((door) => door.value === `laws:${model.id}`).length === 1;
  })).map((model) => model.id);
  assert.deepEqual(unreached(raw), []);
  assert.deepEqual(unreached({ ...raw, models: raw.models.map((model) => (model.id === "cells.model.reaction_transport@1" ? { ...model, boxes: [] } : model)) }), ["cells.model.reaction_transport@1"]);
  assert.deepEqual(unreached(raw, () => null).sort(), ["cells.model.coupled_membrane_transport@1", "cells.model.triangulated_membrane_mechanics@1"]);
  // Every family the overlay shelves stands on a shelf it lists, and every shelf it lists holds one at least.
  const shelves = new Set(overlay.shelves.map((shelf) => shelf.id));
  for (const family of overlay.families) assert.ok(shelves.has(family.shelf), `${family.id} stands on ${family.shelf}, which the overlay does not list`);
  // A shelf's name over its columns is true of each of them: no model family's own law or operator stands under the inner model's or the composite's shelf.
  for (const piece of library.pieces.filter((item) => item.where === "declared")) {
    const shelf = library.familyById.get(piece.family).shelf;
    if (shelf === "laws") assert.ok(namespaced(piece.declared.family) === manifest.models.find((model) => model.type === "inner").id, `${piece.id} is a model family's own law, under "Laws of the inner model"`);
    if (shelf === "operators") assert.equal(piece.declared.interface, "cells.operator@1", `${piece.id} is not one of the composite's operators`);
  }
});

test("the reader refuses another major of the manifest, a tree that was not clean, and a revision that is not whole", () => {
  mkdirSync(path.join(ROOT, "out"), { recursive: true });
  const scratch = mkdtempSync(path.join(ROOT, "out", "laws-reader-"));
  try {
    for (const [change, says] of [
      [{ kind: "cells.declarations@4" }, /another major/],
      [{ kind: "cells.declarations@1" }, /another major/],
      [{ kind: "something.else@2" }, /not a cells\.declarations manifest/],
      [{ dirty: true }, /not clean/],
      [{ dirty: null }, /not clean/],
      [{ revision: manifest.revision.slice(0, 8) }, /not a full Git revision/],
    ]) {
      const file = path.join(scratch, "declarations.json");
      writeFileSync(file, JSON.stringify({ ...manifest, ...change }));
      const run = tool(["--manifest", file, "--out", path.join(scratch, "pieces.json")]);
      assert.equal(run.status, 2, JSON.stringify(change));
      assert.match(run.stderr, says, JSON.stringify(change));
      assert.ok(!existsSync(path.join(scratch, "pieces.json")), "nothing is written");
    }
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
  // The view refuses a list read from another major, or from a tree that was not clean, as well.
  assert.throws(() => new Library({ ...raw, stamp: { ...raw.stamp, manifest: { ...raw.stamp.manifest, kind: "cells.declarations@4" } } }), /not cells\.declarations@3/);
  assert.throws(() => new Library({ ...raw, stamp: { ...raw.stamp, manifest: { ...raw.stamp.manifest, dirty: true } } }), /not clean/);
});

test("a manifest that gains pieces takes no change: a model family with rows of its own, its laws and operators of its own interfaces", async () => {
  const { describe } = await import("../src/lenses/laws_card.js");
  const grown = JSON.parse(JSON.stringify(manifest));
  const law = { ...JSON.parse(JSON.stringify(manifest.pieces.find((piece) => piece.declared_id === "cells.channel.kv1p5_mh@1"))), id: "cells.lineage_split@1", declared_id: "cells.lineage_split@1", name: "lineage_split", interface: "cells.lineage_law@1", host: "cells.model.assembly_lineages@1", declared_host: "cells.model.assembly_lineages@1", family: "cells.model.assembly_lineages@1", models: ["cells.model.assembly_lineages@1"], reads: null, changes: null, fields: { rate: 1 }, provenance: { tag: "cited", citation: null, source: null }, units: {}, signs: {} };
  const operator = { ...JSON.parse(JSON.stringify(law)), id: "cells.lineage_census@1", declared_id: "cells.lineage_census@1", name: "lineage_census", piece: "operator", interface: "cells.lineage_operator@1", fields: {} };
  grown.pieces.push(law, operator);
  grown.models.find((model) => model.id === "cells.model.assembly_lineages@1").rows = [
    { role: "law", id: law.id, declared_id: law.declared_id, piece: "law", slot: null },
    { role: "operator", id: operator.id, declared_id: operator.declared_id, piece: "operator", slot: null },
  ];
  mkdirSync(path.join(ROOT, "out"), { recursive: true });
  const scratch = mkdtempSync(path.join(ROOT, "out", "laws-grown-"));
  try {
    const file = path.join(scratch, "declarations.json");
    writeFileSync(file, JSON.stringify(grown));
    const run = tool(["--manifest", file, "--out", path.join(scratch, "pieces.json")]);
    assert.equal(run.status, 0, run.stderr);
    const list = JSON.parse(readFileSync(path.join(scratch, "pieces.json"), "utf8"));
    assert.equal(list.pieces.filter((piece) => piece.where === "declared").length, manifest.pieces.length + 2);
    const grownLibrary = new Library(list);
    assert.equal(grownLibrary.piece("cells.lineage_split@1").family, "law", "a family's own law stands among the laws");
    assert.equal(grownLibrary.piece("cells.lineage_census@1").family, "operator", "a family's own operator among the operators");
    const frame = grownLibrary.frame("cells.model.assembly_lineages@1");
    assert.ok(grownLibrary.racks.includes(frame) && !grownLibrary.cases.includes(frame), "a family with rows is a rack");
    assert.deepEqual(grownLibrary.piece("cells.lineage_split@1").declared_by, [{ frame: "cells.model.assembly_lineages@1", how: "direct" }]);
    // A family's own law: kernels, provenance and test apply; reads and changes do not (they are cells laws' keys).
    assert.equal(grownLibrary.nullMeaning(grownLibrary.piece("cells.lineage_split@1"), "reads"), "not applicable");
    assert.equal(grownLibrary.nullMeaning(grownLibrary.piece("cells.lineage_census@1"), "test"), "not stated");
    const said = describe(grownLibrary, "laws:cells.lineage_census@1");
    assert.match(said.eyebrow, /operator of its model family's own interface/);
    // And the view draws it: a bar on the wall and a card in its rack.
    const lens = new LawsLens(lensFor().stage, { raw: { laws: list } }, { add: () => ({ element: { classList: { toggle() {}, add() {}, remove() {} }, style: {} } }), clear() {}, remove() {} });
    assert.ok(lens.layout.bars.some((bar) => bar.id === "cells.lineage_split@1"));
    assert.ok(lens.cardList.some((card) => card.piece === "cells.lineage_census@1" && card.frame === "cells.model.assembly_lineages@1"));
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
});

test("each model's rows are its rows in the manifest: their roles, their slots, the next free code, and a row with no piece", () => {
  for (const model of manifest.models) {
    const frame = library.frame(model.declared_id);
    assert.ok(frame, model.declared_id);
    const shown = frame.rows.flatMap((row) => [...row.pieces.map((id, index) => ({ id: namespaced(id), role: row.role, slot: row.tags[index] })), ...row.none.map((entry) => ({ id: namespaced(entry.id), role: row.role, slot: null }))]);
    const rows = model.rows.filter((row) => row.role !== "inner model").map((row) => ({ id: row.id, role: row.role, slot: row.slot ? Object.values(row.slot)[0] : null }));
    assert.deepEqual(new Set(shown.map((row) => JSON.stringify(row))), new Set(rows.map((row) => JSON.stringify(row))), model.declared_id);
    const inner = model.rows.find((row) => row.role === "inner model");
    if (inner) assert.equal(frame.inner, inner.declared_id);
    if (model.type === "family" && !model.rows.length) assert.ok(library.cases.includes(frame), `${model.declared_id} is a closed case`);
    else assert.ok(library.racks.includes(frame), `${model.declared_id} is a rack`);
  }
  const inner = library.frames.find((frame) => frame.kind === "inner model");
  const channels = inner.rows.find((row) => row.role === "channel law");
  assert.equal(channels.next_code, manifest.models.find((model) => model.type === "inner").next_code);
  assert.deepEqual(channels.tags, manifest.models.find((model) => model.type === "inner").rows.filter((row) => row.role === "channel law").map((row) => row.slot.code));
  // The fuel kind is a row with no piece of its own: said as such.
  assert.deepEqual([...library.rowOnly.keys()], manifest.models.flatMap((model) => model.rows.filter((row) => row.piece === null).map((row) => row.id)));
});

test("what declares a piece follows the manifest: its own row, the kind that hosts it, or the inner model a model holds", () => {
  for (const piece of library.pieces.filter((item) => item.where === "declared")) {
    const d = piece.declared;
    assert.equal(Boolean(piece.declared_by.length), Boolean(d.models.length), `${piece.id}: model membership agrees with the manifest`);
    for (const entry of piece.declared_by) {
      const frame = frameById.get(entry.frame);
      if (entry.how === "direct") assert.ok(frame.declared.rows.some((row) => row.id === d.id), `${piece.id}: a row of ${entry.frame}`);
      if (entry.how === "kind") assert.equal(namespaced(entry.via), d.host, `${piece.id}: hosted by ${entry.via}`);
      if (entry.how === "inner") assert.equal(namespaced(frame.inner), d.family, `${piece.id}: of the inner model ${entry.frame} holds`);
    }
    // Every model the manifest lets declare it does.
    for (const model of d.models) assert.ok(piece.declared_by.some((entry) => namespaced(entry.frame) === model), `${piece.id}: ${model}`);
  }
});

test("a design note's laws are kept only where the note still names them at the manifest's revision, apart from the declared pieces", (t) => {
  const designed = library.pieces.filter((piece) => piece.where === "design");
  assert.equal(designed.length, overlay.designed.length);
  for (const piece of designed) {
    assert.ok(!manifest.pieces.some((item) => namespaced(item.declared_id) === namespaced(piece.id)), `${piece.id} is not declared`);
    assert.equal(library.familyById.get(piece.family).shelf, "design", `${piece.id} stands on the shelf apart`);
  }
  const common = spawnSync("git", ["-C", ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"], { encoding: "utf8" }).stdout.trim();
  const repo = common ? path.dirname(common) : null;
  if (!repo || spawnSync("git", ["-C", repo, "cat-file", "-e", `${manifest.revision}^{commit}`]).status !== 0) return t.skip("the main checkout, or the manifest's revision, is not here to ask");
  const files = new Map();
  for (const piece of designed)
    for (const note of piece.named_in) {
      if (!files.has(note.path)) files.set(note.path, spawnSync("git", ["-C", repo, "show", `${manifest.revision}:${note.path}`], { encoding: "utf8", maxBuffer: 1 << 26 }).stdout.split("\n"));
      assert.ok(files.get(note.path)[note.line - 1]?.includes(piece.id), `${note.path}:${note.line} does not name ${piece.id} at ${manifest.revision}`);
    }
});

test("the three meanings of null, as the format page defines them, and an empty list as none", async () => {
  const { describe } = await import("../src/lenses/laws_card.js");
  const kv = library.piece("cells.channel.kv1p5_mh@1");
  const kind = library.piece("cells.kind.transporter@1");
  const operator = library.piece("cells.operator.ideal_osmosis_linear_compliance_water@1");
  // Not applicable: a law owns nothing and a kind has no kernels; nothing is said.
  assert.equal(library.nullMeaning(kv, "owns"), "not applicable");
  assert.equal(library.nullMeaning(kind, "kernels"), "not applicable");
  // Not extracted: the pair is in not_extracted.
  assert.equal(library.nullMeaning(kv, "energy"), "not extracted");
  assert.equal(library.nullMeaning(kind, "provenance"), "not extracted");
  assert.equal(library.nullMeaning(operator, "test"), "not extracted");
  // Not stated: the key applies, and the declaration does not state it.
  assert.equal(library.nullMeaning(kv, "test"), "not stated");
  const facts = (piece) => new Map(describe(library, `laws:${piece.id}`).facts);
  assert.equal(facts(kv).get("Test"), kv.declared.test);
  assert.equal(facts(kv).get("Energy"), "not yet extracted in the engine's declarations");
  assert.ok(!facts(kv).has("Owns"), "nothing is said of what does not apply");
  assert.equal(facts(kind).get("Provenance"), "not yet extracted in the engine's declarations");
  assert.ok(!facts(kind).has("Kernels"));
  // An empty list: the declaration lists none.
  assert.equal(facts(kv).get("Reads"), "the declaration lists none");
  // A nested null keeps its field's own meaning: a leak law with no gate has no RK4 step bound; an operator with no split part, no step method.
  assert.equal(facts(library.piece("cells.channel.kleak_always_open@1")).get("Reference RK4 step bound"), "none: a law with no gate");
  assert.equal(facts(library.piece("cells.operator.cell_owned_compartments@1")).get("Step method"), "none");
  const label = { kernels: "Kernels", provenance: "Provenance", test: "Test", reads: "Reads", changes: "Changes", owns: "Owns", writes: "Writes", provides: "Provides", controls: "Controls", ledgers: "Ledgers", energy: "Energy", units: "Units", signs: "Signs", requires: "Requires", laws: "Laws it hosts" };
  // Held on every piece: a null key is said by its meaning, and never by a value.
  for (const piece of library.pieces.filter((item) => item.where === "declared")) {
    const said = facts(piece);
    for (const key of Object.keys(label)) {
      if (piece.declared[key] !== null) continue;
      const meaning = library.nullMeaning(piece, key);
      if (meaning === "not applicable") assert.ok(!said.has(label[key]), `${piece.id}: ${key}`);
      else assert.equal(said.get(label[key]), meaning === "not extracted" ? "not yet extracted in the engine's declarations" : "not stated", `${piece.id}: ${key}`);
    }
    // How it stands, by the one resolver, from the engine's files as they are: a piece the manifest states shows its word,
    // with its scope and its record beside it; every other piece reads "not stated". Nothing here counts how many there are.
    const standing = standingOf(piece.declared.id, library);
    assert.equal(said.get("Status"), standing.words, piece.id);
    if (piece.declared.status) assert.ok(standing.stated && said.get("Status").startsWith(piece.declared.status), `${piece.id}: its level, from the manifest`);
    else assert.equal(said.get("Status"), NOT_STATED, piece.id);
  }
});

test("what the manifest has not exercised yet is said as the format page says it: a status with its source, a page, a work's DOI or URL, a calibrated piece, a scoped read, a piece outside the package", async () => {
  const { describe } = await import("../src/lenses/laws_card.js");
  const fixture = JSON.parse(JSON.stringify(raw));
  const kv = fixture.pieces.find((piece) => piece.id === "cells.channel.kv1p5_mh@1").declared;
  // (Here the page the manifest names in `doc`: the page the tool found by the format page's rule is set aside.)
  delete fixture.pieces.find((piece) => piece.id === "cells.channel.kv1p5_mh@1").page;
  Object.assign(kv, {
    status: "established",
    status_source: "docs/SOME_RECORD.md",
    doc: "docs/library/cells/laws/cells.channel.kv1p5_mh@1.md",
    test: "tests/unit/test_kv1p5.py::test_planted",
    provenance: { tag: "calibrated", source: "a fit to recorded currents", citation: { source: "a paper", place: "table 2", licence: "CC BY 4.0", departures: ["one gate fewer"], works: [{ authors: ["A. Author"], year: 2001, title: "A title", doi: "10.1000/xyz", url: null }, { authors: ["B. Author"], year: 2002, title: "Another", doi: null, url: "https://example.org/b" }] } },
    reads: [{ name: "membrane_area", mode: "reference", stage: "inner", scoped: true }],
    module_path: null,
    line: null,
  });
  const other = new Library(fixture);
  const said = describe(other, "laws:cells.channel.kv1p5_mh@1");
  const facts = new Map(said.facts);
  // A level the declarations state is said with its source and, by the one resolver, its scope or why its scope is not given:
  // never the bare level as if it were whole.
  assert.equal(facts.get("Status"), standingOf(kv.id, other).words);
  assert.match(facts.get("Status"), /^established(; its scope is not given: .+)?$/);
  const record = said.sections[0].items[0];
  assert.ok(record.links[0]?.text === "SOME_RECORD.md" || record.note === "Its record: SOME_RECORD.md", "its record, in short words");
  assert.equal(facts.get("Page"), "docs/library/cells/laws/cells.channel.kv1p5_mh@1.md");
  assert.equal(facts.get("Test"), "tests/unit/test_kv1p5.py::test_planted");
  assert.equal(facts.get("Provenance"), "calibrated");
  assert.equal(facts.get("Rests on"), "a fit to recorded currents");
  assert.equal(facts.get("Departs from it"), "one gate fewer");
  // With no file, the panel names the module the manifest gives (moved by seam F's laws as modules at main 4dda2285).
  assert.equal(facts.get("Declared in"), `${kv.module}, outside the cells package`);
  assert.equal(kv.module, manifest.pieces.find((piece) => piece.declared_id === "cells.channel.kv1p5_mh@1").module);
  const works = said.sections.find((section) => section.title === "Works").items;
  assert.deepEqual(works.map((work) => work.links.map((link) => link.url)), [["https://doi.org/10.1000/xyz"], ["https://example.org/b"]]);
  assert.equal(said.sections.find((section) => section.title === "Reads").items[0].detail, "reference, at the inner stage, only the slots it names");
  assert.ok(said.sources.some((source) => source.path === "docs/library/cells/laws/cells.channel.kv1p5_mh@1.md" && source.revision === manifest.revision), "the page links at the manifest's revision");
  assert.ok(!said.sources.some((source) => !source.path), "no link to a file outside the package");
  // Today: a page is linked where the tool found one at the manifest's revision, and none elsewhere; what the Status row says
  // is the one resolver's (src/lenses/laws_standing.js), never a chip.
  for (const piece of library.pieces.filter((item) => item.where === "declared")) {
    const today = describe(library, `laws:${piece.id}`);
    assert.deepEqual(today.sources.filter((source) => source.path.startsWith("docs/library/")).map((source) => [source.path, source.revision]), piece.page ? [[piece.page.path, manifest.revision]] : [], piece.id);
    assert.equal(today.status, null);
    assert.equal(new Map(today.facts).get("Status"), standingOf(piece.declared.id, library).words, piece.id);
  }
  // A cycle law's form of the fourth kinetics, monomial (null on every law at main 93fc8c2c), and of a kinetics added
  // later with a key no word is written for: each said by what it is, under its own name, its data counted, never poured.
  const formSaid = (form) => {
    const grown = JSON.parse(JSON.stringify(raw));
    Object.assign(grown.pieces.find((piece) => piece.id === "cells.cycle.na_anion_symport_factored@1").declared.fields.cycle, form);
    const said = describe(new Library(grown), "laws:cells.cycle.na_anion_symport_factored@1");
    return { summary: new Map(said.facts).get("Its general form"), items: new Map(said.sections.find((section) => section.title === "Its general form").items.map((item) => [item.label, item.detail])) };
  };
  const monomial = formSaid({ kinetics: "monomial", saturation: [], monomial: { rates: [{ log_k: 0, orders: [], zeta: 0, factors: [], share: 1 }], read_roles: [["H", 1]], standard_state_mM: 1000 } });
  assert.match(monomial.summary, /^monomial kinetics, 1 mode, 2 roles and 5 parameters/);
  assert.match(monomial.items.get("Kinetics"), /^monomial: /);
  assert.equal(monomial.items.get("Its monomial"), "1 rate, one per mode, and 1 read role: roles its kinetics read and never move");
  assert.ok(!monomial.items.has("Its saturation") && !monomial.items.has("saturation"), "another kinetics' empty data says nothing");
  const later = formSaid({ kinetics: "chemiosmotic", saturation: [], chemiosmotic: { coupling: 1, steps: [1, 2] }, phase: [1, 2, 3] });
  assert.equal(later.items.get("Kinetics"), "chemiosmotic: a kinetic form these words do not know yet");
  assert.equal(later.items.get("Its chemiosmotic"), "2 keys");
  assert.equal(later.items.get("phase"), "3 entries");
  // The fifth kinetics, serial_loaded (FR-78, at main c7765550a), on the law that declares it: said in the module's words, its
  // data as a sentence of what each field is (forms.py's SerialLoadedForm).
  const serialSaid = describe(library, "laws:cells.cycle.ion_rotary_serial@1");
  const serial = { summary: new Map(serialSaid.facts).get("Its general form"), items: new Map(serialSaid.sections.find((section) => section.title === "Its general form").items.map((item) => [item.label, item.detail])) };
  assert.match(serial.summary, /^serial loaded kinetics, 1 mode, 1 role and 3 parameters/);
  assert.match(serial.items.get("Kinetics"), /^serial loaded: a reversible loaded motor of two steps in series/);
  assert.equal(serial.items.get("Its serial loaded"), "the intermediate state's energy is the parameter intermediate_energy_kT; the drive is split 0.5 across the chemical step; ion at N inhibits the attempt rate, by the parameter inhibition_k_mM");
  assert.ok(!serial.items.has("serial_loaded") && !serial.items.has("Its monomial"), "its data is said once, and another kinetics' null data says nothing");
  // On every other cycle law the new key is null and says nothing.
  assert.ok(!new Map(describe(library, "laws:cells.cycle.ion_rotary_step@1").sections.find((section) => section.title === "Its general form").items.map((item) => [item.label, item.detail])).has("serial_loaded"));
  // An exact integer affine count (FR-82, at main 386ba27aa; the format page, "Cycle laws": {parameter, scale, offset}), on
  // the law that declares the first: said as the engine's library page writes it, n_H − 1, signed as a whole in its mode and
  // unsigned in what it changes; and two the manifest does not hold yet, a count with no offset and one of negative scale.
  const synthaseSaid = describe(library, "laws:cells.cycle.proton_coupled_atp_synthase_stoichiometric@1");
  const synthase = new Map(synthaseSaid.sections.find((section) => section.title === "Its general form").items.map((item) => [item.label, item.detail]));
  assert.equal(synthase.get("Mode synthesis"), "per forward cycle: ADP at N −1, Pi at N −1, ATP at N +1, H at N +(n_H − 1), H at P −n_H");
  assert.equal(synthaseSaid.sections.find((section) => section.title === "Changes").items.find((item) => item.label === "H@N").detail, "n_H − 1 per forward cycle");
  const affine = formSaid({ modes: [["m", [{ parameter: "n_Na", scale: 2, offset: 0 }, { parameter: "n_Na", scale: -1, offset: 3 }]]] });
  assert.match(affine.items.get("Mode m"), /^per forward cycle: \S+ at [NP] \+2×n_Na, \S+ at [NP] −\(n_Na − 3\)$/);
  // An exact integer linear count of several parameters (FR-86, at main d7788d4c4; forms.py's Linear, {terms, offset}), on the
  // law that declares the first: n_H − n_ATP, as the engine's library page writes it; and one of negative first term, with an offset.
  const multiSaid = describe(library, "laws:cells.cycle.proton_coupled_multi_atp_synthase@1");
  const multi = new Map(multiSaid.sections.find((section) => section.title === "Its general form").items.map((item) => [item.label, item.detail]));
  assert.equal(multi.get("Mode synthesis"), "per forward cycle: ADP at N −n_ATP, Pi at N −n_ATP, ATP at N +n_ATP, H at N +(n_H − n_ATP), H at P −n_H, Water at P +n_ATP");
  assert.equal(multiSaid.sections.find((section) => section.title === "Changes").items.find((item) => item.label === "H@N").detail, "n_H − n_ATP per forward cycle");
  const linear = formSaid({ modes: [["m", [{ terms: [["n_Na", 2], ["n_K", -1]], offset: 1 }, { terms: [["n_Na", -1], ["n_K", 3]], offset: 0 }]]] });
  assert.match(linear.items.get("Mode m"), /^per forward cycle: \S+ at [NP] \+\(2×n_Na − n_K \+ 1\), \S+ at [NP] −\(n_Na − 3×n_K\)$/);
  for (const id of ["proton_coupled_atp_synthase_stoichiometric", "proton_coupled_multi_atp_synthase", "nadh_quinone_oxidoreductase_nonpumping", "quinol_oxygen_proton_cycle", "pep_sugar_phosphotransferase"]) {
    assert.doesNotMatch(JSON.stringify(describe(library, `laws:cells.cycle.${id}@1`)), /\[object|undefined|NaN/, id);
  }
  for (const detail of [...monomial.items.values(), ...later.items.values(), ...serial.items.values(), ...synthase.values(), ...affine.items.values(), ...multi.values(), ...linear.items.values()]) assert.doesNotMatch(detail, /[{}"]/, "no data poured");
});

// ------------------------------------------------------------ the law-port inventory's table

// The inventory D211's first step made (cells.law_port_inventory@1), a working record of the engine's lead, read where it is
// kept, never written: the table is held to it where it is on this machine (LAW_PORT_INVENTORY names another copy).
const PORT_INVENTORY = process.env.LAW_PORT_INVENTORY || "/mnt/workspaces/Cells/law-port-20261117/inventory.json";
// An inventory shaped as the tool reads one, from the table's own rows: the facts the tool copies, and words that satisfy it.
const inventoryOf = (table, change = (rows) => rows) => ({
  ...table.inventory,
  counts: { owner_mark: { ...table.counts.marks } },
  rows: change(table.rows.map((row) => ({
    law_id: row.law,
    atlas_units: row.units.join(", "),
    owner: { mark: row.mark, owner: row.mark === "fold into an owner's planned law" ? "Cardiac lane (a fixture)" : "A fixture's owner" },
    tests: { test_class: row.test_class },
  }))),
});

test("the law-port table is the tool's reading of the inventory: four facts a row, the inventory's kind, made and head, and its counts", (t) => {
  assert.equal(port.format, LAW_PORT_FORMAT);
  assert.deepEqual(Object.keys(port), ["format", "note", "inventory", "counts", "rows"]);
  assert.deepEqual(Object.keys(port.inventory), ["kind", "made", "head"]);
  assert.match(port.inventory.kind, /^cells\.law_port_inventory@1( \(.*\))?$/);
  assert.match(port.inventory.head, /^[0-9a-f]{40}$/);
  assert.ok(!MACHINE.test(JSON.stringify(port)), "a machine path leaked into the table");
  assert.ok(contract.includes(LAW_PORT_FORMAT), "the contract names the table's format");
  // The counts the tool holds it to: 47 laws to port as is, 5 to fold into the cardiac lane's, 2 that are not a port; 38 units.
  assert.deepEqual(port.counts.marks, { "port as is": 47, "fold into an owner's planned law": 5, "not a port": 2 });
  assert.equal(port.counts.rows, 54);
  assert.equal(port.rows.length, 54);
  assert.equal(new Set(port.rows.flatMap((row) => row.units)).size, 38);
  assert.equal(port.counts.units, 38);
  for (const row of port.rows) {
    assert.deepEqual(Object.keys(row), ["law", "has_id", "units", "mark", "test_class"], row.law);
    assert.equal(row.has_id, /^[A-Za-z_][A-Za-z0-9_.]*@[0-9]+$/.test(row.law), row.law);
    if (row.mark === "port as is") assert.ok(["a", "b"].includes(row.test_class), `${row.law}: "tested" needs a passing test`);
  }
  // The inventory is older than the manifest wherever a law was ported after it was made, and the table stays the
  // inventory's copy. A row whose law the manifest declares since is a port that happened: so it can only be a row
  // marked "port as is", under a law ID of its own (a law folded into another, or one that is not a port, cannot turn up
  // declared under its own ID). The page says no mark's words for such a row: its units open the declared law through
  // a door (held unit by unit in the doors' test below). The documents say how many such rows there are, and are held
  // to the number here, so that the next one is noticed where it is written.
  const declaredIds = new Set(manifest.pieces.flatMap((piece) => [piece.id, piece.declared_id, namespaced(piece.declared_id)]));
  const overtaken = port.rows.filter((row) => declaredIds.has(library.resolve(row.law)));
  for (const row of overtaken) assert.ok(row.has_id && row.mark === "port as is", `${row.law} is declared by an active model now, and its row is marked "${row.mark}": those words no longer hold of it`);
  const spelled = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"][overtaken.length] ?? String(overtaken.length);
  for (const name of ["README.md", "docs/LAWS_LIBRARY.md"]) {
    const told = /(\w+) of its rows' laws/i.exec(readFileSync(path.join(ROOT, name), "utf8").replace(/\s+/g, " "))?.[1];
    if (overtaken.length) assert.equal(told?.toLowerCase(), spelled, `${name} says how many of the table's rows the manifest has overtaken (${overtaken.map((row) => row.law).join(", ")})`);
    else assert.equal(told, undefined, `${name} still speaks of rows whose laws are declared, and the table has none`);
  }
  // The tool reads only what it copies: rows of the inventory's shape give the table back, byte for byte.
  mkdirSync(path.join(ROOT, "out"), { recursive: true });
  const scratch = mkdtempSync(path.join(ROOT, "out", "law-port-"));
  try {
    const file = path.join(scratch, "inventory.json");
    writeFileSync(file, JSON.stringify(inventoryOf(port)));
    const run = portTool(["--inventory", file, "--out", "-"]);
    assert.equal(run.status, 0, run.stderr);
    assert.equal(run.stdout, readFileSync(PORT_PATH, "utf8"));
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
  // The inventory itself, where it is kept on this machine: the same bytes, while it is the one the table names.
  if (!existsSync(PORT_INVENTORY)) return t.diagnostic("the law-port inventory is not on this machine (set LAW_PORT_INVENTORY): the table is held to its own rows only");
  const inventory = JSON.parse(readFileSync(PORT_INVENTORY, "utf8"));
  if (["kind", "made", "head"].some((key) => inventory[key] !== port.inventory[key])) return t.diagnostic(`the inventory is another than the table names (${inventory.made} at ${String(inventory.head).slice(0, 8)}): make the table again`);
  const run = portTool(["--inventory", PORT_INVENTORY, "--out", "-"]);
  assert.equal(run.status, 0, run.stderr);
  assert.equal(run.stdout, readFileSync(PORT_PATH, "utf8"), "making the table again from the inventory gives the committed bytes");
});

test("the tool refuses an inventory of another kind, and one whose rows do not hold what the page says of them", () => {
  mkdirSync(path.join(ROOT, "out"), { recursive: true });
  const scratch = mkdtempSync(path.join(ROOT, "out", "law-port-refused-"));
  const first = (mark) => (rows) => rows.findIndex((row) => row.owner.mark === mark);
  const changing = (mark, edit) => (rows) => rows.map((row, index) => (index === first(mark)(rows) ? edit(JSON.parse(JSON.stringify(row))) : row));
  try {
    for (const [inventory, says] of [
      [{ ...inventoryOf(port), kind: "cells.law_port_inventory@2" }, /not a cells\.law_port_inventory@1 inventory/],
      [{ ...inventoryOf(port), kind: "cells.protein_catalogue.law_inventory@2" }, /not a cells\.law_port_inventory@1 inventory/],
      [{ ...inventoryOf(port), kind: undefined }, /not a cells\.law_port_inventory@1 inventory/],
      [inventoryOf(port, changing("port as is", (row) => ({ ...row, owner: { ...row.owner, mark: "not a port" } }))), /the marks are/],
      [inventoryOf(port, changing("port as is", (row) => ({ ...row, owner: { ...row.owner, mark: "port later" } }))), /a mark the page has no words for/],
      [inventoryOf(port, changing("port as is", (row) => ({ ...row, atlas_units: `${row.atlas_units}, U99` }))), /the rows name 39 units, not 38/],
      [inventoryOf(port, changing("port as is", (row) => ({ ...row, tests: { test_class: "c" } }))), /not a passing one/],
      [inventoryOf(port, changing("port as is", (row) => ({ ...row, tests: { test_class: "d" } }))), /not a passing one/],
      [inventoryOf(port, changing("fold into an owner's planned law", (row) => ({ ...row, owner: { ...row.owner, owner: "D193 (a fixture)" } }))), /not into the cardiac lane's laws/],
      [inventoryOf(port, (rows) => [...rows, rows[0]]), /listed twice/],
      [{ ...inventoryOf(port), counts: { owner_mark: { "port as is": 46, "fold into an owner's planned law": 6, "not a port": 2 } } }, /the inventory's own counts of its marks/],
    ]) {
      const file = path.join(scratch, "inventory.json");
      writeFileSync(file, JSON.stringify(inventory));
      const run = portTool(["--inventory", file, "--out", path.join(scratch, "law_port.json")]);
      assert.equal(run.status, 2, String(says));
      assert.match(run.stderr, says);
      assert.ok(!existsSync(path.join(scratch, "law_port.json")), "nothing is written");
    }
    // The kind with no words in brackets is the same kind.
    writeFileSync(path.join(scratch, "inventory.json"), JSON.stringify({ ...inventoryOf(port), kind: "cells.law_port_inventory@1" }));
    assert.equal(portTool(["--inventory", path.join(scratch, "inventory.json"), "--out", "-"]).status, 0);
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
});

test("each mark's words are the lead's, letter for letter, in one place, and every row of the table has its own", () => {
  // The words given to the viewer on 17 November 2026, for this merge (D211); those for "port as is" brought level with
  // D386 and D454 on 16 December 2026, in the engine lead's suggested wording.
  assert.deepEqual(PORT_PHRASES, {
    "port as is": "Listed in Cells' law inventory, implemented in older code and tested; not yet declared by an active model. Retained in the engine's live laws for later porting (D211, D386); unscheduled under D454.",
    "fold into an owner's planned law": "Listed in the law inventory; to be rebuilt as the cardiac lane's laws (D211).",
    "not a port": {
      "mitochondrial_passive_continuous_si@1": "Covered by the mitochondria design (D193)",
      "junction_flux() of emt_mirna_pair@1 (no ID)": "A feature request (FR-16)",
    },
  });
  assert.deepEqual(Object.keys(PORT_PHRASES), Object.keys(port.counts.marks), "the marks in the table's order");
  for (const row of port.rows) {
    const phrase = phraseOf(row);
    assert.ok(phrase, `${row.law}: no words for its mark`);
    assert.equal(phrase, MOVED_SINCE[row.law] ?? (typeof PORT_PHRASES[row.mark] === "string" ? PORT_PHRASES[row.mark] : PORT_PHRASES[row.mark][row.law]), row.law);
  }
  // The laws the engine has moved on from since the inventory (D386) have words of their own, each a row of the table.
  assert.deepEqual(Object.keys(MOVED_SINCE).sort(), ["cell_zone_transporter@1", "ncx_3na_1ca_symmetric_barrier@1", "nkcc_reversible_tanh@1"]);
  for (const law of Object.keys(MOVED_SINCE)) assert.ok(port.rows.some((row) => row.law === law), law);
  // A law that is not a port has words of its own only where it is a row of that mark: none is kept for a row that is gone.
  assert.deepEqual(Object.keys(PORT_PHRASES["not a port"]).sort(), port.rows.filter((row) => row.mark === "not a port").map((row) => row.law).sort());
  // The words are written only there: no other source of the page holds them.
  const sources = ["laws_card.js", "proteins.js", "protein_shelves.js", "machines_card.js"].map((name) => readFileSync(path.join(ROOT, "src", "lenses", name), "utf8")).join("\n");
  for (const phrase of [PORT_PHRASES["port as is"], PORT_PHRASES["fold into an owner's planned law"], ...Object.values(PORT_PHRASES["not a port"]), ...Object.values(MOVED_SINCE)]) assert.ok(!sources.includes(phrase), phrase);
});

test("a unit's laws of several marks say each, in the marks' order, and a law with no row, or a row with no words, keeps the earlier words", () => {
  const rows = [
    { law: "a_law@1", has_id: true, units: ["U98"], mark: "port as is", test_class: "a" },
    { law: "b_law@1", has_id: true, units: ["U98"], mark: "fold into an owner's planned law", test_class: "a" },
    { law: "c_law@1", has_id: true, units: ["U98"], mark: "port as is", test_class: "b" },
    { law: "junction_flux() of emt_mirna_pair@1 (no ID)", has_id: false, units: ["U98"], mark: "not a port", test_class: "b" },
    { law: "e_law@1", has_id: true, units: ["U98"], mark: "not a port", test_class: "b" },
    { law: "f_law@1", has_id: true, units: ["U97"], mark: "port as is", test_class: "a" },
  ];
  const table = { format: LAW_PORT_FORMAT, rows };
  const laws = ["b_law@1", "a_law@1", "d_law@1", "junction_flux() in a profile of a model (no constant)", "membrane_flux() in a profile of a model (no constant)", "c_law@1", "e_law@1", "f_law@1"];
  const { lines, uncovered } = portLines(table, "U98", laws, laws);
  assert.deepEqual(lines.map((line) => line.label), [
    `a_law@1, c_law@1: ${PORT_PHRASES["port as is"]}`,
    `b_law@1: ${PORT_PHRASES["fold into an owner's planned law"]}`,
    `junction_flux() in a profile of a model (no constant): ${PORT_PHRASES["not a port"]["junction_flux() of emt_mirna_pair@1 (no ID)"]}`,
  ]);
  // No row (d_law@1); words of another function (membrane_flux()); a row with no words (e_law@1); a row of another unit (f_law@1).
  assert.deepEqual(uncovered, ["d_law@1", "membrane_flux() in a profile of a model (no constant)", "e_law@1", "f_law@1"]);
  // The row with no ID matches nothing where the unit has two laws with no ID that begin with its word.
  const two = ["junction_flux() in one profile (no constant)", "junction_flux() in another (no constant)"];
  assert.deepEqual(portLines(table, "U98", two, two).uncovered, two);
  // A table of another format, or none, says nothing new.
  assert.equal(portTable({ law_port: { ...table, format: "cells.visualizer.law_port@2" } }), null);
  assert.equal(portTable({}), null);
  assert.deepEqual(portLines(null, "U98", laws, laws), { lines: [], uncovered: laws });
});

// ------------------------------------------------------------ the view, without a browser

function lensFor({ moving = false, width = 1600, height = 1000, dark = false } = {}) {
  const shown = [];
  const labels = {
    shown,
    add: (spec) => {
      const item = { ...spec, hidden: false, element: { classList: { toggle() {}, add() {}, remove() {} }, style: {} } };
      shown.push(item);
      return item;
    },
    clear: () => shown.splice(0),
    remove: (item) => shown.splice(shown.indexOf(item), 1),
  };
  const palette = dark
    ? { ghost: "#8496a8", fg: "#e6edf3", plate: "#172836", edge: "#95a6b7", plateEdge: "#314a60", accent: "#5b9dee", bg: "#0b151e", dark: true }
    : { ghost: "#77889a", fg: "#12283a", plate: "#e3eaf1", edge: "#566878", plateEdge: "#bccad7", accent: "#1f6fd0", bg: "#eef2f6", dark: false };
  const camera = new THREE.PerspectiveCamera(34, width / height, 0.1, 5000);
  const dressed = [], bloom = [], glows = new Set(), flights = [];
  const place = (view) => {
    camera.position.copy(view.target).add(new THREE.Vector3(Math.sin(view.azimuth) * Math.sin(view.polar), Math.cos(view.polar), Math.cos(view.azimuth) * Math.sin(view.polar)).multiplyScalar(view.distance));
    camera.lookAt(view.target);
    camera.updateMatrixWorld();
  };
  const stage = {
    palette, scene: new THREE.Scene(), camera, width, height, reducedMotion: !moving, invalidate() {},
    rig: { setView: place, flyTo: (view) => flights.push(view), distance: 100 },
    dress: (fit) => dressed.push(fit),
    setBloom: (strength) => bloom.push(strength),
    glow: (object, on = true) => (on ? glows.add(object) : glows.delete(object)),
  };
  const lens = new LawsLens(stage, { raw: { laws: raw } }, labels);
  lens.activate();
  return { lens, stage, shown, dressed, bloom, glows, flights, place, camera };
}
const expectedSlots = (piece) => {
  const out = new Set();
  for (const entry of piece.declared_by) {
    const frame = frameById.get(entry.frame);
    if (entry.how === "inner") out.add(`${frame.id}|${entry.via}`);
    else frame.rows.forEach((row, r) => row.pieces.forEach((id, index) => id === (entry.how === "kind" ? entry.via : piece.id) && out.add(`${frame.id}|${r}|${index}`)));
  }
  return out;
};

test("atlas bridges and model comparisons preserve each declaration and each route through a model", () => {
  const graph = new LawConnections(library);
  for (const frame of library.frames) {
    const members = library.piecesOf(frame.id);
    const entries = [...graph.bundles.values()].filter((b) => b.model === frame.id).flatMap((b) => b.entries);
    assert.equal(entries.length, members.size);
    assert.deepEqual(new Set(entries.map((e) => e.piece.id)), members);
    for (const e of entries) assert.ok(e.piece.declared_by.some((d) => d.frame === frame.id && d.how === e.how && d.via === e.via));
    for (const other of library.frames) {
      const [left, both, right] = graph.compare(frame.id, other.id);
      const ids = (group) => new Set(group.map((p) => p.id));
      assert.deepEqual(ids([...left, ...both]), members);
      assert.deepEqual(ids([...both, ...right]), library.piecesOf(other.id));
      assert.equal(ids([...left, ...both, ...right]).size, left.length + both.length + right.length);
    }
  }
  const crossing = [...graph.bundles.values()].find((b) => b.entries.some((e) => e.how === "inner"));
  assert.ok(graph.describe(bridgeKey(crossing.model, crossing.family)).opens.some((group) => group.title === "Via inner model" && group.count));
});

test("tracing follows the declaration, and a field links to another operator only with explicit same-revision Engine evidence", () => {
  const scene = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
  const graph = new LawConnections(library, scene),
    p = library.piece("cells.operator.site_occupant_replacement@1"),
    rows = graph.neighbours(p);
  assert.deepEqual(
    rows.filter((e) => e.verb === "requires").map((e) => e.id),
    p.declared.requires.laws.map((id) => "laws:" + library.piece(id).id),
  );
  assert.deepEqual(
    rows.filter((e) => e.verb === "writes").map((e) => e.name),
    Object.keys(p.declared.writes),
  );
  const id = fieldKey(p.id, "writes", "site_bound_increment_fmol");
  assert.ok(graph.describe(id).opens.some((g) => g.title.includes("Engine map") && g.items.some((e) => e.id === "laws:cells.operator.site_occupancy@1")));
  const different = new LawConnections(library, { ...scene, meta: { revision: "00000000" } });
  assert.equal(different.describe(id).opens.length, 1);
  assert.equal(graph.describe(fieldKey(p.id, "writes", "unlisted")), null);
  assert.deepEqual(graph.neighbours(library.pieces.find((p) => !p.declared)), []);
  const lumen = library.piece("cells.assembly_mechanics.permeating_lumen@1");
  const elasticity = library.piece("cells.assembly_mechanics.area_elasticity@1");
  assert.equal(lumen.family, "assembly");
  assert.equal(elasticity.family, "assembly");
  assert.ok(graph.neighbours(lumen).some((e) => e.verb === "reads" && e.id === "laws:" + elasticity.id && lumen.declared.fields.reads.includes(e.note)));
  assert.ok(graph.neighbours(elasticity).some((e) => e.verb === "readBy" && e.id === "laws:" + lumen.id));
  const router = library.piece("cells.operator.liquid_routing@1");
  const routing = graph.neighbours(router);
  const bath = "laws:cells.operator.scheduled_bath_composition@1";
  assert.ok(routing.some((e) => e.id === bath && e.verb === "scoped_conflict" && e.note.includes("check overlap")));
  assert.ok(!routing.some((e) => e.id === bath && e.verb === "conflicts"));
  assert.ok(routing.some((e) => e.id === "laws:cells.operator.scheduled_membrane_insertion@2" && e.verb === "conflicts"));
  assert.ok(!different.neighbours(router).some((e) => e.verb === "scoped_conflict"));
});

test("the two atlas layouts keep their landmarks and draw budget as the catalogue grows to a thousand entries", () => {
  const enlarged = structuredClone(raw),
    frame = enlarged.models.find((m) => m.id === "cells.model.assembly_lineages@2");
  const row = frame.declared.rows.find((r) => r.piece === "law"),
    original = enlarged.pieces.find((p) => p.id === row.id);
  while (enlarged.pieces.length < 1000) {
    const id = "cells.size_example_" + enlarged.pieces.length + "@1";
    enlarged.pieces.push({ ...original, id, declared: { ...original.declared, id, declared_id: id } });
    frame.declared.rows.push({ ...row, id, declared_id: id });
  }
  const draw = (l) => {
    const view = new AtlasDrawing();
    drawAtlas(view, { library: l, graph: new LawConnections(l), primary: null, family: null, filter: {}, matches: () => true }, atlasColours({}));
    view.finish();
    const places = l.families.map((f) => {
      const p = view.anchors.get("laws:family/" + f.id);
      return [p.x, p.z];
    });
    const result = { places, draws: view.root.children.length, allFamilies: l.families.length };
    view.dispose();
    return result;
  };
  // Ordering can change when a registry adds an earlier name.
  enlarged.pieces.reverse();
  const larger = new Library(enlarged);
  assert.deepEqual(draw(larger), draw(library));
  const sky = (catalogue) => {
    const drawing = new AtlasDrawing(), light = new StarLight(), map = starLayout(catalogue);
    drawStars(drawing, { library: catalogue, graph: new LawConnections(catalogue), mode: "atlas",
      filter: {}, matches: () => true, family: original.family, light, map });
    drawing.finish();
    assert.equal(map.stars.size, catalogue.pieces.length);
    for (const [id, point] of map.stars) assert.equal(drawing.anchors.get("laws:" + id), point);
    // Dense families remain completely pickable while the number of text labels stays bounded.
    assert.ok(drawing.labels.filter(label => label.kind === "star-piece").length <= 14);
    const draws = drawing.root.children.length + light.root.children.length;
    drawing.dispose();
    light.dispose();
    return { map, draws };
  };
  const smallSky = sky(library), largeSky = sky(larger);
  assert.equal(largeSky.draws, smallSky.draws);
  assert.deepEqual(smallSky.map.families, largeSky.map.families);
  for (const [id, point] of smallSky.map.stars) assert.deepEqual(largeSky.map.stars.get(id), point, id);
});

test("the wall holds every piece of the list, a bar for each in its family's column", () => {
  const { lens } = lensFor();
  const bars = lens.layout.bars.filter((bar) => bar.id);
  assert.equal(bars.length, raw.pieces.length);
  assert.deepEqual(new Set(bars.map((bar) => bar.id)), new Set(raw.pieces.map((piece) => piece.id)));
  for (const family of raw.families) {
    assert.equal(bars.filter((bar) => bar.family === family.id).length, raw.pieces.filter((piece) => piece.family === family.id).length, family.id);
    assert.ok(bars.filter((bar) => bar.family === family.id).every((bar) => byId.get(bar.id).family === family.id), family.id);
  }
  // Each form is where the piece stands: solid where declared, an outline for a design note's.
  const form = { declared: "solid", design: "design" };
  for (const bar of lens.layout.bars) if (bar.id) assert.equal(bar.form, form[byId.get(bar.id).where], bar.id);
  // Every bar is one size: nothing on the wall is narrower or set apart within its column.
  const bars2 = lens.layout.bars.filter((bar) => bar.id);
  assert.equal(new Set(bars2.map((bar) => `${bar.w}|${bar.h}|${bar.d}`)).size, 1);
});

test("a chosen piece lights exactly the slots that declare it, and draws a line to each", () => {
  const { lens } = lensFor();
  for (const piece of library.pieces) {
    lens.setSelection(`laws:${piece.id}`);
    const lit = lens.lights();
    assert.deepEqual(new Set([...lit.cards, ...lit.blocks]), expectedSlots(piece), piece.id);
    assert.deepEqual([...lit.bars], [piece.id], `${piece.id}: only its own bar is lit`);
    assert.equal(lens.routes.length, expectedSlots(piece).size, `${piece.id}: one route to each slot`);
    assert.ok(lens.lines.children.length <= 1, `${piece.id}: all its routes are one mesh, one draw`);
  }
});

test("a chosen frame lights exactly its pieces on the wall", () => {
  const { lens } = lensFor();
  for (const frame of library.frames) {
    lens.setSelection(`laws:${frame.id}`);
    const expected = new Set(library.pieces.filter((piece) => piece.declared_by.some((entry) => entry.frame === frame.id)).map((piece) => piece.id));
    assert.deepEqual(lens.lights().bars, expected, frame.id);
    assert.equal(lens.routes.length, frame.rows.reduce((sum, row) => sum + row.pieces.length, 0), `${frame.id}: a route from each of its slots`);
  }
});

test("search, family and where narrow the wall; the arrow keys step through what passes", () => {
  const { lens } = lensFor();
  const families = new Map(raw.families.map((family) => [family.id, family.label]));
  const matches = (piece, words) => [piece.id, piece.declared?.id, piece.declared?.interface, piece.kind, piece.declared?.module_path, families.get(piece.family)].some((text) => text && String(text).toLowerCase().includes(words));
  const order = (keep) => raw.families.flatMap((family) => library.pieces.filter((piece) => piece.family === family.id && keep(piece))).map((piece) => `laws:${piece.id}`);
  // Two words find pieces by their file: the composite's operators and the inner model's kinds, in their folders since the
  // engine's second source move (src/cells/operators/, src/cells/kinds/). A word that finds nothing would hold nothing.
  for (const words of ["calcium", "kir2", "proton", "src/cells/operators/", "src/cells/kinds/", "cycle_law"]) {
    lens.setQuery(words);
    assert.ok(library.pieces.some((piece) => matches(piece, words)), `the search word ${words} finds no piece`);
    assert.deepEqual(lens.order(), order((piece) => matches(piece, words)), words);
    const found = lens.layout.bars.filter((bar) => bar.id && matches(byId.get(bar.id), words));
    for (const bar of found) {
      const slot = lens.barSlot.get(bar.id)[0];
      assert.ok(bar.form === "design" || lens.wall[slot.set].target[slot.index] > 0, `${bar.id} is found and stays flush`);
    }
  }
  lens.setQuery("");
  lens.setMark("split");
  assert.equal(lens.order().length, raw.pieces.filter((piece) => piece.family === "split").length);
  lens.setMark("all");
  lens.setMode("design");
  assert.deepEqual(lens.order(), order((piece) => piece.where === "design"));
  lens.setMode("all");
  lens.setSelection(null);
  const all = order(() => true);
  const first = lens.step(1);
  assert.equal(first, all[0]);
  lens.setSelection(first);
  assert.equal(lens.step(1), all[1]);
  assert.equal(lens.step(-1), all.at(-1));
});

test("every piece and every frame can be chosen by id; the list holds every id the view accepts", () => {
  const { lens } = lensFor();
  const listed = lens.sections().flatMap((section) => section.entities.map((entity) => entity.id));
  const expected = [...raw.pieces.map((piece) => piece.id), ...raw.models.map((model) => model.id), ...[...library.rowOnly.values()].map((row) => row.id), ...[...library.legacy.values()].map((item) => item.id)];
  // And the list of every Lean claim, before the page has read the claims (each claim is listed once it has).
  assert.deepEqual(new Set(listed), new Set([...expected.map((id) => `laws:${id}`), LIST_ID]));
  assert.equal(listed.length, new Set(listed).size, "no id is listed twice");
  for (const id of listed) {
    assert.ok(lens.has(id), id);
    lens.setSelection(id);
    assert.equal(lens.selected, id);
    assert.ok(lens.describe(id)?.label, `${id}: the panel has nothing to say`);
  }
  assert.equal(lens.has("cells.channel.kv1p5_mh@1"), false, "a bare engine id is not this view's");
  // Either spelling of a declared ID names one piece (D185), and the view draws it by its declared spelling.
  lens.setSelection("laws:cells.channel.kv1p5_mh@1");
  assert.equal(lens.selected, "laws:cells.channel.kv1p5_mh@1");
  lens.setSelection("laws:cells.cycle.atp_driven_transporter_mass_action_positive@1");
  assert.equal(lens.selected, "laws:cells.cycle.atp_driven_transporter_mass_action_positive@1");
  // Any other ID is answered: the declarations do not list it.
  assert.equal(lens.has("laws:nothing@1"), true);
  assert.match(lens.describe("laws:nothing@1").plain, /^The engine's declarations do not list nothing@1/);
  assert.equal(lens.has("laws:not an id"), false);
  for (const section of lens.sections()) for (const entity of section.entities) assert.ok(typeof entity.keywords === "string", `${entity.id}: the list's search finds it by its words`);
});

test("a piece is chosen by pointer: a ray at its bar or its slot hits it", () => {
  const { lens } = lensFor();
  lens.root.updateMatrixWorld(true);
  const raycaster = new THREE.Raycaster();
  const pickAt = (point) => {
    raycaster.set(point.clone().add(new THREE.Vector3(0, 0, 40)), new THREE.Vector3(0, 0, -1));
    for (const hit of raycaster.intersectObjects([lens.root], true)) {
      let id = null, through = false;
      for (let node = hit.object; node; node = node.parent) {
        if (node.userData.unpickable) through = true;
        if (id === null && node.userData.pick) id = typeof node.userData.pick === "function" ? node.userData.pick(hit) : node.userData.pick;
      }
      if (!through && id) return id;
    }
    return null;
  };
  for (const id of ["cells.channel.kv1p5_mh@1", "cells.kind.transporter@1", "cells.operator.ideal_osmosis_linear_compliance_water@1", "junction_ungated@1"]) assert.equal(pickAt(lens.barPoint(id)), `laws:${id}`, id);
  const card = lens.cardList.find((item) => item.piece === "cells.cycle.nak_atp_mass_action_positive@1");
  assert.equal(pickAt(new THREE.Vector3(card.x, card.y, card.z)), "laws:cells.cycle.nak_atp_mass_action_positive@1");
});

test("a piece's panel says what the manifest states of it, links its files at the manifest's revision, and shows no level it does not give", () => {
  const { lens } = lensFor();
  for (const piece of library.pieces.filter((item) => item.where === "declared")) {
    const d = piece.declared;
    const entity = lens.describe(`laws:${piece.id}`);
    const facts = new Map(entity.facts);
    assert.equal(entity.status, null, piece.id);
    assert.equal(facts.get("Interface"), d.interface, piece.id);
    assert.equal(facts.get("Family"), d.family, piece.id);
    // A model whose standing the engine's files state says only that its card gives it.
    assert.equal(facts.get("Models"), d.models.map((model) => (standingOf(model, library)?.stated ? `${model} (its standing is on its card)` : model)).join(", "), piece.id);
    assert.equal(facts.get("Declared in"), `${d.module_path}, line ${d.line}`, piece.id);
    assert.equal(facts.get("Status"), standingOf(d.id, library).words, `${piece.id}: the Status row is the resolver's`);
    // Where it is declared, and each kernel, linked at the manifest's revision; nothing else of the engine's but the records
    // its standing is copied from, which the resolver gives (at their pinned revision, where one is given).
    // (A standing's records are linked in its own part of the card, each path split from its anchor, never among these.)
    const own = entity.sources.filter((source) => source.revision);
    assert.ok(own.every((source) => source.revision === manifest.revision), piece.id);
    assert.ok(own.some((source) => source.path === d.module_path && source.where.startsWith(`line ${d.line}`)), `${piece.id}: where it is declared`);
    for (const kernel of Object.values(d.kernels || {})) if (kernel.module_path) assert.ok(own.some((source) => source.path === kernel.module_path), `${piece.id}: its kernel ${kernel.function}`);
    assert.equal(entity.sources.length, own.length, `${piece.id}: no source but the manifest's`);
    // Its provenance tag in the format page's words; a citation with its place, licence and departures.
    if (d.provenance) assert.equal(facts.get("Provenance"), { parity: "moved from an older family (moving is not calibrating)", cited: "cited", calibrated: "calibrated" }[d.provenance.tag], piece.id);
    if (d.provenance?.citation) for (const label of ["Cited", "Where in it", "Licence", "Departs from it"]) assert.ok(facts.get(label), `${piece.id}: ${label}`);
    // Its interface's own fields, each by its name in the format page's words (or its own key where the page has none).
    const named = { code: "Code", gates: "Gates", rk4_step_s: "Reference RK4 step bound", moves: "Moves per forward cycle", model_key: "Definition key", parts: "Parts of the step", step_method: "Step method", cycle: "Its general form", stage_term: "Stage term", material_term: "Material term", charge_bound: "Bound on a charged row", material_bound: "Bound on a neutral row", forms: "Forms" };
    for (const key of Object.keys(d.fields)) if (named[key]) assert.ok(facts.has(named[key]), `${piece.id}: ${key}`);
    // A step term or bound the law has none of, and `forms` null, say "none" (the format page: "or is null where the law
    // has none"); a kernel's name where it has one; `forms` in the page's words for its value.
    for (const key of ["stage_term", "material_term", "charge_bound", "material_bound", "forms"]) {
      if (!(key in d.fields)) continue;
      const value = d.fields[key];
      if (value === null) assert.equal(facts.get(named[key]), "none", `${piece.id}: ${key}`);
      else if (key === "forms" && Array.isArray(value)) assert.ok(value.every(([name]) => facts.get(named[key]).includes(name)), piece.id);
      else if (key === "forms") assert.match(facts.get(named[key]), new RegExp(`^${value}: `), `${piece.id}: ${key}`);
      else assert.equal(facts.get(named[key]), value, `${piece.id}: ${key}`);
      assert.ok(!facts.has(key), `${piece.id}: no row under the raw key ${key}`);
    }
    // A cycle law's general form (the format page: "`cycle`: its general form"), in words: no row under the raw key, no
    // data poured, a null key of the form unsaid, and where the form carries the law its null kernels unsaid too.
    if (d.fields?.cycle) {
      assert.ok(!facts.has("cycle") && !facts.has("kinetics") && !facts.has("domain_valid"), piece.id);
      const form = entity.sections.find((section) => section.title === "Its general form");
      for (const said of form.items) assert.doesNotMatch(`${said.label} ${said.detail}`, /[{}[\]"]|null|undefined/, `${piece.id}: ${said.label}`);
      for (const [key, value] of Object.entries(d.fields.cycle)) if (value === null) assert.ok(!form.items.some((said) => said.label.includes(key)), `${piece.id}: ${key} is null and says nothing`);
      const parameters = entity.sections.find((section) => section.title === "Its general form: its parameters");
      const names = d.fields.cycle.parameters.map((parameter) => parameter.name);
      assert.deepEqual(parameters?.items.map((item) => item.label), names.length ? names : undefined, piece.id);
    }
  }
  const formOf = (id) => Object.fromEntries(lens.describe(`laws:${id}`).sections.find((section) => section.title === "Its general form").items.map((said) => [said.label, said.detail]));
  assert.equal(formOf("cells.cycle.na2_anion_symport_diagram@1")["Its diagram"], "8 states joined by 8 steps, with 1 Hill cycle");
  assert.equal(formOf("cells.cycle.na_anion_symport_factored@1")["Mode import"], "per forward cycle: Na at N +n_Na, Na at P −n_Na, B at N +1, B at P −1");
  assert.equal(formOf("cells.cycle.proton_atp_mass_action_positive@1")["Temperature domain"], "200 to 400 K");
  const parameters = new Map(lens.describe("laws:cells.cycle.na_anion_symport_factored@1").sections.find((section) => section.title === "Its general form: its parameters").items.map((said) => [said.label, said.detail]));
  assert.equal(parameters.get("n_Na"), "a whole number, from 1 to 4, above zero, no unit");
  assert.equal(parameters.get("K_Na_mM"), "above zero, in mM");
  for (const frame of library.frames) assert.equal(lens.describe(`laws:${frame.id}`).status, null, `${frame.id}: a model takes no status from its parts`);
});

test("it asks the stage for the page's look, and hands it back as it found it", () => {
  const { lens, dressed, stage } = lensFor();
  assert.deepEqual(dressed[0], LAWS_LOOK);
  for (const name of ["line", "ring", "lit"]) {
    assert.equal(lens.materials[name].toneMapped, false, `${name}: what is chosen stays out of filmic light`);
    assert.equal(lens.materials[name].userData.noContact, true, `${name}: and out of contact shade`);
  }
  lens.deactivate();
  assert.deepEqual(dressed.at(-1), { rich: false });
  assert.ok(!stage.scene.children.includes(lens.root));
});

test("only what is chosen glows: bloom is off at rest, and on only from the chosen, its slots and its routes", () => {
  const { lens, bloom, glows } = lensFor();
  assert.equal(bloom.at(-1), 0, "at rest nothing blooms");
  assert.deepEqual([...glows], [lens.shine], "the one thing marked to glow is the group of what is chosen");
  const shining = (() => {
    const out = [];
    lens.shine.traverse((object) => (object.isMesh || object.isLine) && out.push(object));
    return out;
  })();
  assert.equal(lens.litBars.mesh.count + lens.litSlots.mesh.count, 0, "and at rest it holds nothing to draw");
  const piece = byId.get("cells.cycle.nak_atp_mass_action_positive@1");
  lens.setSelection(`laws:${piece.id}`);
  assert.equal(bloom.at(-1), LAWS_BLOOM_LIGHT.strength, "in the light theme, the light theme's bloom");
  assert.equal(lens.litBars.mesh.count, 1, "the chosen bar's lit copy");
  assert.equal(lens.litSlots.mesh.count, expectedSlots(piece).size, "a lit copy of each slot that declares it");
  for (const object of [...shining, ...lens.lines.children]) assert.ok([lens.litBars.mesh, lens.litSlots.mesh, lens.ring].includes(object) || object.parent === lens.lines, "nothing else is in the group that glows");
  // A design piece keeps its glass outline when chosen: no solid lit copy is drawn over it.
  const design = raw.pieces.find((item) => item.where === "design");
  lens.setSelection(`laws:${design.id}`);
  assert.equal(lens.litBars.mesh.count, 0, `${design.id}: a design piece is not drawn solid when chosen`);
  lens.setSelection(null);
  assert.equal(bloom.at(-1), 0, "letting go turns the bloom off");
  assert.equal(lens.litBars.mesh.count + lens.litSlots.mesh.count + lens.routes.length, 0);
  lens.setSelection(`laws:${piece.id}`);
  lens.deactivate();
  assert.equal(bloom.at(-1), 0, "leaving the view turns it off");
  assert.equal(glows.size, 0, "and unmarks what it marked");
});

test("a chosen rack in the light theme shines at its edges and rails, its cards still cards; in the dark it shines whole", () => {
  const id = "cells.model.resolved_pump_composite@1";
  const at = (set, n) => {
    const matrix = new THREE.Matrix4(), position = new THREE.Vector3(), scale = new THREE.Vector3();
    set.mesh.getMatrixAt(n, matrix);
    matrix.decompose(position, new THREE.Quaternion(), scale);
    return { z: position.z, d: scale.z, w: scale.x, h: scale.y };
  };
  const colourOf = (set, n) => {
    const colour = new THREE.Color();
    set.mesh.getColorAt(n, colour);
    return colour.getHexString();
  };
  const light = lensFor({ moving: false }), dark = lensFor({ moving: false, dark: true });
  for (const { lens, bloom } of [light, dark]) {
    lens.setSelection(`laws:${id}`);
    lens.update(16);
    const theme = lens.palette.dark ? "dark" : "light";
    const cards = lens.cardList.map((card, index) => ({ card, index })).filter(({ card }) => card.frame === id);
    const rails = lens.rails.items.filter((rail) => rail.id === `laws:${id}`).length;
    assert.equal(lens.litSlots.mesh.count, cards.length + 1 + (theme === "light" ? rails : 0), `${theme}: a lit copy for each card and the block${theme === "light" ? ", and each rail" : ""}`);
    const accent = new THREE.Color(lens.palette.accent).getHexString();
    for (const { index } of cards) assert.equal(colourOf(lens.slots, index) === accent, theme === "dark", `${theme}: a lit card's face ${theme === "dark" ? "is" : "is not"} the accent itself`);
    // Where each lit copy's front stands against its card's front.
    cards.forEach(({ index }, n) => {
      const card = at(lens.slots, index), copy = at(lens.litSlots, n);
      const ahead = copy.z + copy.d / 2 > card.z + card.d / 2;
      assert.equal(ahead, theme === "dark", `${theme}: the shine ${theme === "dark" ? "covers the card" : "stands behind the card's face, round its edges"}`);
      if (theme === "light") assert.ok(copy.w > card.w && copy.h > card.h, "and it is wider and taller, so its edges show");
    });
    assert.equal(bloom.at(-1), (theme === "dark" ? LAWS_BLOOM : LAWS_BLOOM_LIGHT).strength);
  }
});

test("the legend says what each visual difference stands for, and nothing else differs", () => {
  const { lens } = lensFor();
  const { legend } = lens.chrome();
  const ids = new Set(legend.items.map((item) => item.id));
  for (const item of legend.items) assert.ok(MARKS.some((mark) => mark.id === item.id && mark.label === item.label), item.id);
  const entry = { solid: "laws-declared", design: "laws-design" };
  for (const form of new Set(lens.layout.bars.filter((bar) => bar.id).map((bar) => bar.form))) assert.ok(ids.has(entry[form]), `the ${form} form is in the legend`);
  for (const id of ["laws-height", "laws-chosen", "laws-rack", "laws-slot", "laws-case", "laws-none"]) assert.ok(ids.has(id), id);
  assert.equal(ids.has("laws-block"), lens.blocks.mesh.count > 0, "the inner model's block, where a rack holds it");
  assert.equal(ids.has("laws-next"), lens.nextCount > 0, "the next free code's empty socket, where a row has one");
  assert.match(legend.note.text, /stand for nothing/, "the room is said to stand for nothing");
  // The legend's counts are the manifest's.
  const count = new Map(legend.items.map((item) => [item.id, item.count]));
  assert.equal(count.get("laws-declared"), manifest.pieces.length);
  assert.equal(count.get("laws-rack"), manifest.models.filter((model) => model.rows.length).length);
  assert.equal(count.get("laws-case"), manifest.models.filter((model) => !model.rows.length).length);
  assert.equal(count.get("laws-none"), manifest.models.flatMap((model) => model.rows.filter((row) => row.piece === null)).length);
  assert.equal(count.get("laws-next"), manifest.models.filter((model) => model.next_code !== null).length);
  // What only a search, a filter or a test of size draws is named while it is drawn.
  assert.ok(!ids.has("laws-found") && !ids.has("laws-empty"));
  lens.setQuery("calcium");
  assert.ok(lens.chrome().legend.items.some((item) => item.id === "laws-found"), "a search's forward and faint are named");
  lens.setQuery("");
  lens.setSize(1000);
  assert.ok(lens.chrome().legend.items.some((item) => item.id === "laws-empty"), "the empty places of a test of size are named");
  lens.setSize(0);
  for (const item of lens.chrome().legend.items) assert.ok(typeof item.count === "number" && item.description, `${item.id}: a count and a description for the page's legend`);
  // The legend's own choice picks out the pieces of a mark, as a filter does; a mark of the room picks out nothing.
  lens.setIsolate("laws-design");
  const design = lens.wall.design;
  assert.ok(lens.layout.bars.filter((bar) => bar.id && bar.form === "solid").every((bar) => { const at = lens.barSlot.get(bar.id)[0]; return lens.wall[at.set].target[at.index] === 0; }), "the rest stays back");
  assert.ok(design.mesh.count > 0);
  lens.setIsolate("laws-declared");
  const declaredBar = lens.layout.bars.find((bar) => bar.id && bar.form === "solid"), at = lens.barSlot.get(declaredBar.id)[0];
  assert.ok(lens.wall[at.set].target[at.index] > 0, "a declared piece stands forward");
  assert.ok(lens.chrome().legend.items.some((item) => item.id === "laws-found"), "what the legend's choice fades is named while it is faded");
  lens.setIsolate("laws-rack");
  assert.equal(lens.isolate, null);
  // The next free code is no dashed outline (dashed is how a status looks on the page's other views): its number is written in an empty socket.
  assert.ok(!Object.values(lens.materials).some((material) => material.isLineDashedMaterial), "no dashed mark");
  for (const id of [...MARKS.map((mark) => mark.id), legend.note.swatch]) assert.ok(LAWS_CSS.includes(`.swatch-${id} `), `${id}: the page's legend has a swatch for it`);
  // The list and the panel use the same swatches as the legend, each as the wall draws the piece or the frame.
  // (the legacy model IDs the wall lists as not shown have no swatch: nothing is drawn for them)
  const used = new Set(lens.sections().flatMap((section) => section.entities.map((entity) => entity.swatch)).filter(Boolean));
  for (const piece of raw.pieces.slice(0, 40)) for (const section of lens.describe(`laws:${piece.id}`).sections || []) for (const item of section.items || []) if (item.swatch) used.add(item.swatch);
  // A claim of the Lean project is drawn in no room: its plain line is listed under the claims' own heading, and is no status's.
  for (const swatch of used) assert.ok(MARKS.some((mark) => mark.id === swatch) || swatch === CLAIM_SWATCH, `${swatch}: a swatch the legend does not explain`);
  assert.match(LAWS_CSS, new RegExp(`\\.swatch-${CLAIM_SWATCH} \\{[^}]*\\}`), "the claims' swatch has its rule");
  assert.ok(!/--st-/.test(LAWS_CSS.match(new RegExp(`\\.swatch-${CLAIM_SWATCH} \\{[^}]*\\}`))[0]), "and it is no status's colour");
  for (const piece of raw.pieces) {
    const entity = lens.sections().flatMap((section) => section.entities).find((item) => item.id === `laws:${piece.id}`);
    const bar = lens.layout.bars.find((item) => item.id === piece.id);
    assert.equal(entity.swatch, bar.form === "design" ? "laws-design" : "laws-declared", piece.id);
  }
  // No legend word and no name in the room is a level: the scene's level words are not written anywhere in the room.
  const scene = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
  const levels = new Set((scene.statuses || []).map((status) => status.label));
  const plaques = plaquesOf(lens.library, lens.layout);
  for (const text of [...legend.items.map((item) => item.label), ...plaques.map((plaque) => plaque.text)]) for (const level of levels) if (level) assert.ok(!new RegExp(`\\b${level}\\b`, "i").test(text), `"${text}" says a level: ${level}`);
  // At rest each form is one colour, one size and one depth: a bar differs from another only as the legend says.
  const colours = (set) => {
    const out = new Set(), colour = new THREE.Color();
    for (let index = 0; index < set.mesh.count; index++) out.add((set.mesh.getColorAt(index, colour), colour.getHexString()));
    return out;
  };
  for (const name of ["solid", "design"]) {
    if (!lens.wall[name].mesh.count) continue;
    assert.equal(colours(lens.wall[name]).size, 1, `${name}: one colour at rest`);
    assert.ok([...lens.wall[name].offset].every((value) => value === 0), `${name}: all flush at rest`);
  }
  const bars = lens.layout.bars.filter((bar) => bar.id);
  assert.equal(new Set(bars.map((bar) => `${bar.h}|${bar.d}`)).size, 1, "every bar is as tall and as deep as every other");
  assert.equal(new Set(bars.map((bar) => bar.w)).size, 1, "every bar is as wide as every other");
  // The room: one colour to each of its parts.
  for (const [name, set] of Object.entries({ planks: lens.planks, dividers: lens.dividers, rim: lens.rim, panels: lens.panels, rails: lens.rails, sockets: lens.sockets, blocks: lens.blocks })) assert.equal(colours(set).size, 1, `${name}: the room's ${name} are one colour`);
  // The cards in the racks are coloured by where their piece stands, as the bars are.
  const cardForms = new Map();
  lens.cardList.forEach((card, index) => {
    const colour = new THREE.Color();
    lens.slots.mesh.getColorAt(index, colour);
    cardForms.set(card.form, new Set([...(cardForms.get(card.form) || []), colour.getHexString()]));
  });
  for (const [form, seen] of cardForms) assert.equal(seen.size, 1, `the cards of the ${form} form are one colour`);
});

test("the room's names are written from the list: each family once, a shelf only where it holds several, and the revision read at", () => {
  for (const size of [{}, { width: 400, height: 860 }]) {
    const { lens } = lensFor(size);
    lens.update(16);
    const plaques = plaquesOf(lens.library, lens.layout);
    const families = plaques.filter((plaque) => plaque.kind === "family");
    for (const family of raw.families) assert.equal(families.filter((plaque) => plaque.family === family.id && plaque.text === family.short).length, 1, `${family.id} is named once`);
    const shelves = plaques.filter((plaque) => plaque.kind === "shelf");
    for (const shelf of raw.shelves) {
      const many = raw.families.filter((family) => family.shelf === shelf.id).length > 1;
      assert.equal(shelves.filter((plaque) => plaque.text === shelf.label).length, many ? 1 : 0, `${shelf.id}: named ${many ? "once" : "only by its family"}${lens.narrow ? " on a tall screen" : ""}`);
    }
    // On the wall no shelf's name is written twice; a family's short name may recur on another shelf (Channel, under laws and under design notes), never on one.
    for (const text of new Set(shelves.map((plaque) => plaque.text))) assert.equal(shelves.filter((plaque) => plaque.text === text).length, 1, `"${text}" is written twice on the wall`);
    for (const shelf of raw.shelves) {
      const names = families.filter((plaque) => library.familyById.get(plaque.family).shelf === shelf.id).map((plaque) => plaque.text);
      assert.equal(new Set(names).size, names.length, `${shelf.id}: a name written twice on one shelf`);
    }
    // The revision the manifest was written at, and no date: the manifest states none.
    const revision = plaques.find((plaque) => plaque.kind === "revision");
    assert.ok(revision.text.startsWith(`Read from the engine's declarations at main ${manifest.revision.slice(0, 8)}`), revision.text);
    assert.ok(!/committed|20[0-9]{2}/.test(revision.text), revision.text);
    assert.match(longDate("2026-11-16"), /^16 November 2026$/);
    // Each slot's code, key or position, where its model has slots; the row with no piece by its ID.
    const tags = plaques.filter((plaque) => plaque.kind === "tag").map((plaque) => plaque.text);
    for (const row of manifest.models.flatMap((model) => model.rows)) if (row.slot) assert.ok(tags.includes(String(Object.values(row.slot)[0])), `${row.id}: ${JSON.stringify(row.slot)}`);
    assert.ok(plaques.some((plaque) => plaque.kind === "none" && plaque.text === "cells.fuel_kind.maintained_chemical_reservoirs@1: no piece"));
    // Names of one band never run into each other: each is narrower than the step between columns (letters at most 0.62 of an em wide).
    const heads = lens.layout.heads;
    const step = Math.min(...heads.flatMap((head, n) => (n && heads[n - 1].band === head.band ? [head.x - heads[n - 1].x] : [])));
    for (const plaque of families) assert.ok(plaque.text.length * plaque.h * 1.05 * 0.62 < step, `${plaque.text}: fits its column`);
  }
});

test("the library opens on all of itself, nothing cut and the frame filled; choosing moves the camera toward it", () => {
  const { lens, camera, place, flights, stage } = lensFor();
  place(lens.homeView());
  camera.updateProjectionMatrix();
  const { bounds, wall } = lens.layout;
  const points = [];
  for (const x of [bounds.minX, bounds.maxX]) for (const y of [-0.3, wall.y + wall.h]) for (const z of [bounds.minZ, bounds.maxZ]) points.push(new THREE.Vector3(x, y, z).project(camera));
  for (const point of points) assert.ok(Math.abs(point.x) <= 1 && Math.abs(point.y) <= 1, `a corner of the library is cut: ${point.x.toFixed(2)}, ${point.y.toFixed(2)}`);
  const ys = points.map((point) => point.y), xs = points.map((point) => point.x);
  assert.ok(Math.max(...ys) > 0.85 || (Math.max(...xs) > 0.85 && Math.min(...xs) < -0.85), "the library fills the frame: no band of it left empty");
  assert.ok(Math.max(...ys) + Math.min(...ys) < 0.12 && Math.max(...ys) + Math.min(...ys) > -0.12, "and it is centred, with as much room above as below");
  const home = lens.homeView();
  lens.focus("laws:cells.channel.kir2p1_mh2@1");
  const toPiece = flights.at(-1);
  assert.ok(toPiece.distance < home.distance, "a piece: the camera comes closer");
  lens.focus("laws:cells.model.resolved_pump_tissue@3");
  assert.ok(flights.at(-1).distance <= home.distance && flights.at(-1).target.distanceTo(home.target) > 0.5, "a frame: the camera moves toward it");
  // The viewer sets the panel's room after it asks for the move: within the flight the move is fitted again beside the panel.
  lens.focus("laws:cells.channel.kir2p1_mh2@1");
  const asked = flights.length;
  stage.insets = { right: 420 };
  lens.update(16);
  assert.equal(flights.length, asked + 1, "fitted again when the panel opens");
  lens.update(16);
  assert.equal(flights.length, asked + 1, "and only once");
  stage.insets = {};
  // Letting go ends the move: a change of the panel's room afterwards fits nothing again.
  lens.setSelection("laws:cells.channel.kir2p1_mh2@1");
  lens.focus("laws:cells.channel.kir2p1_mh2@1");
  lens.setSelection(null);
  const after = flights.length;
  stage.insets = { right: 420 };
  lens.update(16);
  assert.equal(flights.length, after, "no move for a choice let go");
  // With the panel open beside it: a rack is come up to, and every lit slot of a piece is whole beside the panel.
  const right = 416, width = stage.width, height = stage.height;
  stage.insets = { right };
  lens.setSelection("laws:cells.model.resolved_pump_composite@1");
  lens.focus("laws:cells.model.resolved_pump_composite@1");
  const rack = lens.layout.frames.find((frame) => frame.id === "cells.model.resolved_pump_composite@1");
  assert.ok(flights.at(-1).distance < home.distance * 0.85 && Math.abs(flights.at(-1).target.x - rack.x) < rack.w / 2, "the camera comes up to the rack");
  const seen = (view, items) => {
    place(view);
    camera.setViewOffset(width, height, right / 2, 0, width, height);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    for (const item of items) for (const dx of [-1, 1]) for (const dy of [-1, 1]) {
      const point = new THREE.Vector3(item.x + (dx * item.w) / 2, item.y + (dy * item.h) / 2, item.z).project(camera);
      const x = ((point.x + 1) / 2) * width, y = ((1 - point.y) / 2) * height;
      assert.ok(x >= 0 && x <= width - right && y >= 0 && y <= height, `a lit slot of ${lens.selected} is cut or under the panel: ${x.toFixed(0)}, ${y.toFixed(0)}`);
    }
    camera.clearViewOffset();
    camera.updateProjectionMatrix();
  };
  for (const id of ["cells.cycle.nak_atp_mass_action_positive@1", "cells.channel.kir2p1_mh2@1"]) {
    lens.setSelection(`laws:${id}`);
    lens.focus(`laws:${id}`);
    const items = lens.library.slotsOf(id).map((slot) => lens.slotItem(slot.block ? `${slot.frame}|${slot.block}` : `${slot.frame}|${slot.row}|${slot.index}`));
    seen(flights.at(-1), items);
  }
  stage.insets = {};
  lens.setSelection(null);
  // A family chosen on the card: toward its column; let go, back to the whole library.
  const channel = lens.layout.heads.find((head) => head.family.id === "channel");
  lens.setMark("channel");
  assert.ok(Math.abs(flights.at(-1).target.x - channel.x) < 2.5 && flights.at(-1).distance < home.distance, "toward the family's column");
  lens.setMark("all");
  assert.ok(Math.abs(flights.at(-1).distance - home.distance) < 1e-6, "and home again");
  // An address naming what the map does not show (a legacy model ID): accepted, nothing lit, no move, no bloom.
  const gone = [...library.legacy.values()][0];
  const moves = flights.length;
  lens.setSelection(`laws:${gone.id}`);
  lens.focus(`laws:${gone.id}`);
  assert.equal(flights.length, moves, "the camera stays where it was");
  assert.equal(lens.litSlots.mesh.count + lens.litBars.mesh.count + lens.routes.length, 0, "nothing is lit");
  // On a tall screen the library opens on its whole wall, where its size shows and its names can be read.
  const tall = lensFor({ width: 400, height: 860 });
  tall.lens.update(16);
  tall.place(tall.lens.homeView());
  tall.camera.updateProjectionMatrix();
  const w = tall.lens.layout.wall;
  for (const x of [w.x - w.w / 2, w.x + w.w / 2]) for (const y of [w.y, w.y + w.h]) {
    const point = new THREE.Vector3(x, y, w.z).project(tall.camera);
    assert.ok(Math.abs(point.x) <= 1 && Math.abs(point.y) <= 1, "the tall screen's wall is in frame");
  }
});

test("with less motion asked for nothing eases and no light runs: the routes stand at once", () => {
  const still = lensFor({ moving: false }).lens;
  still.setSelection("laws:cells.channel.kv1p5_mh@1");
  assert.equal(still.growth, 1);
  assert.equal(still.running, 0, "no light runs along the routes");
  assert.equal(still.materials.line.uniforms.pulse.value, 0);
  assert.equal(still.update(16), false, "nothing is left to move");
  const moving = lensFor({ moving: true }).lens;
  moving.setSelection("laws:cells.channel.kv1p5_mh@1");
  assert.equal(moving.growth, 0);
  assert.equal(moving.update(16), true, "the route grows toward its slot");
  for (let n = 0; n < 600 && moving.update(16); n++);
  assert.equal(moving.update(16), false, "and the light runs a few times, then holds steady: motion only where it tells something");
  assert.equal(moving.materials.line.uniforms.pulse.value, 0);
});

test("what it costs to draw, at the real size and at a thousand pieces", () => {
  const { lens } = lensFor();
  lens.setSelection("laws:cells.model.resolved_pump_composite@1"); // the most lines at once
  const today = lens.cost();
  assert.ok(today.draws <= 40 && today.triangles <= 40000, `today: ${JSON.stringify(today)}`);
  lens.setSize(1000);
  assert.equal(lens.layout.bars.length, 1000, "the test of size fills the wall to a thousand places");
  assert.equal(lens.layout.bars.filter((bar) => bar.id).length, raw.pieces.length, "and adds no piece");
  lens.setSelection("laws:cells.model.resolved_pump_composite@1");
  const thousand = lens.cost();
  assert.ok(thousand.draws <= 40 && thousand.triangles <= 60000, `at a thousand: ${JSON.stringify(thousand)}`);
  assert.ok(thousand.draws <= today.draws + 1, "a thousand bars cost no more draws than the real list, but the empty slots' own set");
});

test("a tall screen stacks the wall in bands that break at shelves, and the frames one above another", () => {
  const { lens } = lensFor({ width: 400, height: 860 });
  lens.update(16);
  assert.equal(lens.narrow, true);
  const bands = new Map();
  for (const head of lens.layout.heads) bands.set(head.band, [...(bands.get(head.band) || []), head]);
  for (const heads of bands.values()) assert.ok(heads.length <= PER_BAND, `at most ${PER_BAND} families to a band`);
  for (const shelf of raw.shelves) assert.equal(new Set(lens.layout.heads.filter((head) => head.shelf === shelf.id).map((head) => head.band)).size, 1, `${shelf.id} is never split across bands`);
  const [inner, composite] = lens.layout.frames;
  assert.ok(inner.y > composite.y, "the inner model stands above the composite");
  assert.ok(lens.layout.bounds.maxX - lens.layout.bounds.minX < 13, "and the picture is narrow");
});

test("a rack's rows stand inside its frame at any length: a row too long for a line goes on under it, and the racks stay apart", () => {
  // The real list, and the same with thirty channel laws on the inner model (more are scheduled): wide and on a tall screen.
  const inner = library.racks.find((frame) => frame.kind === "inner model");
  const grownRacks = library.racks.map((frame) => (frame !== inner ? frame : { ...frame, rows: frame.rows.map((row) => (row.role !== "channel law" ? row : { ...row, pieces: Array.from({ length: 30 }, (_, n) => `cells.made_up_${n}@1`), tags: Array.from({ length: 30 }, (_, n) => n), next_code: 30 })) }));
  const grown = Object.create(library, { racks: { value: grownRacks } });
  // And the composite with forty operators (twenty at main 1ca5eada, twenty-two at 93fc8c2c).
  const many = Object.create(library, { racks: { value: library.racks.map((frame) => (frame.kind !== "composite" ? frame : { ...frame, rows: frame.rows.map((row) => ({ ...row, pieces: Array.from({ length: 40 }, (_, n) => `cells.made_up_operator_${n}@1`), tags: [] })) })) } });
  for (const [name, list] of [["the list", library], ["thirty channel laws", grown], ["forty operators", many]]) {
    for (const narrow of [false, true]) {
      const at = `${name}, ${narrow ? "a tall screen" : "wide"}`;
      const frames = layoutOf(list, { narrow }).frames;
      for (const frame of frames) {
        const left = frame.x - frame.w / 2, right = frame.x + frame.w / 2, top = frame.y + frame.h;
        const boxes = frame.rows.flatMap((row) => [...row.slots, ...(row.next ? [row.next] : []), ...row.none]);
        // Clear of the uprights (0.08 to either side of the frame's edge) and of the rails at its top and foot.
        for (const box of boxes) {
          assert.ok(box.x - box.w / 2 >= left + 0.2 && box.x + box.w / 2 <= right - 0.2, `${at}: a slot of ${frame.id} stands between its uprights (${(box.x + box.w / 2 - right).toFixed(2)} from the right one)`);
          assert.ok(box.y - box.h / 2 > frame.y + 0.1 && box.y + box.h / 2 < top - 0.1, `${at}: a slot of ${frame.id} stands between its top and its foot`);
        }
        // No two of a rack's slots lie over one another, and what is written under a slot ends above the slot below it.
        for (const [n, a] of boxes.entries()) {
          for (const b of boxes.slice(n + 1)) assert.ok(Math.abs(a.x - b.x) >= (a.w + b.w) / 2 || Math.abs(a.y - b.y) >= (a.h + b.h) / 2, `${at}: two slots of ${frame.id} lie over one another`);
        }
        if (frame.kind === "inner model") {
          const tags = plaquesOf(list, layoutOf(list, { narrow })).filter((plaque) => plaque.kind === "tag" && boxes.some((box) => box.x === plaque.x && Math.abs(box.y - plaque.y) < box.h));
          assert.ok(tags.length >= frame.rows.reduce((sum, row) => sum + row.slots.filter((slot) => slot.tag !== null).length, 0), `${at}: every code is written`);
          for (const tag of tags) for (const box of boxes) if (Math.abs(box.x - tag.x) < box.w / 2 && box.y < tag.y) assert.ok(tag.y - tag.h / 2 >= box.y + box.h / 2, `${at}: a code ends above the slot under it`);
          // Each row starts on a line of its own, under the row before it, and its name stands beside its first line.
          const tops = frame.rows.map((row) => row.y);
          assert.deepEqual([...tops].sort((a, b) => b - a), tops, `${at}: the rows stand in order`);
          for (const row of frame.rows) for (const box of [...row.slots, ...(row.next ? [row.next] : [])]) assert.ok(box.y <= row.y, `${at}: no slot of a row stands above its name`);
          frame.rows.slice(1).forEach((row, n) => assert.ok(Math.min(...[...frame.rows[n].slots, ...(frame.rows[n].next ? [frame.rows[n].next] : []), ...frame.rows[n].none].map((box) => box.y)) > row.y, `${at}: a row starts under the last line of the row before`));
        }
      }
      // No rack stands in another's place.
      for (const [n, a] of frames.entries()) for (const b of frames.slice(n + 1)) assert.ok(Math.abs(a.x - b.x) >= (a.w + b.w) / 2 || Math.abs(a.y + a.h / 2 - b.y - b.h / 2) >= (a.h + b.h) / 2, `${at}: ${a.id} and ${b.id} do not overlap`);
    }
  }
  // Today's eleven channel laws and the free socket are two lines of six: the row is not squeezed onto one.
  const channels = layoutOf(library).frames.find((frame) => frame.kind === "inner model").rows[0];
  const lines = new Set([...channels.slots, channels.next].map((box) => box.y));
  assert.equal(lines.size, Math.ceil((channels.slots.length + 1) / 6), "six slots to a line");
});

test("the Library refuses a list that breaks its contract", () => {
  const broken = JSON.parse(JSON.stringify(raw));
  broken.pieces.push({ ...broken.pieces[0] });
  broken.pieces[1].family = "no_such_family";
  broken.pieces[2].status = { level: "qualified" };
  broken.pieces[3].declared = { ...broken.pieces[3].declared, declared_id: "someone_else@1" };
  const problems = problemsOf(broken);
  assert.ok(problems.some((line) => /listed twice/.test(line)));
  assert.ok(problems.some((line) => /no_such_family/.test(line)));
  assert.ok(problems.some((line) => /a level that is not the manifest's/.test(line)));
  assert.ok(problems.some((line) => /its declaration does not match/.test(line)));
  assert.throws(() => new Library(broken), /not valid/);
});

// ------------------------------------------------------------ on the map's page

test("on the map's page: the doors into the library open a declared piece, or say plainly that the engine's declarations do not list it", async () => {
  const { doorsFor, describe, drawnIn, unitLaws } = await import("../src/lenses/laws_card.js");
  const scene = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
  const withLaws = { ...scene, laws: raw, law_port: port };
  // An Engine view box that holds the files of declared pieces opens the library on them.
  const inBox = (id) => library.pieces.filter((piece) => piece.box?.id === id);
  for (const id of new Set(library.pieces.map((piece) => piece.box?.id).filter(Boolean))) {
    const [door] = doorsFor({ id }, withLaws);
    assert.deepEqual([door.lens, door.value], ["laws", id], id);
    assert.match(door.label, new RegExp(`^Show its ${inBox(id).length} declared pieces? in the Laws library$`), id);
  }
  assert.deepEqual(doorsFor({ id: "laws.nothing" }, withLaws), [], "a box that holds no declared piece has no door");
  assert.deepEqual(doorsFor({ id: "laws.channels" }, {}), [], "nor any part where the page carries no list");
  // An Engine view operator the manifest declares opens that operator.
  for (const piece of library.pieces.filter((item) => item.declared?.piece === "operator")) {
    const doors = doorsFor({ id: `op.${piece.id}` }, withLaws);
    assert.deepEqual(doors, [{ label: `Explore ${piece.id} in the Laws atlas`, lens: "laws", value: `laws:${piece.id}` }], piece.id);
  }
  // A unit of the Protein atlas: a door onto each of its laws that is declared; words, and no door, for each that is not:
  // a line for each mark the law-port inventory gives them, the laws of one mark gathered, and one line for the laws it has
  // no row for, in the words the panel gave them before. The rows are found here by their own rule, apart from the source's:
  // a law ID as written, on a unit the row names; the row with no ID, on a unit it names, for that unit's one law with no ID.
  const units = scene.entities.filter((entity) => entity.kind === "unit");
  assert.equal(units.length, 48);
  const declaredIds = new Set(manifest.pieces.flatMap((piece) => [piece.id, piece.declared_id, namespaced(piece.declared_id)]));
  const isId = (law) => /^[A-Za-z_][A-Za-z0-9_.]*@[0-9]+$/.test(law);
  const opening = [], saying = new Set(), said = [], uncovered = [];
  for (const unit of units) {
    const code = unit.id.replace(/^unit\./, "");
    const laws = unitLaws(unit);
    const doors = doorsFor(unit, withLaws);
    const declared = laws.filter((law) => library.piece(law)?.where === "declared"), undeclared = laws.filter((law) => !declared.includes(law));
    assert.deepEqual(doors.filter((door) => door.lens).map((door) => door.value), declared.map((law) => `laws:${library.piece(law).id}`), unit.id);
    const words = doors.filter((door) => !door.lens);
    assert.ok(words.every((door) => door.says === true), `${unit.id}: words in a door's place say so, so that the panel never takes another view's own door for words`);
    const rowOf = (law) => port.rows.find((row) => row.units.includes(code) && (row.has_id ? row.law === law : !isId(law) && laws.filter((item) => !isId(item)).length === 1));
    const marks = Object.keys(PORT_PHRASES);
    const groups = [];
    for (const law of undeclared) {
      const row = rowOf(law);
      if (!row) continue;
      const phrase = phraseOf(row);
      assert.ok(phrase, `${unit.id}: ${row.law} has words for its mark`);
      const group = groups.find((item) => item.phrase === phrase) || groups[groups.push({ mark: row.mark, phrase, laws: [] }) - 1];
      group.laws.push(law);
      said.push([code, row.law]);
    }
    groups.sort((a, b) => marks.indexOf(a.mark) - marks.indexOf(b.mark));
    const none = undeclared.filter((law) => !rowOf(law));
    const expected = groups.map((group) => `${group.laws.join(", ")}: ${group.phrase}`);
    if (none.length === 1) expected.push(`No active model declares this unit's law ${none[0]}. The engine's declarations do not list it, and the Laws library does not show it.`);
    if (none.length > 1) expected.push(`No active model declares these laws of this unit: ${none.join(", ")}. The engine's declarations do not list them, and the Laws library does not show them.`);
    assert.deepEqual(words.map((door) => door.label), expected, unit.id);
    // No law no active model declares is said to be declared: the lines name only such laws (above), none opens a door, and
    // each says "declared" only to deny it.
    for (const law of undeclared) assert.ok(!declaredIds.has(library.resolve(law)), `${unit.id}: ${law}`);
    for (const door of words) assert.ok(!/declar/i.test(door.label.replace(/not yet declared by an active model|No active model declares|The engine's declarations do not list/g, "")), `${unit.id}: ${door.label}`);
    if (groups.length) saying.add(code);
    uncovered.push(...none.map((law) => [code, law]));
    if (doors.some((door) => door.lens)) opening.push(unit.label);
  }
  // As many units open a piece as name a law the manifest declares (10 of the 48 at 79d23cd5): counted from the manifest, not fixed here.
  assert.equal(opening.length, units.filter((unit) => unitLaws(unit).some((law) => declaredIds.has(library.resolve(law)))).length, opening.join("; "));
  // Every row of the table whose law is still undeclared is said on each unit it names, and the units that say a mark's
  // words are those rows' units. A row whose law the manifest declares since the inventory was made is said on none:
  // each of its units opens that law through a door, and no line of words names it.
  const standing = port.rows.filter((row) => !declaredIds.has(library.resolve(row.law))), overtaken = port.rows.filter((row) => declaredIds.has(library.resolve(row.law)));
  assert.deepEqual(said.map(([code, law]) => `${code} ${law}`).sort(), standing.flatMap((row) => row.units.map((code) => `${code} ${row.law}`)).sort());
  assert.deepEqual([...saying].sort(), [...new Set(standing.flatMap((row) => row.units))].sort());
  for (const row of overtaken) {
    for (const code of row.units) {
      const doors = doorsFor(units.find((unit) => unit.id === `unit.${code}`), withLaws);
      assert.ok(doors.some((door) => door.lens === "laws" && door.value === `laws:${library.piece(row.law).id}`), `${code}: ${row.law} is declared, and the unit opens it`);
      assert.ok(!doors.some((door) => !door.lens && door.label.includes(row.law)), `${code}: no words in a door's place name ${row.law}, which is declared`);
    }
  }
  // The table's units, each either saying a mark's words or opening a law its row marked before it was declared.
  assert.equal(new Set([...saying, ...overtaken.flatMap((row) => row.units)]).size, port.counts.units);
  // The laws with no row keep the earlier words. The inventory took every law of the units that open no declared piece, so
  // each law it has no row for is on a unit that opens one.
  for (const [code, law] of uncovered) assert.ok(opening.includes(units.find((unit) => unit.id === `unit.${code}`).label), `${code}: ${law}`);
  // Each declared piece links back to its box where the page draws it, and an operator to its own part.
  const drawn = drawnIn(scene);
  for (const piece of library.pieces.filter((item) => item.where === "declared")) {
    const ids = describe(library, `laws:${piece.id}`, { drawn }).related[0]?.ids || [];
    for (const id of ids) assert.ok(drawn(id), `${piece.id}: links ${id}, which the page draws`);
    if (piece.box && drawn(piece.box.id)) assert.ok(ids.includes(piece.box.id), piece.id);
    if (piece.declared.piece === "operator" && drawn(`op.${piece.id}`)) assert.ok(ids.includes(`op.${piece.id}`), piece.id);
  }
  // Standing alone, with no Engine view, nothing is linked.
  assert.ok(library.pieces.every((piece) => !describe(library, `laws:${piece.id}`).related?.length));
  // The door's value picks out the box's pieces; the card says so and offers the way back.
  const { lens } = lensFor();
  const box = library.pieces.find((piece) => piece.box)?.box;
  lens.setFinding(box.id);
  assert.deepEqual(lens.order(), raw.families.flatMap((family) => inBox(box.id).filter((piece) => piece.family === family.id)).map((piece) => `laws:${piece.id}`));
  assert.equal(lens.chrome().card.open.label, `The pieces of the Engine view's ${box.label}`);
  assert.equal(lens.chrome().card.open.count, inBox(box.id).length);
  assert.equal(lens.back(), true);
  assert.equal(lens.back(), false, "nothing left to go back from");
  // A door onto one piece chooses it, as a press would: the page hears the choice.
  const heard = [];
  lens.stage.canvas = { dispatchEvent: (event) => heard.push(event.detail) };
  lens.setFinding("laws:cells.channel.kv1p5_mh@1");
  assert.deepEqual(heard, [{ id: "laws:cells.channel.kv1p5_mh@1", fly: true }]);
  assert.equal(lens.chrome().card.find.label, "Find a piece", "the card offers a search field");
});

test("the page carries the list in its scene, and the viewer offers the view with its swatches, its ids and its doors", async () => {
  const { buildPage, bundle } = await import("../tools/lib/build_page.mjs");
  assert.equal(typeof bundle, "function", "one bundling for the map's page and a view standing alone");
  const page = await buildPage();
  const scene = JSON.parse(/<script type="application\/json">(.*?)<\/script>/s.exec(page)[1]);
  assert.deepEqual(scene.laws, raw, "the list, whole");
  assert.deepEqual(scene.law_port, port, "the law-port inventory's table, whole");
  const viewer = readFileSync(path.join(ROOT, "src", "ui", "viewer.js"), "utf8");
  const entry = viewer.split("\n").find((line) => line.includes('id: "laws"'));
  // Its tab's titles are stated in that line and nowhere else: this test holds none of its own.
  assert.match(entry || "", /\blabel: "[^"]+", short: "[^"]+"/, "the entry states its tab's title, wide and on a phone");
  for (const word of ["needs: (scene) => scene.laws?.pieces?.length", 'owns: (id) => id.startsWith("laws:")', "doorsFor: lawsDoors", "styles: LAWS_CSS"]) assert.ok(entry?.includes(word), word);
});

test("where no 3D can be drawn, the list and the panel come from the scene's list", async () => {
  const { textSections, textDescribe, sections, describe } = await import("../src/lenses/laws_card.js");
  const scene = { laws: raw };
  const library = new Library(raw);
  // The list asks nothing of the Lean claims' file; a card reads it (here handed in, as a page reads it beside itself).
  assert.deepEqual(textSections(scene), sections(library, claimsSeen(scene)));
  const state = claimsState(scene, { load: async () => claimsRaw });
  await state.ready;
  assert.deepEqual(textDescribe(scene, "laws:cells.channel.kir2p1_mh2@1"), describe(library, "laws:cells.channel.kir2p1_mh2@1", { claims: state }));
  assert.ok(textSections(scene).at(-1).entities.some((entity) => entity.id === claimPageId(claimsRaw.claims[0].id)), "each claim is listed once they are read");
  assert.deepEqual(textSections({}), [], "a page that carries no list lists nothing");
  assert.equal(textDescribe({}, "laws:cells.channel.kir2p1_mh2@1"), null);
});

// ------------------------------------------------------------ what the wall does not show, and its links

test("an address naming what the wall does not show is answered: a legacy model ID in the manifest's words, a row with no piece, and any other ID as not declared", async () => {
  const { describe } = await import("../src/lenses/laws_card.js");
  // A legacy model ID: the manifest's own words for what it is; nothing of what it was.
  for (const item of library.legacy.values()) {
    const said = describe(library, `laws:${item.id}`);
    assert.equal(said.plain, `${item.id} was listed as a legacy model in the v58 catalogue at ${item.revision.slice(0,8)}. The current registry has no active entry for this bookmark.`);
    assert.deepEqual([said.status, said.facts, said.sources], [null, [], []], item.id);
  }
  // The wall lists them where it lists what it does not show, by ID as the manifest gives them.
  const notShown = listSections(library).find((section) => section.label.startsWith("Historical model bookmarks"));
  assert.deepEqual(notShown.entities.map((entity) => entity.label), [...library.legacy.values()].map((item) => item.id));
  // A row with no piece of its own: the fuel kind, and the cycle laws that run on it.
  const fuel = describe(library, "laws:cells.fuel_kind.maintained_chemical_reservoirs@1");
  assert.equal(fuel.eyebrow, "A row of cells.model.resolved_pump_tissue@3 · fuel kind");
  assert.match(fuel.plain, /a row with no entry of its own in the engine's declarations/);
  assert.deepEqual(fuel.opens[0].items.map((item) => item.label).sort(), manifest.pieces.filter((piece) => (piece.fields?.fuel_kinds || []).includes("cells.fuel_kind.maintained_chemical_reservoirs@1")).map((piece) => piece.declared_id).sort());
  // Any other ID, an old piece of the wall included: not listed, so not shown; never called legacy unless the manifest says so.
  for (const id of ["unknown_law@91", "rk4", "cells.model.capsid_graph@1", "source_decay@1", "neutral_mobile_leak@1"]) {
    const said = describe(library, `laws:${id}`);
    if (!said) continue; // not an ID at all (rk4 has no version): the view does not answer it
    assert.equal(said.plain, `The engine's declarations do not list ${id}: no active registry declares it, so the map does not show it.`, id);
    assert.ok(!/legacy|older/.test(said.plain), id);
  }
  // A piece still declared keeps the address the wall gave it before, whichever spelling that was (the wall read at fa19d80c).
  for (const id of ["cells.cycle.atp_driven_transporter_mass_action_positive@1", "cells.cycle.proton_atp_mass_action_positive@1", "cells.kind.rapid_proton_buffer@1", "cells.kind.passive_routes@1", "cells.channel.kv1p5_mh@1", "cells.operator.site_occupancy@1"]) assert.ok(library.piece(id), `${id} still opens its piece`);
});

test("the library's own sources link at the manifest's revision, said beside the link where the map's differs, and every linked file is there", async (t) => {
  const { describe } = await import("../src/lenses/laws_card.js");
  const { SceneModel } = await import("../src/scene/model.js");
  const scene = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
  const model = new SceneModel(scene);
  const at = /\/blob\/[^/]+\/$/;
  const linked = new Set();
  const differs = !scene.meta.source_base_url.includes(`/blob/${manifest.revision}/`);
  for (const id of [...library.pieces.map((piece) => piece.id), ...library.frames.map((frame) => frame.id)]) {
    const said = describe(library, `laws:${id}`, { map: scene.meta });
    for (const source of said.sources) {
      assert.equal(source.revision, manifest.revision, `${id}: ${source.path}`);
      assert.equal(model.sourceUrl(source), scene.meta.source_base_url.replace(at, `/blob/${manifest.revision}/`) + source.path + (source.line ? `#L${source.line}` : ""), id);
      if (differs) assert.ok(source.where.endsWith(`, as declared at main ${manifest.revision.slice(0, 8)}`), `${id}: ${source.where}`);
      linked.add(source.path);
    }
  }
  // On a map at the manifest's revision, the links need no words.
  const same = { ...scene.meta, revision: manifest.revision.slice(0, 8), source_base_url: scene.meta.source_base_url.replace(at, `/blob/${manifest.revision}/`) };
  assert.equal(describe(library, "laws:cells.channel.kv1p5_mh@1", { map: same }).sources[0].where, `line ${manifest.pieces.find((piece) => piece.declared_id === "cells.channel.kv1p5_mh@1").line}`);
  // Where the main checkout is here to ask, every file linked is there at that revision.
  const common = spawnSync("git", ["-C", ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"], { encoding: "utf8" }).stdout.trim();
  const repo = common ? path.dirname(common) : null;
  if (!repo || spawnSync("git", ["-C", repo, "cat-file", "-e", `${manifest.revision}^{commit}`]).status !== 0) return t.skip("the main checkout, or the manifest's revision, is not here to ask");
  for (const file of linked) assert.equal(spawnSync("git", ["-C", repo, "cat-file", "-e", `${manifest.revision}:${file}`]).status, 0, `${file} is not at ${manifest.revision}`);
  // Each record a standing links, its path split from its anchor: the path is there at the revision it is linked at, and the
  // anchor is in the link's address only, never in its words: no "#" in them, and no anchor as the address writes it. A
  // heading of one word is its own anchor and its own words (the progress archive's "Runs", since D528, is "runs" in both).
  const { sourceLink } = await import("../src/lenses/laws_standing.js");
  const addressInWords = ({ path: file, anchor, short }) => file.includes("#") || short.includes("#") || Boolean(anchor && anchor !== anchor.split("-").filter(Boolean).join(" ") && short.includes(anchor));
  // Planted: an anchor of several words as the address writes it, and a one-word anchor with its "#", each in a link's words.
  assert.ok(addressInWords({ path: "docs/CORE_LAWS_ROADMAP.md", anchor: "22-the-prerequisites-and-their-state-on-main", short: "CORE_LAWS_ROADMAP.md, 22-the-prerequisites-and-their-state-on-main" }));
  assert.ok(addressInWords({ path: "docs/history/PROGRESS_2026-11-08_TO_2026-11-25.md", anchor: "runs", short: "PROGRESS_2026-11-08_TO_2026-11-25.md, #runs" }));
  for (const id of [...library.pieces.filter((piece) => piece.declared).map((piece) => piece.declared.id), ...library.frames.map((frame) => frame.id)]) {
    const standing = standingOf(id, library);
    if (!standing?.stated) continue;
    const revision = standing.summary.fromFile ? standing.file.revision : manifest.revision;
    for (const record of [standing.summary, ...standing.records].filter((one) => one.source)) {
      assert.ok(!addressInWords(record.source), `${id}: ${record.source.source}`);
      assert.equal(sourceLink(scene.meta, record.source.source, revision), scene.meta.source_base_url.replace(at, `/blob/${revision}/`) + record.source.source, id);
      if (spawnSync("git", ["-C", repo, "cat-file", "-e", `${revision}^{commit}`]).status === 0) assert.equal(spawnSync("git", ["-C", repo, "cat-file", "-e", `${revision}:${record.source.path}`]).status, 0, `${record.source.path} is not at ${revision}`);
    }
  }
});

test("a box the page does not draw is never linked, and no level of a box is said", async () => {
  const { describe, drawnIn } = await import("../src/lenses/laws_card.js");
  const scene = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
  const boxed = library.pieces.find((piece) => piece.box);
  const without = { ...scene, entities: scene.entities.filter((entity) => entity.id !== boxed.box.id) };
  const said = describe(library, `laws:${boxed.id}`, { drawn: drawnIn(without) });
  assert.ok(!(said.related[0]?.ids || []).includes(boxed.box.id), "no link to a box that is not drawn");
  for (const piece of library.pieces) {
    const text = JSON.stringify(describe(library, `laws:${piece.id}`, { drawn: drawnIn(scene) }));
    for (const status of scene.statuses || []) assert.ok(!text.includes(`is ${status.label.toLowerCase()}`), `${piece.id} says a box's level`);
  }
});

// ------------------------------------------------------------ the Lean project's claims, piece by piece

/** A card's part on the Lean project's proofs, and the claim each of its lines opens. */
const proofsOf = (entity) => entity.sections?.find((section) => section.title === PROOFS_TITLE) || null;
const ready = () => ({ status: "ready", claims: new Claims(claimsRaw) });

/**
 * What a declared piece's proofs part must say, as a list of problems: each claim that names the piece in formal.about once,
 * each with its own three answers in the index's words (a failed check said failed, never checked), the opening line's
 * counts of those same claims with a count of none never said, and, on a piece no claim names, the library's words
 * and never "open".
 */
function proofProblems(entity, piece, index) {
  const problems = [];
  const part = proofsOf(entity);
  if (!part) return ["no proofs part"];
  const own = index.claims.filter((claim) => (claim.about || []).includes(piece.declared.id));
  const lines = part.items.filter((item) => item.claim);
  if (JSON.stringify(lines.map((item) => item.claim)) !== JSON.stringify(own.map((claim) => claim.id))) problems.push("its lines are not the claims that name it, each once");
  for (const item of lines) {
    const claim = index.claims.find((one) => one.id === item.claim);
    const said = /Numerical check: ([a-z ]+?)(?: ·|$)/.exec(item.lines?.[0] || "")?.[1];
    if (said !== numericalWords(claim.numerical)) problems.push(`${claim.id}: its numerical check says ${said}, the index ${claim.numerical}`);
    if (!/^Lean proof: [a-z ]+ · Numerical check: [a-z ]+ · Biology: [a-z ]+(; \d+ pieces? of evidence recorded)?$/.test(item.lines?.[0] || "")) problems.push(`${claim.id}: its three answers are not one plain line`);
  }
  for (const [status, count] of tally(own, "numerical")) {
    const words = `${count} ${numericalWords(status)}`;
    if (!new RegExp(`\\b${words}\\b`).test(part.note || "")) problems.push(`its opening line leaves out ${words}`);
  }
  for (const status of ["checked", "failed", "open"]) if (!tally(own, "numerical").has(status) && new RegExp(`\\b0 ${status}\\b`).test(part.note || "")) problems.push(`its opening line says 0 ${status}`);
  // What a visitor reads of it: its title, its opening line, and each line's words and links' words.
  const text = [part.title, part.note, ...part.items.flatMap((item) => [item.label, item.detail, ...(item.lines || []), ...(item.links || []).map((link) => link.text)])].filter(Boolean).join("\n");
  if (!own.length) {
    if (part.items[0]?.label !== NO_DIRECT) problems.push(`a piece no claim names does not say "${NO_DIRECT}"`);
    if (/\bopen\b/i.test(text)) problems.push("a piece no claim names is said open");
  }
  // A failed check gives the claim's recorded result whole, in the Lean project's words, beside a line that says the claim's
  // check failed; the sentence that its comparisons do not say which piece failed stands only where it has no recorded result.
  for (const item of lines) {
    const claim = index.claims.find((one) => one.id === item.claim);
    if (claim.numerical !== "failed") continue;
    if (typeof claim.result === "string") {
      if (item.note !== claim.result) problems.push(`${claim.id}: its line does not give its recorded result whole, in the Lean project's words`);
      if (!(item.lines || []).includes(FAILED_LINE)) problems.push(`${claim.id}: its line does not say that the claim's check failed`);
      if ((item.lines || []).some((line) => /not say which/.test(line))) problems.push(`${claim.id}: its line says its comparisons do not say which piece failed, beside a recorded result`);
    } else if (claim.comparisons.some((comparison) => comparison.pieces.length > 1) && !(item.lines || []).some((line) => /do(es)? not say which of them failed/.test(line))) problems.push(`${claim.id}: a failure over several pieces with no recorded result is not said so`);
  }
  return problems;
}

/** The index's first claim proved whose numerical check failed and that names a declared piece, with that piece; none is a failure, never a pass. */
function failedOnPiece(index = claimsRaw) {
  const pieceOf = (claim) => library.pieces.find((piece) => piece.declared && claim.about.includes(piece.declared.id));
  const claim = index.claims.find((one) => one.formal === "proved" && one.numerical === "failed" && pieceOf(one));
  assert.ok(claim, "the index holds a claim proved whose numerical check failed and that names a declared piece");
  return { claim, piece: pieceOf(claim) };
}

/** The line a failed claim's entry says above its recorded result (src/lenses/laws_claims.js, claimItem). */
const FAILED_LINE = "The claim's numerical check failed. Its recorded result, in the Lean project's words:";
const REPOSITORY = /^https:\/\/github\.com\/Eidosoma\/Cells\//;
const resultOf = (card) => card.sections?.find((section) => section.title === RESULT_TITLE)?.items?.[0] || null;

/**
 * Whether a claim's card gives its recorded result whole and as written: its paragraphs, broken where the index breaks them, are
 * the index's numerical.result character for character, under a title and a label that say they are the Lean project's words.
 */
function resultProblems(card, claim) {
  const item = resultOf(card);
  if (!item) return [`${claim.id}: its card has no recorded result`];
  const problems = [];
  if (typeof claim.result === "string") {
    if ((item.lines || []).join("\n\n") !== claim.result) problems.push(`${claim.id}: its card's recorded result is not the index's, whole and as written`);
    if (item.label !== "The Lean project's record" || !/Quoted whole and unchanged/.test(card.sections.find((section) => section.title === RESULT_TITLE).note || "")) problems.push(`${claim.id}: its recorded result is not marked as the Lean project's words`);
  } else if (item.label !== "No recorded result") problems.push(`${claim.id}: a claim with no recorded result is given one`);
  return problems;
}

/** What a card says in its own words: its facts, notes, lines, details and links' words, the Lean project's recorded result left out. */
function viewerTexts(entity, claim = null) {
  const quoted = new Set(typeof claim?.result === "string" ? [claim.result, ...claim.result.split("\n\n")] : []);
  const texts = [entity.plain, ...(entity.facts || []).map(([label, value]) => `${label}: ${value}`)];
  for (const section of entity.sections || []) {
    texts.push(section.title, section.note);
    for (const item of section.items || []) texts.push(item.label, item.detail, ...(item.lines || []), item.note, ...(item.links || []).map((link) => link.text));
  }
  return texts.filter((text) => typeof text === "string" && text && !quoted.has(text));
}

/** A failure laid on a piece: a text of the viewer's own that names a piece's ID and a failure together. */
const blameProblems = (texts, ids) => texts.flatMap((text) => (/\bfail/i.test(text) ? [...ids].filter((id) => text.includes(id)).map((id) => `"${text.slice(0, 90)}" lays a failure on ${id}`) : []));

/**
 * Every link a claim's card or line makes into the repository is at the commit the viewer read lean/ at, by its full hash, and
 * every source it names is at that commit; an address the record's own words hold is theirs, as written.
 */
function pinProblems(entity, stamp, claims) {
  const quoted = (url) => claims.some((claim) => (claim.result || "").includes(`(${url})`));
  const problems = [];
  for (const section of entity.sections || []) for (const item of section.items || []) for (const link of item.links || []) if (REPOSITORY.test(link.url) && !quoted(link.url) && !link.url.startsWith(`https://github.com/Eidosoma/Cells/blob/${stamp}/`)) problems.push(`${link.text}: ${link.url} is not at ${stamp.slice(0, 8)}`);
  for (const source of entity.sources || []) if (source.revision !== stamp) problems.push(`${source.path} is linked at ${source.revision}, not at ${stamp.slice(0, 8)}`);
  return problems;
}

/**
 * The revisions a card says, each apart and named for what it is: the engine shown here (the manifest's), the Lean inventory's
 * (lean/registry.json's own), the commit the viewer read lean/ at (that reading it again runs no check), and on a claim's card
 * each comparison's own tested and recorded revisions.
 */
function revisionProblems(entity, claim = null) {
  const facts = new Map(entity.facts);
  const problems = [];
  if (!(facts.get("The engine shown here") || "").startsWith(`main ${library.manifest.short}`)) problems.push("the engine shown here is not the manifest's revision");
  const registry = claimsRaw.stamp.registry?.revision;
  const inventory = facts.get("The Lean inventory was made from") || "";
  const shown = registry === library.manifest.revision ? "the same revision as the engine shown here" : "not the engine shown here";
  if (!inventory.startsWith(registry ? `engine ${registry.slice(0, 8)}` : "not recorded") || (registry && !inventory.endsWith(`; ${shown}, and not when a check ran`))) problems.push("the Lean inventory's revision is not lean/registry.json's, said apart from the engine shown and from a check");
  const read = facts.get("The viewer read lean/ at") || "";
  if (!read.startsWith(claimsRaw.stamp.index.short) || !/reading it again runs no check/.test(read)) problems.push("the commit lean/ was read at is not said, or not said apart from a check");
  if (claim) {
    const ran = facts.get("Its numerical checks ran at") || "";
    for (const comparison of claim.comparisons) {
      const words = `${comparison.id}: ${comparison.engine_revision ? `engine ${comparison.engine_revision.slice(0, 8)}` : "a reference"}, ${comparison.record_revision ? `recorded at ${comparison.record_revision.slice(0, 8)}` : "no record revision recorded"}`;
      if (!ran.includes(words)) problems.push(`${comparison.id}: its own revisions are not said (${words})`);
    }
  }
  return problems;
}

test("the Lean claims' file is the tool's make of lean/ at its own stamp, the newest commit that changed lean/ when it was made", (t) => {
  // Its contract: the file holds, and the tool's words are the schema's.
  assert.equal(claimsRaw.format, CLAIMS_FORMAT);
  assert.deepEqual(claimsProblems(claimsRaw), []);
  assert.ok(!MACHINE.test(readFileSync(CLAIMS_PATH, "utf8")), "no machine path in the file");
  assert.match(contract, /## The Lean project's claims/);
  // Held to a make of lean/ as Git holds it at the file's own stamp, never the live lean/: a landing of the Lean project that
  // moves lean/ turns nothing red here (the tool's --check says it has moved, and the file is made again at the next refresh).
  const stamp = claimsRaw.stamp.index.revision;
  if (spawnSync("git", ["-C", ROOT, "cat-file", "-e", `${stamp}:lean/claims.json`]).status !== 0) return t.skip(`lean/ at ${stamp.slice(0, 8)}, the file's stamp, is not in this checkout: the file is not made again here`);
  const made = claimsTool(["--at", stamp, "--out", "-"]);
  assert.equal(made.status, 0, made.stderr);
  assert.equal(made.stdout, readFileSync(CLAIMS_PATH, "utf8"), "made again from lean/ at its stamp, the same bytes: run python3 -I tools/extract_lean_claims.py");
  const checked = claimsTool(["--check"]);
  assert.equal(checked.status, 0, checked.stderr);
  assert.match(checked.stdout, new RegExp(`^the file is the make of lean/ at ${stamp.slice(0, 8)}`));
  // The index read directly at that revision: every claim, with its three statuses and its comparisons' own revisions, as written.
  const show = (file) => JSON.parse(spawnSync("git", ["-C", ROOT, "show", `${stamp}:${file}`], { encoding: "utf8", maxBuffer: 1 << 26 }).stdout);
  const index = show("lean/claims.json");
  assert.deepEqual(claimsRaw.claims.map((claim) => [claim.id, claim.about, claim.formal, claim.numerical, claim.biology.status]), index.claims.map((claim) => [claim.id, claim.formal.about || [], claim.formal.status, claim.numerical.status, claim.biology.status]));
  for (const claim of claimsRaw.claims) for (const comparison of claim.comparisons) for (const key of ["engine_revision", "record_revision"]) assert.equal(comparison[key], index.comparisons[comparison.id][key] ?? null, `${claim.id}: ${comparison.id}'s ${key}`);
  // Each claim's recorded result, whole and verbatim: the index's numerical.result at the stamp, character for character, or
  // null where it holds none (finding 10 of the review of 20 December: none of the 183 was carried over before).
  const own = (claim) => (typeof claim.numerical.result === "string" && claim.numerical.result ? claim.numerical.result : null);
  const verbatim = (file) => file.claims.flatMap((claim, k) => (claim.result === own(index.claims[k]) ? [] : [`${claim.id}: its recorded result is not the index's numerical.result, verbatim`]));
  assert.deepEqual(verbatim(claimsRaw), []);
  assert.equal(claimsRaw.claims.filter((claim) => typeof claim.result === "string").length, index.claims.filter(own).length);
  // Planted: the reviewed claim's result with one word altered, cut short at its first sentence, and dropped. Each is caught: by
  // this row, a dropped one by the file's own rules too, and an altered one by the tool's check against its stamp.
  const reviewed = claimsRaw.claims.find((claim) => claim.id === "ideal-flux-sensitivity");
  assert.match(reviewed?.result || "", /derivative of zero/, "the claim of the finding, with the words it is planted in");
  const planted = (change) => {
    const copy = structuredClone(claimsRaw);
    change(copy.claims.find((claim) => claim.id === reviewed.id));
    return copy;
  };
  const altered = planted((claim) => (claim.result = claim.result.replace("derivative of zero", "derivative of one")));
  const cut = planted((claim) => (claim.result = claim.result.slice(0, claim.result.indexOf(". ") + 1)));
  const dropped = planted((claim) => delete claim.result);
  for (const [name, file] of [["one word altered", altered], ["cut short", cut], ["dropped", dropped]]) assert.deepEqual(verbatim(file), [`${reviewed.id}: its recorded result is not the index's numerical.result, verbatim`], name);
  assert.ok(claimsProblems(dropped).includes(`${reviewed.id}: no recorded result member`), "a dropped result breaks the file's own rules");
  mkdirSync(path.join(ROOT, "out"), { recursive: true });
  const scratch = mkdtempSync(path.join(ROOT, "out", "lean-claims-"));
  try {
    const text = readFileSync(CLAIMS_PATH, "utf8");
    const changed = text.replace("derivative of zero", "derivative of one");
    assert.notEqual(changed, text);
    writeFileSync(path.join(scratch, "claims.json"), changed);
    const refused = claimsTool(["--check", "--out", path.join(scratch, "claims.json")]);
    assert.equal(refused.status, 1, "the tool's check refuses a file whose recorded result was altered");
    assert.match(refused.stderr, /is not the make of lean\/ at/);
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
  // The registry's revision is said where it records one, and "not recorded" where it does not.
  const registry = show("lean/registry.json");
  assert.equal(claimsRaw.stamp.registry.revision, typeof registry.revision === "string" ? registry.revision : null);
  // The tool refuses what it will not read.
  assert.equal(claimsTool(["--repo", path.join(ROOT, "tests"), "--out", "-"]).status, 2, "a checkout with no lean/claims.json");
});

test("the totals count each claim once: a claim that names two pieces is never counted twice, in the file or over the pieces", async () => {
  const claims = new Claims(claimsRaw);
  // Over the manifest's pieces, joined by the full ID as formal.about writes it, each claim once.
  const ids = new Set(manifest.pieces.map((piece) => piece.id));
  const naming = claimsRaw.claims.filter((claim) => claim.about.some((name) => ids.has(name)));
  const over = claims.overPieces(library);
  assert.deepEqual(over.naming.map((claim) => claim.id), naming.map((claim) => claim.id));
  assert.deepEqual(over.several.map((claim) => claim.id), naming.filter((claim) => new Set(claim.about.filter((name) => ids.has(name))).size > 1).map((claim) => claim.id));
  assert.equal(over.naming.length + over.none.length + over.others.length, claimsRaw.claims.length, "every claim is counted once, in one of three");
  assert.ok(over.several.length > 0, "some claim names several pieces here");
  const { describeList } = await import("../src/lenses/laws_claims.js");
  const list = describeList(library, ready(), null);
  const fact = (label) => list.facts.find(([name]) => name === label)?.[1];
  for (const status of new Set(claimsRaw.claims.map((claim) => claim.numerical))) {
    const count = new Set(claimsRaw.claims.filter((claim) => claim.numerical === status).map((claim) => claim.id)).size;
    assert.match(fact("Numerical checks"), new RegExp(`\\b${count} ${numericalWords(status)}\\b`), status);
  }
  assert.equal(fact("Numerical checks").match(/\d+/g).map(Number).reduce((sum, count) => sum + count, 0), claimsRaw.claims.length, "each claim once");
  assert.match(fact("Naming pieces of the manifest"), new RegExp(`^${naming.length} claims, ${over.several.length} of them several pieces; each counted once$`));
  // Planted: totals made by summing over the pieces, so that a claim naming two pieces counts twice. It is caught.
  const twice = structuredClone(claimsRaw);
  const doubled = new Map();
  for (const claim of twice.claims) for (const name of claim.about) doubled.set(claim.numerical, (doubled.get(claim.numerical) || 0) + (name ? 1 : 0));
  twice.totals.numerical = Object.fromEntries(doubled);
  assert.ok(claimsProblems(twice).some((problem) => /not its claims' own, each counted once/.test(problem)), "a total over pieces that counts a claim twice is caught");
  assert.throws(() => new Claims(twice), /not valid/);
  // And a list of claims that holds one twice is tallied once.
  assert.equal(tally([...naming.slice(0, 1), ...naming.slice(0, 1)], "numerical").get(naming[0].numerical), 1);
});

test("a piece's card has its proofs apart from its status: each claim once, a failed check said failed, a piece with no claim in the library's words", async () => {
  const { describe } = await import("../src/lenses/laws_card.js");
  const state = ready();
  const map = { source_base_url: `https://github.com/Eidosoma/Cells/blob/${manifest.revision}/` };
  let failed = 0, none = 0;
  for (const piece of library.pieces.filter((item) => item.declared)) {
    const entity = describe(library, `laws:${piece.id}`, { map, claims: state });
    assert.deepEqual(proofProblems(entity, piece, claimsRaw), [], piece.id);
    // Apart from the status: its own part, never a chip, a swatch or a fact beside the status.
    assert.ok(entity.facts.some(([label]) => label === "Status"), `${piece.id}: its status is said as before`);
    // Nothing of the index among its facts: no claim's title, no answer, no word of the index's file. (The engine's own words,
    // a scope that names Lean among them, are not the index's.)
    const fromIndex = [...claimsRaw.claims.map((claim) => claim.title), "Lean proof:", "Numerical check", "lean/claims.json", PROOFS_TITLE];
    assert.ok(!entity.facts.some(([label, value]) => fromIndex.some((words) => `${label} ${value}`.includes(words))), `${piece.id}: nothing of the Lean index among its facts`);
    assert.ok(!JSON.stringify(entity.chips).includes("Lean") && entity.status === null, `${piece.id}: nothing of the Lean index as a chip or a level`);
    const part = proofsOf(entity);
    failed += part.items.filter((item) => / · Numerical check: failed · /.test(item.lines?.[0] || "")).length;
    none += part.items[0].label === NO_DIRECT;
    // Each line links its page in the Lean project at the revision read, by the full hash.
    for (const item of part.items.filter((one) => one.claim)) assert.equal(item.links[0].url, `https://github.com/Eidosoma/Cells/blob/${claimsRaw.stamp.index.revision}/lean/claims/${item.claim}.md`);
  }
  const ids = new Set(manifest.pieces.map((piece) => piece.id));
  assert.equal(failed, claimsRaw.claims.filter((claim) => claim.numerical === "failed").reduce((sum, claim) => sum + new Set(claim.about.filter((name) => ids.has(name))).size, 0), "every failed check on each piece it names");
  assert.equal(none, manifest.pieces.filter((piece) => !claimsRaw.claims.some((claim) => claim.about.includes(piece.id))).length);
  // A piece with a claim proved whose numerical check failed shows both: the first such claim of the index that names a
  // declared piece (moving-slot-rotors until D535 recorded its check cleared). An index that holds none fails the row.
  const { claim: unmet, piece: onPiece } = failedOnPiece();
  const shown = proofsOf(describe(library, `laws:${onPiece.id}`, { map, claims: state })).items.find((item) => item.claim === unmet.id);
  assert.match(shown?.lines?.[0] || "", /^Lean proof: proved · Numerical check: failed · Biology: /, `${unmet.id} on ${onPiece.id}`);
  // Planted: a failed check shown as checked, and a piece with no claim said open. Both are caught.
  const failing = library.pieces.find((piece) => claimsRaw.claims.some((claim) => claim.numerical === "failed" && claim.about.includes(piece.declared?.id)));
  const planted = structuredClone(describe(library, `laws:${failing.id}`, { map, claims: state }));
  for (const item of proofsOf(planted).items) if (item.lines) item.lines[0] = item.lines[0].replace("Numerical check: failed", "Numerical check: checked");
  assert.ok(proofProblems(planted, failing, claimsRaw).some((problem) => /numerical check says checked, the index failed/.test(problem)), "a failed check shown as checked is caught");
  const kind = library.pieces.find((piece) => piece.declared && !claimsRaw.claims.some((claim) => claim.about.includes(piece.declared.id)));
  const open = structuredClone(describe(library, `laws:${kind.id}`, { map, claims: state }));
  proofsOf(open).items[0].label = "Open";
  assert.deepEqual(proofProblems(open, kind, claimsRaw).sort(), [`a piece no claim names does not say "${NO_DIRECT}"`, "a piece no claim names is said open"].sort(), "a piece with no claim said open is caught");
  // Finding 10 of the review of 20 December. A failed claim's line gives its recorded result whole, as the Lean project's words;
  // no line lays the failure on a piece; and every link the part makes is at the commit lean/ was read at, whatever revision the
  // page's own address is at (the manifest's, another, or a branch). Planted: the result with a word altered, a line that says
  // the piece failed, and a link that follows a branch. Each is caught.
  const declared = new Set(library.pieces.filter((piece) => piece.declared).map((piece) => piece.declared.id));
  for (const base of [map, { source_base_url: `https://github.com/Eidosoma/Cells/blob/${"a".repeat(40)}/` }, { source_base_url: "https://github.com/Eidosoma/Cells/blob/main/" }]) {
    for (const piece of library.pieces.filter((item) => item.declared)) {
      const part = proofsOf(describe(library, `laws:${piece.id}`, { map: base, claims: state }));
      assert.deepEqual(pinProblems({ sections: [part] }, claimsRaw.stamp.index.revision, claimsRaw.claims), [], `${piece.id} at ${base.source_base_url}`);
      const own = claimsRaw.claims.filter((claim) => claim.about.includes(piece.declared.id));
      assert.deepEqual(blameProblems(viewerTexts({ sections: [part] }).filter((text) => !own.some((claim) => claim.result === text)), declared), [], piece.id);
    }
  }
  // The part's opening line says the commit lean/ was read at and the Lean inventory's revision, each for what it is, on every
  // piece a claim names. Planted: the inventory's words taken away. It is caught.
  const registry = claimsRaw.stamp.registry.revision;
  const partRevisions = (part) => [
    ...((part.note || "").startsWith(`From its index (lean/claims.json), as the viewer read lean/ at ${claimsRaw.stamp.index.short}. `) ? [] : ["the commit lean/ was read at is not said"]),
    ...(!registry || (part.note || "").includes(`The Lean inventory was made from engine ${registry.slice(0, 8)} (lean/registry.json's revision), ${registry === manifest.revision ? "the same revision as" : "not"} the engine shown here.`) ? [] : ["the Lean inventory's revision is not said apart"]),
  ];
  for (const piece of library.pieces.filter((item) => item.declared && claimsRaw.claims.some((claim) => claim.about.includes(item.declared.id)))) assert.deepEqual(partRevisions(proofsOf(describe(library, `laws:${piece.id}`, { map, claims: state }))), [], piece.id);
  const unsaid = proofsOf(structuredClone(describe(library, `laws:${failing.id}`, { map, claims: state })));
  unsaid.note = unsaid.note.replace(/ The Lean inventory was made from .*? the engine shown here\./, "");
  if (registry) assert.deepEqual(partRevisions(unsaid), ["the Lean inventory's revision is not said apart"], "a part that leaves out the Lean inventory's revision is caught");
  const lines = proofsOf(describe(library, `laws:${failing.id}`, { map, claims: state })).items.filter((item) => item.claim && claimsRaw.claims.find((claim) => claim.id === item.claim).numerical === "failed");
  assert.ok(lines.length > 0 && lines.every((item) => item.note === claimsRaw.claims.find((claim) => claim.id === item.claim).result), `${failing.id}: each failed claim's line gives its recorded result`);
  const reworded = structuredClone(describe(library, `laws:${failing.id}`, { map, claims: state }));
  const line = proofsOf(reworded).items.find((item) => item.claim === lines[0].claim);
  line.note = line.note.replace(/\b(\w{4,})\b/, "$1s");
  assert.ok(proofProblems(reworded, failing, claimsRaw).includes(`${line.claim}: its line does not give its recorded result whole, in the Lean project's words`), "a recorded result reworded on a piece's card is caught");
  line.lines.push(`${failing.declared.id} failed.`);
  assert.deepEqual(blameProblems(viewerTexts({ sections: [proofsOf(reworded)] }).filter((text) => text !== line.note), declared), [`"${failing.declared.id} failed." lays a failure on ${failing.declared.id}`], "a piece said to have failed is caught");
  line.links[0].url = line.links[0].url.replace(claimsRaw.stamp.index.revision, "main");
  assert.equal(pinProblems({ sections: [proofsOf(reworded)] }, claimsRaw.stamp.index.revision, claimsRaw.claims).length, 1, "a claim's link that follows a branch is caught");
});

test("the list holds every claim, those that name no piece of the manifest among them, each saying what it is about", async () => {
  const { describeList, describeClaim, aboutWords } = await import("../src/lenses/laws_claims.js");
  const state = ready();
  const listed = (entity) => new Set(entity.sections.flatMap((section) => section.items.map((item) => item.claim)).filter(Boolean));
  const missing = (entity) => claimsRaw.claims.filter((claim) => !listed(entity).has(claim.id)).map((claim) => claim.id);
  const list = describeList(library, state, null);
  assert.deepEqual(missing(list), [], "every claim is listed");
  const ids = new Set(manifest.pieces.map((piece) => piece.id));
  const loose = claimsRaw.claims.filter((claim) => !claim.about.some((name) => ids.has(name)));
  assert.deepEqual(list.sections[0].items.map((item) => item.claim).sort(), loose.map((claim) => claim.id).sort(), "those that name no piece of the manifest stand first, every one shown");
  assert.equal(list.sections[0].shown, loose.length);
  for (const claim of loose) {
    const about = aboutWords(state.claims, claim, library);
    assert.match(about, /^No piece of the manifest/, claim.id);
    for (const name of claim.about) assert.ok(about.includes(name) && about.includes("do not list as"), `${claim.id}: it says which ID it names, and that it is no piece`);
  }
  // Planted: a claim that names no piece left out of the list. It is caught.
  const planted = structuredClone(list);
  const gone = loose.find((claim) => !claim.about.length) || loose[0];
  planted.sections = planted.sections.map((section) => ({ ...section, items: section.items.filter((item) => item.claim !== gone.id) }));
  assert.deepEqual(missing(planted), [gone.id], "a claim with no piece missing from the list is caught");
  // Each claim has its own card at its own address: its three answers as facts, each comparison with its own revisions,
  // the biology as the index states it, and a link to its page at the revision read.
  for (const claim of claimsRaw.claims) {
    const card = describeClaim(library, state, claim.id, null);
    assert.equal(card.id, claimPageId(claim.id));
    const facts = Object.fromEntries(card.facts);
    assert.equal(facts["Numerical check"], numericalWords(claim.numerical), claim.id);
    const comparisons = card.sections.find((section) => section.title === "Numerical comparisons").items;
    assert.deepEqual(comparisons.map((item) => item.label), claim.comparisons.map((comparison) => comparison.id), claim.id);
    for (const [item, comparison] of comparisons.map((one, k) => [one, claim.comparisons[k]])) {
      if (comparison.engine_revision) assert.ok(item.detail.includes(`tested at engine ${comparison.engine_revision.slice(0, 8)}`), comparison.id);
      else assert.ok(item.detail.includes("no engine revision recorded"), `${comparison.id}: a reference comparison's missing engine revision is said, never made up`);
    }
    const works = claim.biology.evidence.filter((work) => work.doi);
    const biology = JSON.stringify(card.sections);
    for (const work of works) assert.ok(biology.includes(`https://doi.org/${work.doi}`), `${claim.id}: ${work.doi}`);
    assert.deepEqual(card.sources, [{ path: `lean/claims/${claim.id}.md`, revision: claimsRaw.stamp.index.revision, where: `its page in the Lean project, at ${claimsRaw.stamp.index.short} (no link: the page names no repository)` }]);
    // Its recorded result, whole and as written, checked or failed, and the revisions apart (finding 10 of the review of 20 December).
    assert.deepEqual(resultProblems(card, claim), [], claim.id);
    assert.deepEqual(revisionProblems(card, claim), [], claim.id);
  }
  assert.deepEqual(revisionProblems(list), [], "the list says the revisions apart");
  // Planted: a card's recorded result with one word altered, and taken away; the engine shown and the Lean inventory's revision
  // given each other's place. Each is caught.
  const reviewed = claimsRaw.claims.find((claim) => claim.id === "ideal-flux-sensitivity");
  const card = () => structuredClone(describeClaim(library, state, reviewed.id, null));
  const altered = card();
  resultOf(altered).lines[0] = resultOf(altered).lines[0].replace("derivative of zero", "derivative of one");
  assert.deepEqual(resultProblems(altered, reviewed), [`${reviewed.id}: its card's recorded result is not the index's, whole and as written`], "a word altered is caught");
  const taken = card();
  taken.sections = taken.sections.filter((section) => section.title !== RESULT_TITLE);
  assert.deepEqual(resultProblems(taken, reviewed), [`${reviewed.id}: its card has no recorded result`], "a result taken away is caught");
  const swapped = card();
  const at = (label) => swapped.facts.find(([name]) => name === label);
  [at("The engine shown here")[1], at("The Lean inventory was made from")[1]] = [at("The Lean inventory was made from")[1], at("The engine shown here")[1]];
  assert.deepEqual(revisionProblems(swapped, reviewed), ["the engine shown here is not the manifest's revision", "the Lean inventory's revision is not lean/registry.json's, said apart from the engine shown and from a check"], "the two engine revisions mistaken for each other are caught");
  // Planted: two comparisons that share both revisions said once, as if they were one run. It is caught.
  const shared = claimsRaw.claims.find((claim) => claim.comparisons.length > 1 && new Set(claim.comparisons.map((comparison) => `${comparison.engine_revision} ${comparison.record_revision}`)).size === 1);
  assert.ok(shared, "a claim whose comparisons share both revisions is here to show");
  const merged = structuredClone(describeClaim(library, state, shared.id, null));
  const ran = merged.facts.find(([name]) => name === "Its numerical checks ran at");
  ran[1] = ran[1].split("; ")[0].replace(/^[^:]+: /, "");
  assert.ok(revisionProblems(merged, shared).some((problem) => problem.startsWith(`${shared.comparisons[1].id}: `)), "comparisons merged into one are caught");
});

test("a claim's card links the full claim and the links its words hold at the commit lean/ was read at, never on a branch, and each linked file is there", async (t) => {
  const { describeClaim, describeList } = await import("../src/lenses/laws_claims.js");
  const state = ready();
  const stamp = claimsRaw.stamp.index.revision;
  const relative = new Set();
  for (const map of [{ source_base_url: `https://github.com/Eidosoma/Cells/blob/${manifest.revision}/` }, { source_base_url: `https://github.com/Eidosoma/Cells/blob/${"a".repeat(40)}/` }, { source_base_url: "https://github.com/Eidosoma/Cells/blob/main/" }]) {
    assert.deepEqual(pinProblems(describeList(library, state, map), stamp, claimsRaw.claims), [], `the list, at ${map.source_base_url}`);
    for (const claim of claimsRaw.claims) {
      const card = describeClaim(library, state, claim.id, map);
      assert.deepEqual(pinProblems(card, stamp, claimsRaw.claims), [], `${claim.id}, at ${map.source_base_url}`);
      // The full claim: its own page in the Lean project, at that commit, by its full hash.
      const links = resultOf(card).links;
      assert.equal(links[0].url, `https://github.com/Eidosoma/Cells/blob/${stamp}/lean/claims/${claim.id}.md`, claim.id);
      // Each link the record's words hold, by its own words: an address relative to the claim's page read there at the same commit, a full address as written.
      const written = [...(claim.result || "").matchAll(/\[([^\]]+)\]\(([^)\s]+)\)/g)];
      assert.deepEqual(links.slice(1).map((link) => link.text), written.map(([, words]) => words), claim.id);
      for (const [link, [, , address]] of links.slice(1).map((one, k) => [one, written[k]])) {
        if (/^https:\/\//.test(address)) assert.equal(link.url, address, claim.id);
        else relative.add(link.url.slice(`https://github.com/Eidosoma/Cells/blob/${stamp}/`.length).split("#")[0]);
      }
    }
  }
  // Planted: the full claim linked on a branch, and a claim's page named at the manifest's revision. Each is caught.
  const reviewed = claimsRaw.claims.find((claim) => claim.id === "ideal-flux-sensitivity");
  const planted = structuredClone(describeClaim(library, state, reviewed.id, { source_base_url: `https://github.com/Eidosoma/Cells/blob/${stamp}/` }));
  resultOf(planted).links[0].url = resultOf(planted).links[0].url.replace(stamp, "main");
  planted.sources[0].revision = manifest.revision;
  assert.equal(pinProblems(planted, stamp, claimsRaw.claims).length, 2, "a link on a branch and a source at another revision are caught");
  // Every file a relative address names is there at that commit, where the main checkout is here to ask.
  assert.ok(relative.size > 0, "some recorded result links a file of the repository by a relative address");
  if (spawnSync("git", ["-C", ROOT, "cat-file", "-e", `${stamp}^{commit}`]).status !== 0) return t.skip(`${stamp.slice(0, 8)}, the commit lean/ was read at, is not in this checkout`);
  for (const file of relative) assert.equal(spawnSync("git", ["-C", ROOT, "cat-file", "-e", `${stamp}:${file}`]).status, 0, `${file} is not at ${stamp.slice(0, 8)}`);
});

test("what the index has not exercised yet is said as written: an open proof or check, a status of no known word, a registry with its revision", async () => {
  const { describeClaim, describeList, answersLine } = await import("../src/lenses/laws_claims.js");
  const fixture = structuredClone(claimsRaw);
  const [first, second] = fixture.claims;
  first.formal = "open";
  first.numerical = "open";
  second.numerical = "rerun";
  fixture.stamp.registry = { path: "lean/registry.json", revision: "0123456789abcdef0123456789abcdef01234567", dirty: false };
  for (const key of ["formal", "numerical"]) fixture.totals[key] = Object.fromEntries([...tally(fixture.claims, key)].sort());
  assert.deepEqual(claimsProblems(fixture), []);
  const state = { status: "ready", claims: new Claims(fixture) };
  assert.match(answersLine(first), /^Lean proof: open · Numerical check: open · /);
  assert.match(answersLine(second), / · Numerical check: rerun · /, "a status of no known word is said as written, never as checked");
  assert.equal(Object.fromEntries(describeClaim(library, state, second.id, null).facts)["Numerical check"], "rerun");
  // The Lean inventory's revision is lean/registry.json's own, said as an engine revision that is not the engine shown here
  // (or the same revision, where it is) and not when a check ran, on the list and on a claim's card alike.
  const inventory = (entity) => Object.fromEntries(entity.facts)["The Lean inventory was made from"];
  assert.match(inventory(describeList(library, state, null)), /^engine 01234567, its tree with no changes \(lean\/registry\.json's revision\): /);
  assert.equal(inventory(describeClaim(library, state, second.id, null)), inventory(describeList(library, state, null)));
  // Where the Lean inventory was made from the very engine shown here, it says so, and never that it is another.
  fixture.stamp.registry = { path: "lean/registry.json", revision: manifest.revision, dirty: false };
  assert.match(inventory(describeList(library, { status: "ready", claims: new Claims(fixture) }, null)), /; the same revision as the engine shown here, and not when a check ran$/);
  fixture.stamp.registry = { path: "lean/registry.json", revision: null, dirty: null };
  assert.equal(inventory(describeList(library, { status: "ready", claims: new Claims(fixture) }, null)), "not recorded: lean/registry.json states no revision");
  const registry = claimsRaw.stamp.registry.revision;
  assert.ok(inventory(describeList(library, ready(), null)).startsWith(registry ? `engine ${registry.slice(0, 8)}` : "not recorded"));
});

test("the claims are read once, when a card first asks: while they are read, and where they cannot be, a card says so and never that none is listed", async () => {
  const { describe } = await import("../src/lenses/laws_card.js");
  const kind = library.pieces.find((piece) => piece.declared && !claimsRaw.claims.some((claim) => claim.about.includes(piece.declared.id)));
  // Read beside the page, once.
  let asked = 0;
  const scene = { laws: raw };
  assert.equal(claimsSeen(scene).status, "unread", "the list asks nothing");
  const state = claimsState(scene, { load: async (file) => (asked++, assert.equal(file, "laws/claims.json"), claimsRaw) });
  const waiting = describe(library, `laws:${kind.id}`, { claims: state });
  assert.equal(proofsOf(waiting).items[0].label, "Reading the Lean project's index…");
  assert.ok(waiting.pending instanceof Promise, "the card says what it waits on, so the panel is drawn again");
  await waiting.pending;
  assert.equal(proofsOf(describe(library, `laws:${kind.id}`, { claims: claimsState(scene) })).items[0].label, NO_DIRECT);
  assert.equal(asked, 1);
  // A read that fails is said, and is not asked for again while the page is open: a card drawn again never asks in a loop.
  const broken = { laws: raw };
  const failing = claimsState(broken, { load: async () => { throw new Error("laws/claims.json answered 404"); } });
  await failing.ready;
  const said = describe(library, `laws:${kind.id}`, { claims: failing });
  assert.equal(proofsOf(said).items[0].label, "The Lean project's index could not be read");
  assert.ok(!JSON.stringify(said).includes(NO_DIRECT), "a failed read never reads as no claim listed");
  let again = 0;
  describe(library, `laws:${kind.id}`, { claims: claimsState(broken, { load: async () => (again++, claimsRaw) }) });
  assert.equal(again, 0, "a failed read is not asked for again as the card is drawn again");
  // The standalone page carries the file in its scene, and has it at once; the map's page publishes it beside itself.
  assert.equal(claimsState({ laws: raw, lean_claims: claimsRaw }).status, "ready");
  const standalone = JSON.parse(readFileSync(path.join(ROOT, "src", "standalone", "laws.page.json"), "utf8"));
  assert.ok(standalone.data.some((item) => item.into === "lean_claims" && item.from === "data/laws/claims.json"));
  const { claimsFiles, buildPage } = await import("../tools/lib/build_page.mjs");
  assert.deepEqual((await claimsFiles()).files, [{ path: "laws/claims.json", source: CLAIMS_PATH }]);
  const page = await buildPage();
  const carried = JSON.parse(/<script type="application\/json">(.*?)<\/script>/s.exec(page)[1]);
  assert.equal(carried.lean_claims, undefined, "the map's page does not carry the claims");
  assert.ok(!page.includes('data-file="laws/claims.json"'), "nor beside its scene");
});

test("the way to every claim: from the Engine map's Lean part, from the library's card and its list, each by its address", async () => {
  const { doorsFor, LEAN_PART, textDescribe } = await import("../src/lenses/laws_card.js");
  const scene = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
  const part = scene.entities.find((entity) => entity.id === LEAN_PART);
  assert.ok(part?.facts?.some(([label, value]) => label === "Read by this map" && /^lean\/claims\.json/.test(value)), "the Engine map's part that gives the Lean totals");
  assert.deepEqual(doorsFor(part, { ...scene, laws: raw }), [{ label: "List every Lean claim in the Laws library", lens: "laws", select: LIST_ID }]);
  const { lens } = lensFor();
  for (const id of [LIST_ID, claimPageId(claimsRaw.claims[0].id)]) assert.ok(lens.has(id), id);
  const controls = readFileSync(path.join(ROOT, "src", "lenses", "laws_star_controls.js"), "utf8");
  assert.match(controls, /action\("Every Lean claim","lean-claims",\(\)=>view\.selectOnPage\(LIST_ID\)\)/, "the star atlas's card opens the list");
  // Where no 3D can be drawn, the list and a claim answer too.
  const text = { laws: raw };
  await claimsState(text, { load: async () => claimsRaw }).ready;
  assert.equal(textDescribe(text, LIST_ID).id, LIST_ID);
  const claim = claimsRaw.claims[0];
  assert.equal(textDescribe(text, claimPageId(claim.id)).label, claim.title);
});

test("the two cards of the review: the division made ahead and the vesicle's division, open biology with evidence, a failure over several pieces in the record's own words, the tested revision", async () => {
  const { describe } = await import("../src/lenses/laws_card.js");
  const { describeClaim, describeList, listEntries, testedLine, answersLine } = await import("../src/lenses/laws_claims.js");
  const state = ready();
  const pieceOf = (id) => library.pieces.find((piece) => piece.declared?.id === id);
  const lineOf = (entity, id) => proofsOf(entity).items.find((item) => item.claim === id);
  // The division made ahead, its claims as the index records them, and a claim proved whose check failed on the piece it names
  // (the division's own until D535 recorded moving-slot-rotors cleared), each with the revision it was tested at.
  const failedOne = failedOnPiece();
  const moving = pieceOf("cells.operator.moving_slot_division@1");
  const vesicle = claimsRaw.claims.find((claim) => claim.biology.status === "disagrees" && claim.numerical === "checked");
  for (const [piece, claims] of [[moving, claimsRaw.claims.filter((claim) => claim.about.includes("cells.operator.moving_slot_division@1"))], [failedOne.piece, [failedOne.claim]], [pieceOf(vesicle?.about[0]), [vesicle]]]) {
    if (!piece || !claims.length || !claims[0]) continue;
    const card = describe(library, `laws:${piece.id}`, { claims: state });
    for (const claim of claims) {
      const line = lineOf(card, claim.id);
      assert.match(line.lines[0], new RegExp(`^Lean proof: proved · Numerical check: ${claim.numerical} · Biology: `), claim.id);
      for (const revision of new Set(claim.comparisons.map((comparison) => comparison.engine_revision).filter(Boolean))) assert.ok(line.lines[1].includes(revision.slice(0, 8)), `${claim.id}: tested at ${revision.slice(0, 8)}`);
    }
  }
  // The vesicle's division: proved and checked, and the measurement that disagreed beside them, in the same weight, with its stated limits.
  if (vesicle) {
    assert.match(answersLine(vesicle), /^Lean proof: proved · Numerical check: checked · Biology: disagrees$/);
    const card = describeClaim(library, state, vesicle.id, null);
    const biology = card.sections.find((section) => section.title === "Biology, as the index states it");
    for (const work of vesicle.biology.evidence) {
      const item = biology.items.find((one) => one.label === work.citation);
      assert.ok(item && (!work.uncertainty || item.lines.includes(`Its stated uncertainty: ${work.uncertainty}`)), `${vesicle.id}: ${work.citation} with its stated uncertainty`);
    }
  }
  // Open biology with evidence recorded says how much, never open alone and never as support. Planted: open alone. It is caught.
  const openWith = claimsRaw.claims.filter((claim) => claim.biology.status === "open" && claim.biology.evidence.length);
  assert.ok(openWith.length > 0);
  const biologyProblem = (claim, line) => claim.biology.status === "open" && ((claim.biology.evidence.length && !new RegExp(`Biology: open; ${claim.biology.evidence.length} pieces? of evidence recorded$`).test(line)) || /support/.test(line)) ? `${claim.id}: its open biology is said as if nothing were recorded, or as support` : null;
  for (const claim of claimsRaw.claims) assert.equal(biologyProblem(claim, answersLine(claim)), null);
  assert.ok(biologyProblem(openWith[0], answersLine(openWith[0]).replace(/; \d+ pieces? of evidence recorded$/, "")), "open alone where evidence is recorded is caught");
  // Finding 10 of the review of 20 December. A failed check whose comparisons ran several pieces gives the Lean project's recorded
  // result whole, on its own card, on its line in the list and on the card of each piece it names, and never the sentence that
  // its comparisons do not say which piece failed: the record says what gave which value. No text of the viewer's own lays the
  // failure on a piece, and a piece its comparisons ran that it does not name has nothing of it on its card. Only a failed claim
  // with no recorded result (none at the file's stamp) says that they do not say which failed.
  const overSeveral = claimsRaw.claims.filter((claim) => claim.numerical === "failed" && claim.comparisons.some((comparison) => comparison.pieces.length > 1));
  assert.ok(overSeveral.length > 0, "a failed check over several pieces is here to show");
  const UNSAID = /not say which/;
  const declared = new Set(library.pieces.filter((piece) => piece.declared).map((piece) => piece.declared.id));
  const takingPart = (claim) => new Set([...declared, ...claim.about, ...claim.comparisons.flatMap((comparison) => comparison.pieces)]);
  const listLine = (claims, id) => describeList(library, claims, null).sections.flatMap((section) => section.items).find((item) => item.claim === id);
  const lineProblems = (claim, item) => [
    ...(item.note === claim.result ? [] : [`${claim.id}: its line does not give its recorded result whole`]),
    ...(item.lines.includes(FAILED_LINE) ? [] : [`${claim.id}: its line does not say that the claim's check failed`]),
    ...viewerTexts({ sections: [{ items: [item] }] }, claim).filter((text) => UNSAID.test(text)).map(() => `${claim.id}: its line says that its comparisons do not say which piece failed`),
    ...blameProblems(viewerTexts({ sections: [{ items: [item] }] }, claim), takingPart(claim)),
  ];
  let ranOnly = 0;
  for (const claim of overSeveral) {
    assert.ok(typeof claim.result === "string", `${claim.id}: a recorded result`);
    const card = describeClaim(library, state, claim.id, null);
    assert.deepEqual(resultProblems(card, claim), [], claim.id);
    assert.deepEqual(viewerTexts(card, claim).filter((text) => UNSAID.test(text)), [], `${claim.id}: its card never says its comparisons do not say which piece failed`);
    assert.deepEqual(blameProblems(viewerTexts(card, claim), takingPart(claim)), [], claim.id);
    assert.deepEqual(lineProblems(claim, listLine(state, claim.id)), [], `${claim.id}: its line in the list`);
    for (const name of claim.about) {
      const piece = pieceOf(name);
      if (piece) assert.deepEqual(lineProblems(claim, lineOf(describe(library, `laws:${piece.id}`, { claims: state }), claim.id)), [], `${piece.id}: ${claim.id}`);
    }
    for (const name of new Set(claim.comparisons.flatMap((comparison) => comparison.pieces))) {
      const piece = claim.about.includes(name) ? null : pieceOf(name);
      if (!piece) continue;
      const said = JSON.stringify(describe(library, `laws:${piece.id}`, { claims: state }));
      assert.ok(!said.includes(claim.id) && !said.includes(claim.title), `${piece.id}, which ${claim.id}'s comparisons ran and which it does not name, says nothing of it`);
      ranOnly++;
    }
  }
  assert.ok(ranOnly > 0, "a declared piece that a failed claim's comparisons ran, and that the claim does not name, is here to show");
  // Planted: the reviewed claim's recorded result taken away, which brings the sentence back (and the card says no result is
  // recorded, laying the failure on no piece still); the sentence put back beside a recorded result; a line that says a piece
  // that took part failed; and on its line, the result reworded. Each is caught.
  const reviewed = claimsRaw.claims.find((claim) => claim.id === "ideal-flux-sensitivity");
  const without = structuredClone(claimsRaw);
  without.claims.find((claim) => claim.id === reviewed.id).result = null;
  const bare = { status: "ready", claims: new Claims(without) };
  const bareCard = describeClaim(library, bare, reviewed.id, null);
  assert.equal(resultOf(bareCard).label, "No recorded result");
  assert.ok(viewerTexts(bareCard).some((text) => /^The claim's check failed, and this comparison does not say which of these \d+ pieces failed\.$/.test(text)), "with no recorded result, the card says its comparisons do not say which failed");
  assert.deepEqual(blameProblems(viewerTexts(bareCard), takingPart(reviewed)), [], "and lays the failure on no piece");
  const bareLine = listLine(bare, reviewed.id);
  assert.ok(bareLine.lines.some((line) => /do(es)? not say which of them failed/.test(line)) && bareLine.note === undefined, "and so does its line");
  const back = structuredClone(describeClaim(library, state, reviewed.id, null));
  back.sections.find((section) => section.title === "Numerical comparisons").items[0].lines.push("The claim's check failed, and this comparison does not say which of these 2 pieces failed.");
  assert.equal(viewerTexts(back, reviewed).filter((text) => UNSAID.test(text)).length, 1, "the sentence put back beside a recorded result is caught");
  const ranPiece = reviewed.comparisons[0].pieces.at(-1);
  const blamed = structuredClone(back);
  blamed.sections.find((section) => section.title === "Numerical comparisons").items[0].lines.push(`${ranPiece} failed.`);
  assert.deepEqual(blameProblems(viewerTexts(blamed, reviewed), takingPart(reviewed)), [`"${ranPiece} failed." lays a failure on ${ranPiece}`], "a piece that took part said to have failed is caught");
  const reworded = structuredClone(listLine(state, reviewed.id));
  reworded.note = reworded.note.replace("derivative of zero", "derivative of one");
  assert.deepEqual(lineProblems(reviewed, reworded), [`${reviewed.id}: its line does not give its recorded result whole`], "a result reworded on its line is caught");
  // A newer revision of the declarations than a comparison's is said plainly, with no word on whether the result holds there.
  const later = { revision: "f".repeat(40), short: "ffffffff" };
  // Each comparison apart, by its ID, with its own two revisions, never two merged into one: held on a claim
  // two of whose comparisons share both (moving-slot-rotors' two of D513 do), the only kind a merge would show on.
  const pairOf = (comparison) => `${comparison.engine_revision} ${comparison.record_revision}`;
  const tested = claimsRaw.claims.find((claim) => claim.comparisons.every((comparison) => comparison.engine_revision) && new Set(claim.comparisons.map(pairOf)).size < claim.comparisons.length);
  assert.ok(tested, "a claim with two comparisons that share both revisions is here to show");
  const said = testedLine(tested, later);
  assert.equal(said, `Tested, each comparison apart: ${tested.comparisons.map((comparison) => `${comparison.id}: engine ${comparison.engine_revision.slice(0, 8)}, recorded at ${comparison.record_revision.slice(0, 8)}`).join("; ")}; the engine shown here is main ffffffff`);
  assert.ok(!/still|holds|no longer|passes|fails/i.test(said.replace(/^Tested, each comparison apart: .*?; the engine/, "")), "no word on whether the result holds at the later revision");
  // The List finds a claim by a word of its title, a piece's ID or its name in words, and by its answers.
  const entries = listEntries(state).slice(1);
  const find = (words) => entries.filter((entry) => [entry.label, entry.id, entry.keywords].some((text) => text.toLowerCase().includes(words.toLowerCase()))).map((entry) => entry.id.replace("laws:claim/", "")).sort();
  assert.equal(entries.length, claimsRaw.claims.length, "every claim is in the List once read");
  assert.deepEqual(find("failed numerically"), claimsRaw.claims.filter((claim) => claim.numerical === "failed").map((claim) => claim.id).sort());
  assert.deepEqual(find("biology disagrees"), claimsRaw.claims.filter((claim) => claim.biology.status === "disagrees").map((claim) => claim.id).sort());
  assert.deepEqual(find("moving slot division"), claimsRaw.claims.filter((claim) => claim.about.includes("cells.operator.moving_slot_division@1")).map((claim) => claim.id).sort());
  assert.deepEqual(find("cells.operator.moving_slot_division@1"), find("moving slot division"));
  const word = claimsRaw.claims[0].title.split(" ").find((one) => one.length > 6);
  assert.ok(find(word).includes(claimsRaw.claims[0].id), `${word}: a word of its title`);
});

// ------------------------------------------------------------ how a piece stands: one resolver, held by fixtures

// The standing file's shape (cells.standing_manifest@1, as the engine writes it beside the manifest), with words and meanings
// invented for these rows: never the engine's own records.
const SOURCE = "docs/FIXTURE.md#a-heading";
const VOCABULARY = { qualified: "a fixture's meaning of qualified", judged_negative: "a fixture's meaning of judged_negative", established: "a fixture's meaning of established" };
const standingFile = ({ pieces = {}, models = {}, revision = manifest.revision, dirty = false } = {}) => ({ format: "cells.standing_manifest@1", revision, dirty, origin: "git checkout", status_vocabulary: VOCABULARY, pieces, models });

/** The list with one piece's declared status, and the standing file (or none), as tools/extract_laws.py carries them. */
function standingList(id, status, file) {
  const list = structuredClone(raw);
  const piece = list.pieces.find((item) => item.declared?.id === id);
  if (piece) Object.assign(piece.declared, { status: status?.[0] ?? null, status_source: status?.[1] ?? null });
  if (file) list.standing = file;
  else delete list.standing;
  return new Library(list);
}

test("how a piece or a model stands comes from one resolver, in the engine's words: absent, a level with no scope, a scoped result, records that differ, a word with no meaning, a revision apart", async () => {
  const { describe, sections } = await import("../src/lenses/laws_card.js");
  const { answersLine, testedLine } = await import("../src/lenses/laws_claims.js");
  const { sourceLink, sourceParts, signWords } = await import("../src/lenses/laws_standing.js");
  const id = "cells.kind.patch_damage@1";
  const rev = manifest.revision, at = rev.slice(0, 8), other = "a".repeat(40);
  const map = { source_base_url: `https://github.com/Eidosoma/Cells/blob/${rev}/` };
  const scoped = { status: "qualified", status_source: SOURCE, scope: "a fixture's scope" };
  const records = [
    { status: "qualified", status_source: "docs/FIXTURE.md#one", scope: "the first protocol's scope" },
    { status: "judged_negative", status_source: "docs/FIXTURE.md#two", scope: "the second protocol's scope" },
    { status: "judged_negative", status_source: "docs/FIXTURE.md#three", scope: "the third protocol's scope" },
  ];
  const link = (source, revision = rev) => `https://github.com/Eidosoma/Cells/blob/${revision}/${source}`;
  // A real-shaped entry, as the engine's file writes them: a scope that begins with the level, names Lean and ends in a stop,
  // and a source with a long heading's anchor.
  const LONG = "docs/DECISIONS.md#d463-a-decision-whose-heading-runs-on-for-many-words-as-the-engines-do-at-twenty-ac6c5a0";
  const real = { status: "qualified", status_source: LONG, scope: "Qualified on CPU by a fixture's registered protocol within its scope, beside the Lean project's bound; a failed earlier run stays on record." };
  const cases = [
    { name: "a status absent", library: standingList(id, null, null), status: NOT_STATED },
    { name: "a level the declarations state, the standing file absent", library: standingList(id, ["established", SOURCE], null), status: "established; its scope is not given: the standing file is absent", summary: ["established", "Its scope is not given", "established: the standing file is absent, so no meaning is given", link(SOURCE), "FIXTURE.md, a heading"] },
    { name: "a level the declarations state, the piece absent from the standing file", library: standingList(id, ["established", SOURCE], standingFile()), status: "established; its scope is not given: the standing file has no entry for it", summary: ["established", "Its scope is not given", `established, in the standing file's words: ${VOCABULARY.established}`, link(SOURCE), "FIXTURE.md, a heading"], file: `at ${at}, the revision of the declarations shown` },
    { name: "a level with no source", library: standingList(id, null, standingFile({ pieces: { [id]: { status: "qualified", scope: "a scope" } } })), status: /^not shown: .*never shown without its source$/ },
    { name: "a scoped result with its source", library: standingList(id, ["qualified", SOURCE], standingFile({ pieces: { [id]: scoped } })), status: "qualified", summary: ["qualified", "Scope, in the engine's words: a fixture's scope", `qualified, in the standing file's words: ${VOCABULARY.qualified}`, link(SOURCE), "FIXTURE.md, a heading"] },
    { name: "records that differ, each apart", library: standingList(id, ["qualified", SOURCE], standingFile({ pieces: { [id]: { ...scoped, records } } })), status: "qualified", records },
    { name: "a word the vocabulary does not hold", library: standingList(id, null, standingFile({ pieces: { [id]: { ...scoped, status: "provisional" } } })), status: "provisional", summary: ["provisional", "Scope, in the engine's words: a fixture's scope", "provisional: the file gives no meaning for this word", link(SOURCE), "FIXTURE.md, a heading"] },
    { name: "a standing file from a tree with changes, at another revision", library: standingList(id, null, standingFile({ revision: other, dirty: true, pieces: { [id]: scoped } })), status: "qualified", summary: ["qualified", "Scope, in the engine's words: a fixture's scope", `qualified, in the standing file's words: ${VOCABULARY.qualified}`, link(SOURCE, other), "FIXTURE.md, a heading"], file: `at aaaaaaaa, from a tree with changes; the declarations shown are at ${at}` },
    { name: "a real-shaped scope that begins with the level, names Lean and ends in a stop, its source a long anchor", library: standingList(id, ["qualified", LONG], standingFile({ pieces: { [id]: real } })), status: "qualified", summary: ["qualified", `Scope, in the engine's words: ${real.scope}`, `qualified, in the standing file's words: ${VOCABULARY.qualified}`, link(LONG), "DECISIONS.md, D463"] },
  ];
  const fromIndex = [...claimsRaw.claims.map((claim) => claim.title), "Lean proof:", "Numerical check", "lean/claims.json", PROOFS_TITLE];
  for (const one of cases) {
    const piece = one.library.pieces.find((item) => item.declared?.id === id);
    const card = describe(one.library, `laws:${piece.id}`, { map, claims: ready() });
    const facts = new Map(card.facts);
    if (one.status instanceof RegExp) assert.match(facts.get("Status"), one.status, one.name);
    else assert.equal(facts.get("Status"), one.status, `${one.name}: the engine's word by itself, or why its scope is not given`);
    if (one.file) assert.equal(facts.get("The standing file"), one.file, one.name);
    assert.equal(card.status, null, `${one.name}: never a chip`);
    // The engine's summary first after the facts: its word, its scope in the engine's words, unaltered, its meaning, and its
    // record as a short link whose address alone holds the anchor.
    const own = card.sections?.find((item) => item.title === "How it stands, in the engine's words");
    if (one.summary) assert.deepEqual([own.items[0].label, own.items[0].detail, own.items[0].lines[0], own.items[0].links[0]?.url, own.items[0].links[0]?.text], one.summary, one.name);
    else if (!one.records) assert.equal(own, undefined, one.name);
    if (own) assert.equal(card.sections[0], own, `${one.name}: first after the facts`);
    // No word of the view's joins the level to its scope, and no stop is doubled, whatever the scope ends in.
    const said = JSON.stringify(card);
    assert.ok(!/\.\.(?!\.)/.test(said.replace(/\.\.\.|…/g, "")), `${one.name}: a doubled stop`);
    assert.ok(!/\b(within|qualified|established) (Qualified|Landed|Established)\b/.test(said), `${one.name}: the level doubled`);
    // Nothing of the Lean index among the facts, though the engine's own words may name Lean.
    assert.ok(!card.facts.some(([label, value]) => fromIndex.some((words) => `${label} ${value}`.includes(words))), one.name);
    // The List: no level word in a row; a sign whose words set the word, the scope and the record apart; the note on the sign.
    const standing = standingOf(id, one.library);
    const section = sections(one.library).find((item) => item.entities.some((entity) => entity.id === `laws:${piece.id}`));
    const row = section.entities.find((entity) => entity.id === `laws:${piece.id}`);
    assert.equal(row.label, piece.id, one.name);
    assert.equal(row.sign?.title || null, standing.stated ? signWords(standing) : null, one.name);
    if (standing.stated) assert.ok(row.sign.title.includes(standing.summary.scope ? `Scope, in the engine's words: ${standing.summary.scope}` : "Its scope is not given") && row.sign.title.includes(`Its record: ${standing.summary.source.short}`), one.name);
    assert.equal(Boolean(section.note), standing.stated, one.name);
    const part = card.sections?.find((item) => item.title === "Its records, as the standing file gives them");
    if (one.records) {
      // Each record apart, in the file's order, with its own word, scope, meaning and record; a judged_negative as plain as a qualified.
      assert.deepEqual(part.items.map((item) => [item.label, item.detail, item.lines[0], item.links[0]?.url]), one.records.map((record) => [record.status, `Scope, in the engine's words: ${record.scope}`, `${record.status}, in the standing file's words: ${VOCABULARY[record.status]}`, link(record.status_source)]), one.name);
      assert.equal(new Set(part.items.map((item) => JSON.stringify(Object.keys(item).sort()))).size, 1, "every record in one form, none louder than another");
      assert.match(part.note, /No verdict is made of them/);
      assert.match(own.note, /The engine's own summary of the 3 records below/);
    } else assert.equal(part, undefined, one.name);
  }
  assert.equal(sourceLink(map, SOURCE, rev), `https://github.com/Eidosoma/Cells/blob/${rev}/${SOURCE}`, "a path and its heading's anchor, at the full hash");
  // A link's words: a decision by its number; a heading by its words, whole up to nine, and without the section number an
  // anchor has lost the dots of ("1.2" is "12" in it, and read as a count it would mislead); a file in a folder by its own name
  // (the four older mitochondria laws' first record cites a history file's "Runs" since D528, where it cited the roadmap's 2.2).
  assert.deepEqual(
    ["docs/DECISIONS.md#d463-rotary-load-v3-fr-61-fr-62-passed", "docs/history/PROGRESS_2026-11-08_TO_2026-11-25.md#runs", "docs/CORE_LAWS_ROADMAP.md#12-status-at-a-glance", "docs/PLAN.md#2026", "docs/PLAN.md#a-b-c-d-e-f-g-h-i-j-k", "docs/PLAN.md"].map((source) => sourceParts(source).short),
    ["DECISIONS.md, D463", "PROGRESS_2026-11-08_TO_2026-11-25.md, runs", "CORE_LAWS_ROADMAP.md, status at a glance", "PLAN.md, 2026", "PLAN.md, a b c d e f g h i …", "PLAN.md"],
  );
  // A model's standing, from the standing file's models, by the same resolver: its card, a piece's line of its models, and the List.
  const model = "cells.model.resolved_pump_composite@1";
  const withModel = standingList(id, null, standingFile({ models: { [model]: { ...scoped, records: records.slice(0, 2) } } }));
  const modelCard = describe(withModel, `laws:${model}`, { map });
  assert.equal(new Map(modelCard.facts).get("Status"), "qualified");
  assert.deepEqual(modelCard.sections.map((section) => [section.title, section.items.length]), [["How it stands, in the engine's words", 1], ["Its records, as the standing file gives them", 2]]);
  const hosted = withModel.pieces.find((piece) => piece.declared?.models?.includes(model));
  assert.match(new Map(describe(withModel, `laws:${hosted.id}`).facts).get("Models"), new RegExp(`${model.replace(/[.@]/g, "\\$&")} \\(its standing is on its card\\)`));
  const models = sections(withModel).find((item) => item.label === "Models");
  assert.ok(models.note && models.entities.find((entity) => entity.id === `laws:${model}`).sign, "the List's model has its sign and note");
  assert.equal(new Map(describe(standingList(id, null, null), `laws:${model}`).facts).get("Status"), NOT_STATED, "a model with no entry: not stated");
  // Only the engine's IDs, as the declarations write them: no other name, however like one, has a standing.
  for (const name of ["patch_damage@1", "cells.patch_damage@1", "patch damage", "cells.kind.patch_damage@2", "cells.machine.flagellar_motor@1"]) assert.equal(standingOf(name, cases[4].library), null, name);
  // The standing file's own rules: its format and major, its revision, its maps, and IDs the declarations list where it names them.
  const names = { pieces: new Set(manifest.pieces.map((piece) => piece.id)), models: new Set(manifest.models.map((one) => one.id)) };
  assert.deepEqual(standingProblems(standingFile({ pieces: { [id]: scoped }, models: { [model]: scoped } }), names), []);
  assert.ok(standingProblems({ ...standingFile(), format: "cells.standing_manifest@2" }).some((problem) => /not cells\.standing_manifest@1/.test(problem)), "another major");
  assert.ok(standingProblems({ ...standingFile(), revision: "<40-char git sha>" }).some((problem) => /not a full Git revision/.test(problem)), "a revision that is not whole");
  assert.ok(standingProblems(standingFile({ models: { [id]: scoped } }), names).some((problem) => /do not list there/.test(problem)), "a piece named among the models");
  // And beside it, kept apart: a failed numerical comparison, open biology with evidence, and a newer revision than a comparison's.
  const failed = claimsRaw.claims.find((claim) => claim.numerical === "failed");
  assert.match(answersLine(failed), / · Numerical check: failed · /);
  const openWith = claimsRaw.claims.find((claim) => claim.biology.status === "open" && claim.biology.evidence.length);
  assert.match(answersLine(openWith), new RegExp(`Biology: open; ${openWith.biology.evidence.length} pieces? of evidence recorded$`));
  assert.match(testedLine(failed, { revision: "f".repeat(40), short: "ffffffff" }), /; the engine shown here is main ffffffff$/);
});

test("the round trip: a record that gains a judged_negative, made again through the tool, shows on the card and in the List; put back, it is gone everywhere", async () => {
  const { describe, sections } = await import("../src/lenses/laws_card.js");
  mkdirSync(path.join(ROOT, "out"), { recursive: true });
  const scratch = mkdtempSync(path.join(ROOT, "out", "laws-standing-"));
  const id = manifest.pieces.find((piece) => piece.piece === "kind").id;
  const views = (list) => {
    const library = new Library(list);
    const card = describe(library, `laws:${id}`);
    const row = sections(library).flatMap((section) => section.entities).find((entity) => entity.id === `laws:${id}`);
    return { status: new Map(card.facts).get("Status"), records: (card.sections.find((section) => section.title === "Its records, as the standing file gives them")?.items || []).map((item) => item.label), row: row.sign?.title || null, keywords: row.keywords };
  };
  const make = (file) => {
    writeFileSync(path.join(scratch, "standing.json"), JSON.stringify(file));
    const made = tool(["--standing", path.join(scratch, "standing.json"), "--out", "-"]);
    assert.equal(made.status, 0, made.stderr);
    return views(JSON.parse(made.stdout));
  };
  try {
    const committed = views(JSON.parse(readFileSync(path.join(ROOT, "data", "laws", "pieces.json"), "utf8")));
    const entry = { status: "qualified", status_source: SOURCE, scope: "a fixture's scope", records: [{ status: "qualified", status_source: "docs/FIXTURE.md#one", scope: "the first protocol's scope" }] };
    const before = make(standingFile({ pieces: { [id]: entry } }));
    assert.deepEqual(before.records, ["qualified"]);
    // The fixture record gains a judged_negative: made again, the card and the List both show it.
    const after = make(standingFile({ pieces: { [id]: { ...entry, records: [...entry.records, { status: "judged_negative", status_source: "docs/FIXTURE.md#two", scope: "the second protocol's scope" }] } } }));
    assert.deepEqual(after.records, ["qualified", "judged_negative"]);
    assert.ok(after.row.startsWith(`${after.status} · Scope, in the engine's words: a fixture's scope`) && after.status === "qualified", "the List's sign says what the card says");
    assert.ok(after.keywords.includes("qualified"));
    // Put back: the fixture as it was, then the committed inputs: the change is gone everywhere, as it was before.
    assert.deepEqual(make(standingFile({ pieces: { [id]: entry } })), before);
    const back = tool(["--out", "-"]);
    assert.equal(back.status, 0, back.stderr);
    assert.equal(back.stdout, readFileSync(path.join(ROOT, "data", "laws", "pieces.json"), "utf8"), "the committed list again");
    assert.deepEqual(views(JSON.parse(back.stdout)), committed);
    // The tool refuses a standing file that names what the declarations do not list, or one of another major.
    for (const [file, says] of [[standingFile({ pieces: { "cells.machine.flagellar_motor@1": entry } }), /does not declare/], [{ ...standingFile(), format: "cells.standing_manifest@2" }, /not cells\.standing_manifest@1/], [standingFile({ dirty: true }), /not clean/]]) {
      writeFileSync(path.join(scratch, "standing.json"), JSON.stringify(file));
      const refused = tool(["--standing", path.join(scratch, "standing.json"), "--out", "-"]);
      assert.equal(refused.status, 2, String(says));
      assert.match(refused.stderr, says);
    }
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
});

// ------------------------------------------------------------ the engine's pages, by the format page's rule

test("each piece's and model's page is found by the format page's rule at the manifest's revision: a page there, no page yet, a piece outside the cells package", async (t) => {
  const { describe } = await import("../src/lenses/laws_card.js");
  if (spawnSync("git", ["-C", ROOT, "cat-file", "-e", `${manifest.revision}^{commit}`]).status !== 0) return t.skip(`the manifest's revision ${manifest.revision.slice(0, 8)} is not in this checkout: its pages cannot be read`);
  // The rule (docs/library/DECLARATIONS_FORMAT.md, "The ID rule" and "Pages: doc"): namespace.name@major -> docs/library/<namespace>/<section>/<name>@<major>.md.
  const section = { law: "laws", kind: "kinds", operator: "operators" };
  const pathOf = (id, part) => `docs/library/${id.split(".")[0]}/${part}/${id.slice(id.indexOf(".") + 1)}.md`;
  const listed = new Set(spawnSync("git", ["-C", ROOT, "ls-tree", "-r", "--full-tree", "--name-only", manifest.revision, "--", "docs/library/"], { encoding: "utf8" }).stdout.split("\n").filter(Boolean));
  const expected = manifest.pieces.filter((piece) => piece.module_path && listed.has(pathOf(piece.id, section[piece.piece]))).map((piece) => piece.id);
  const models = manifest.models.filter((model) => listed.has(pathOf(model.id, "models"))).map((model) => model.id);
  assert.deepEqual(raw.pieces.filter((piece) => piece.page).map((piece) => piece.declared.id).sort(), expected.sort(), "every piece whose page is there, and no other");
  assert.deepEqual(raw.models.filter((model) => model.page).map((model) => model.id).sort(), models.sort());
  assert.deepEqual([raw.stamp.pages.pieces, raw.stamp.pages.models, raw.stamp.pages.revision], [expected.length, models.length, manifest.revision], "the counts, and the revision the pages were read at");
  // Its one sentence as written on the page, read at that revision.
  for (const piece of raw.pieces.filter((item) => item.page)) {
    const text = spawnSync("git", ["-C", ROOT, "show", `${manifest.revision}:${piece.page.path}`], { encoding: "utf8" }).stdout;
    assert.equal(piece.page.sentence, /^\*\*In one sentence:\*\*\s*(.+?)\s*$/m.exec(text)?.[1] ?? null, piece.id);
  }
  // Three fixture cases, made through the tool: a page there, no page yet, and a piece outside the cells package (no page,
  // as the format says), though its ID's page is there.
  const there = manifest.pieces.find((piece) => expected.includes(piece.id));
  const none = manifest.pieces.find((piece) => piece.module_path && !expected.includes(piece.id));
  const outside = manifest.pieces.find((piece) => piece.id !== there.id && expected.includes(piece.id));
  mkdirSync(path.join(ROOT, "out"), { recursive: true });
  const scratch = mkdtempSync(path.join(ROOT, "out", "laws-pages-"));
  try {
    const fixture = structuredClone(manifest);
    Object.assign(fixture.pieces.find((piece) => piece.id === outside.id), { module_path: null, line: null });
    writeFileSync(path.join(scratch, "declarations.json"), JSON.stringify(fixture));
    const made = tool(["--manifest", path.join(scratch, "declarations.json"), "--out", "-"]);
    assert.equal(made.status, 0, made.stderr);
    const list = new Library(JSON.parse(made.stdout));
    const card = (id) => describe(list, `laws:${id}`, { map: { source_base_url: `https://github.com/Eidosoma/Cells/blob/${manifest.revision}/` } });
    const thereCard = card(there.id), page = list.pieces.find((piece) => piece.declared?.id === there.id).page;
    assert.equal(new Map(thereCard.facts).get("Page"), `${page.path.split("/").pop()}, in the engine's library at main ${manifest.revision.slice(0, 8)}`, "a page there: short words");
    assert.ok(thereCard.sources.some((source) => source.path === page.path && source.revision === manifest.revision), "linked at the manifest's revision");
    assert.equal(thereCard.note, page.sentence ? `In one sentence, from its page in the engine's library: ${page.sentence}` : undefined, "its one sentence, said to be the engine's");
    assert.equal(new Map(card(none.id).facts).get("Page"), "no page yet: the engine's pages are written in batches", "no page yet, not a fault");
    assert.equal(new Map(card(outside.id).facts).get("Page"), "none: a piece outside the cells package has no page");
    assert.ok(!list.pieces.find((piece) => piece.declared?.id === outside.id).page, "outside the cells package: no page, though its ID's file is there");
    // A checkout that does not hold the manifest's revision is refused: its pages could not be read at it.
    writeFileSync(path.join(scratch, "declarations.json"), JSON.stringify({ ...manifest, revision: "0".repeat(40) }));
    writeFileSync(path.join(scratch, "ids.json"), JSON.stringify({ ...JSON.parse(readFileSync(path.join(ROOT, "data", "engine", "viewer-ids.json"), "utf8")), revision: "0".repeat(40) }));
    const refused = tool(["--manifest", path.join(scratch, "declarations.json"), "--viewer-ids", path.join(scratch, "ids.json"), "--out", "-"]);
    assert.equal(refused.status, 2);
    assert.match(refused.stderr, /not in the checkout read/);
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
});
