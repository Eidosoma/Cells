// Checks that run without a browser: the scene is valid, the page builds, and the
// page asks for nothing the artifact frame would block.
//
//   npm test

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import os from "node:os";
import { buildPage, ROOT, THREE_CDN, threeBeside, DEFAULT_SCENE } from "../tools/lib/build_page.mjs";
import { validate, SceneModel } from "../src/scene/model.js";
import * as THREE from "../src/three.js";
import { UPPER } from "../src/lenses/protein_parts.js";
import { NM } from "../src/lenses/proteins_levels.js";
import { ProteinLens, inSpecies } from "../src/lenses/proteins.js";
import { ROOM, SHAPES_FORMAT, UnitShapes, WORN, layoutUnits } from "../src/lenses/protein_units.js";

const scene = JSON.parse(await readFile(DEFAULT_SCENE, "utf8"));
const overlay = JSON.parse(await readFile(path.join(ROOT, "data", "architecture", "overlay.json"), "utf8"));
const snapshot = JSON.parse(await readFile(path.join(ROOT, "data", "proteins", "inventory.snapshot.json"), "utf8"));
const atlasOverlay = JSON.parse(await readFile(path.join(ROOT, "data", "proteins", "overlay.json"), "utf8"));

test("the generated scene is structurally valid", () => {
  assert.deepEqual(validate(scene), []);
});

test("the extractor placed every engine file and raised no warning", async () => {
  assert.equal(scene.meta.counts.engine_files_placed, scene.meta.counts.engine_files);
  assert.deepEqual(scene.meta.warnings, []);
  // One part uses another where a file of the one imports a file of the other. A statement that takes only modules out
  // of a package is an import of those modules and not of the package's own file, which may be another part's (17
  // December 2026: the triangulated membrane model was drawn as using Vertex mechanics, the part that holds the file
  // of the package its own laws are in, and a hundred relations of the map were of that kind). A name that is not a
  // module, or a star, still counts the package. Planted: the rule not told which names are modules counts the
  // package every time, as it did.
  const imports = "import ast, json, pathlib, sys; sys.path.insert(0, sys.argv[1]); from lib import static_eval as s; d = json.load(sys.stdin); m = s.Module.__new__(s.Module); m.tree = ast.parse(d['source']); m.dotted = 'cells.models.x'; m.path = pathlib.Path('x.py'); print(json.dumps([sorted(m.imported_modules(set(d['modules']).__contains__)), sorted(m.imported_modules())]))";
  const read = spawnSync("python3", ["-c", imports, path.join(ROOT, "tools")], {
    input: JSON.stringify({
      source: "from cells.laws.mechanics import membrane_surface as ms\nfrom cells.laws.pumps import RATE, nak\nfrom cells.registry import *\nimport cells.execution.state\nfrom . import sibling\n",
      modules: ["cells.laws.mechanics", "cells.laws.mechanics.membrane_surface", "cells.laws.pumps", "cells.laws.pumps.nak", "cells.registry", "cells.execution.state", "cells.models", "cells.models.sibling"],
    }),
    encoding: "utf8",
  });
  assert.equal(read.status, 0, read.stderr);
  const [told, untold] = JSON.parse(read.stdout);
  assert.deepEqual(told, ["cells.execution.state", "cells.laws.mechanics.membrane_surface", "cells.laws.pumps", "cells.laws.pumps.RATE", "cells.laws.pumps.nak", "cells.models.sibling", "cells.registry", "cells.registry.*"]);
  assert.deepEqual(untold.filter((name) => !told.includes(name)), ["cells.laws.mechanics", "cells.models"], "planted: the packages the old rule counted");
  const usedBy = (id) => scene.relations.filter((relation) => relation.kind === "uses" && relation.from === id).map((relation) => relation.to);
  assert.ok(usedBy("models.membrane").includes("laws.membrane_surface"), "the membrane model uses the laws of the membrane's surface");
  assert.ok(!usedBy("models.membrane").includes("laws.mechanics"), "the membrane model is not drawn as using the vertex mechanics");
  // A feature that states a built status while every engine part named as implementing it is left out of the scene, or
  // none is named, is a warning, so a strict build refuses it (16 December 2026). Planted on the scene's own list of
  // what is left out: the fuel feature as it stood until then, and a feature of a registered pass that names no part.
  const code = "import json, sys; sys.path.insert(0, sys.argv[1]); import extract_architecture as x; d = json.load(sys.stdin); gone = set(d['gone']); print(json.dumps(x.built_without_engine(d['capabilities'], d['statuses'], gone.__contains__)))";
  const warned = (capabilities) => {
    const run = spawnSync("python3", ["-c", code, path.join(ROOT, "tools")], { input: JSON.stringify({ capabilities, statuses: overlay.statuses, gone: scene.left_out.map((item) => item.id) }), encoding: "utf8" });
    assert.equal(run.status, 0, run.stderr);
    return JSON.parse(run.stdout);
  };
  assert.deepEqual(warned(overlay.capabilities), []);
  const planted = overlay.capabilities.map((item) => (item.id === "cap.energy" ? { ...item, status: "routine", implemented_by: ["laws.energy"] } : item.id === "cap.membrane" ? { ...item, implemented_by: [] } : item));
  assert.deepEqual(warned(planted), [
    "cap.membrane: it states 'registered', but no engine part that implements it is in the scene (none is named)",
    "cap.energy: it states 'routine', but no engine part that implements it is in the scene (laws.energy)",
  ]);
  // A feature not built (planned) names no part and is not warned about.
  assert.deepEqual(warned(overlay.capabilities.filter((item) => item.id === "cap.nucleus")), []);
  // A feature that says "registered" with no scope line beside it is a warning too (16 December 2026, the refresh at
  // 7b27e564f): planted, ion channels with its line taken away, and a blank line on cell sheets; a feature implemented and
  // guarded needs none.
  const scoped = "import json, sys; sys.path.insert(0, sys.argv[1]); import extract_architecture as x; print(json.dumps(x.registered_without_scope(json.load(sys.stdin))))";
  const bare = (capabilities) => {
    const run = spawnSync("python3", ["-c", scoped, path.join(ROOT, "tools")], { input: JSON.stringify(capabilities), encoding: "utf8" });
    assert.equal(run.status, 0, run.stderr);
    return JSON.parse(run.stdout);
  };
  assert.deepEqual(bare(overlay.capabilities), []);
  const unscoped = overlay.capabilities.map((item) => {
    if (item.id === "cap.channels") return Object.fromEntries(Object.entries(item).filter(([key]) => key !== "status_scope"));
    return item.id === "cap.sheet" ? { ...item, status_scope: " " } : item;
  });
  assert.deepEqual(bare(unscoped), [
    "cap.channels: it states 'registered' with no scope line (status_scope) beside it",
    "cap.sheet: it states 'registered' with no scope line (status_scope) beside it",
  ]);
  const guarded = overlay.capabilities.filter((item) => item.status === "guarded");
  assert.ok(guarded.length > 0, "no feature is implemented and guarded, so the row above holds nothing");
  assert.deepEqual(bare(guarded), []);
  // The legend shows no word of the engine's standing vocabulary (its keys, in any case, as whole words) on an id or a
  // label, and a part's tie to the engine's piece (`engine_id`) names an ID its declarations list (17 December 2026). No
  // entry is let through. Planted: the legend's three old words put back ("Qualified or judged" with the id `qualified`,
  // "Established" with the id `established`, and the id `landed`), a label "Paused for now", the two-word key written with a
  // space ("Judged negative") and with an underscore (the id `judged_negative`), a tie to an ID the declarations lack, an
  // operator tied to another operator's ID, and the model's part tied to a major of the model the declarations lack (17
  // December 2026, the refresh at 7914b6608): eleven warnings.
  const guard = "import json, sys; sys.path.insert(0, sys.argv[1]); import extract_architecture as x; d = json.load(sys.stdin); v = json.load(open(x.STANDING_FILE))['status_vocabulary']; m = json.load(open(x.DECLARATIONS_FILE)); names = lambda items: {n for i in items for n in (i['id'], i['declared_id'])}; print(json.dumps(x.legend_engine_words(d['statuses'], v) + x.ties_not_declared(d, names(m['pieces']), names(m['models']))))";
  const refused = (shape) => {
    const run = spawnSync("python3", ["-c", guard, path.join(ROOT, "tools")], { input: JSON.stringify(shape), encoding: "utf8" });
    assert.equal(run.status, 0, run.stderr);
    return JSON.parse(run.stdout);
  };
  assert.deepEqual(refused(overlay), []);
  const items = overlay.operators.items;
  const faulty = {
    ...overlay,
    statuses: [
      ...overlay.statuses.map((status) => (status.id === "registered" ? { ...status, id: "qualified", label: "Qualified or judged" } : status.id === "routine" ? { ...status, id: "established", label: "Established" } : status.id === "guarded" ? { ...status, id: "landed" } : status)),
      { id: "held", label: "Paused for now", built: true, description: "planted" },
      { id: "negative", label: "Judged negative", built: true, description: "planted" },
      { id: "judged_negative", label: "Judged, and failed", built: true, description: "planted" },
    ],
    operators: { ...overlay.operators, items: {
      ...items,
      "cells.operator.liquid_routing@1": { ...items["cells.operator.liquid_routing@1"], engine_id: "cells.operator.liquid_routing@2" },
      "cells.operator.cell_growth@1": { ...items["cells.operator.cell_growth@1"], engine_id: "cells.operator.moving_slot_division@1" },
    } },
    components: overlay.components.map((item) => (item.id === "models.membrane" ? { ...item, engine_id: "cells.model.triangulated_membrane_mechanics@2" } : item)),
  };
  assert.deepEqual(refused(faulty), [
    "legend entry qualified: its id 'qualified' is the engine's word qualified, in the map's sense",
    "legend entry qualified: its label 'Qualified or judged' is the engine's word qualified, in the map's sense",
    "legend entry landed: its id 'landed' is the engine's word landed, in the map's sense",
    "legend entry established: its id 'established' is the engine's word established, in the map's sense",
    "legend entry established: its label 'Established' is the engine's word established, in the map's sense",
    "legend entry held: its label 'Paused for now' is the engine's word paused, in the map's sense",
    "legend entry negative: its label 'Judged negative' is the engine's word judged_negative, in the map's sense",
    "legend entry judged_negative: its id 'judged_negative' is the engine's word judged_negative, in the map's sense",
    "component models.membrane: tied to 'cells.model.triangulated_membrane_mechanics@2', which the engine's declarations do not list as a piece or a model",
    "operator cells.operator.liquid_routing@1: tied to 'cells.operator.liquid_routing@2', which the engine's declarations do not list as a piece or a model",
    "operator cells.operator.cell_growth@1: tied to 'cells.operator.moving_slot_division@1', which is another operator's ID",
  ]);
  // The ties are written by hand on the parts that are exactly one piece or model the engine's record states, and on no
  // other: four operators, and since the refresh at 7914b6608 (D526) one model, the triangulated membrane model, the first
  // part tied to a model (the standing file holds models apart, under `models`); since the refresh at 98439e4b9 (D529) a
  // fifth operator, the volume-surface exchange, which the record states as landed since D541 (development before); since the
  // refresh at a50fe0086 (D549) a second model, the coupled membrane and transport model, which the record states as landed since
  // D559 (development before); since the refresh at 3073b34e3 a sixth operator, the shared-inventory reactions, which the record
  // came to state with D559.
  const tied = [...overlay.components, ...Object.entries(items).map(([id, item]) => ({ id: `op.${id}`, ...item })), ...overlay.capabilities].filter((item) => item.engine_id).map((item) => [item.id, item.engine_id]);
  assert.deepEqual(tied, [
    ["models.membrane", "cells.model.triangulated_membrane_mechanics@1"],
    ["models.coupled_membrane", "cells.model.coupled_membrane_transport@1"],
    ...["local_species_reactions", "liquid_routing", "continuum_field_exchange", "cell_growth", "moving_slot_division", "volume_surface_exchange"].map((name) => [`op.cells.operator.${name}@1`, `cells.operator.${name}@1`]),
  ]);
  // What a tied part's panel shows beside the map's reading (src/lenses/map_standing.js): the resolver's line, said of a
  // piece or of a model as the declarations list the ID, with the record's link and a door to its card in the Laws library.
  // The model's standing is read from the standing file's `models` and nowhere else. Planted: its entry moved under
  // `pieces` (not stated, still said of a model, with no link); the model taken out of the list, and a page with no Laws
  // library (each said as not shown here, of a piece, with no door).
  const { standingBeside } = await import("../src/lenses/map_standing.js");
  const laws = JSON.parse(await readFile(path.join(ROOT, "data", "laws", "pieces.json"), "utf8"));
  const part = scene.entities.find((entity) => entity.id === "models.membrane");
  const model = "cells.model.triangulated_membrane_mechanics@1";
  const beside = (list) => standingBeside(part, list ? { ...scene, laws: list } : scene);
  const shown = beside(laws);
  assert.equal(shown.section.items[0].label, "The model this part is");
  assert.match(shown.section.note, /^The engine's own standing record for the one model this part is/);
  // Since the refresh at d2118347b (D541) the model is landed and its record is D534's heading, with D526's, development, kept as
  // the second; at 0abc6e761 (D533) it was development, its record D526's heading.
  assert.equal(shown.section.items[0].lines[0], `${model} · landed · Scope, in the engine's words: ${laws.standing.models[model].scope} · Its record: DECISIONS.md, D534 · The engine's standing file gives two records for it, each apart on its card in the Laws library`);
  assert.deepEqual(shown.section.items[0].links.map((link) => link.text), ["DECISIONS.md, D534"]);
  assert.deepEqual(shown.doors, [{ label: `Explore ${model} in the Laws atlas`, lens: "laws", value: `laws:${model}` }]);
  // The second model's record says landed, in two records, since D559 (at a50fe0086 it said development, and the part's words gave
  // that and D549's audit apart): the panel gives it as the standing file does, and the part's words say it once, with no registered
  // comparison and no word of development left. Planted: the older words, and a comparison claimed.
  const coupled = scene.entities.find((entity) => entity.id === "models.coupled_membrane"), second = "cells.model.coupled_membrane_transport@1";
  assert.match(standingBeside(coupled, { ...scene, laws }).section.items[0].lines[0], /^cells\.model\.coupled_membrane_transport@1 · landed · Scope, in the engine's words: .+landed on main with independent non-builder audits.+and pre-registered biological comparisons\. · Its record: DECISIONS\.md, D554 · The engine's standing file gives two records for it, each apart on its card in the Laws library/);
  assert.deepEqual([laws.standing.models[second].status, ...laws.standing.models[second].records.map((record) => record.status)], ["landed", "landed", "landed"]);
  const once = (plain) => /Implemented and guarded: no registered protocol has passed or judged it\. The engine's standing record states it as landed, on CPU, in two records, each landed \(D549, D554\), after independent audits and full gates of the engine's source, with no pre-registered biological comparison\.$/.test(plain) && plain.split("standing record").length === 2 && !/development/.test(plain);
  assert.ok(once(coupled.plain), coupled.plain);
  for (const [from, to] of [["states it as landed, on CPU,", "states it as development"], ["with no pre-registered biological comparison.", "with a pre-registered biological comparison."]]) assert.ok(coupled.plain.includes(from) && !once(coupled.plain.replace(from, to)), from);
  // Cell growth and the division into slots run on a GPU since D561, under one condition; the record's scope, written before it, says
  // CPU. Each part's words give the condition and the decision, and say that the record is the older. Planted: the condition gone,
  // the record's age unsaid, and the decision not among its sources.
  const onGpu = (entity) => /On 25 December 2026 \(D561\) it came to run on a GPU [^.]*, only when XLA's deterministic flag is unambiguously set, and refused there without it/.test(entity.plain) && /The (engine's )?standing record, shown apart below, was written before D561/.test(entity.plain) && entity.sources.some((source) => source.path === "docs/DECISIONS.md" && source.where.startsWith("D561:"));
  for (const id of ["cell_growth", "moving_slot_division"]) {
    const entity = scene.entities.find((item) => item.id === `op.cells.operator.${id}@1`);
    assert.ok(onGpu(entity), id);
    assert.match(laws.standing.pieces[`cells.operator.${id}@1`].scope, /^Landed on CPU /, `${id}: the record's scope is as its words say`);
    for (const change of [(copy) => { copy.plain = copy.plain.replace(/, only when XLA's deterministic flag is unambiguously set, and refused there without it/, ""); }, (copy) => { copy.plain = copy.plain.replace("was written before D561", "agrees"); }, (copy) => { copy.sources = copy.sources.filter((source) => !source.where?.startsWith("D561:")); }]) {
      const copy = structuredClone(entity); change(copy);
      assert.ok(!onGpu(copy), `${id}: ${change}`);
    }
  }
  const operator = standingBeside(scene.entities.find((entity) => entity.id === "op.cells.operator.cell_growth@1"), { ...scene, laws });
  assert.equal(operator.section.items[0].label, "The piece this part is", "an operator stays a piece");
  const { [model]: entry, ...others } = laws.standing.models;
  const misfiled = beside({ ...laws, standing: { ...laws.standing, models: others, pieces: { ...laws.standing.pieces, [model]: entry } } });
  assert.equal(misfiled.section.items[0].label, "The model this part is");
  assert.equal(misfiled.section.items[0].lines[0], `${model} · not stated: the engine's declarations give no level for it`);
  assert.deepEqual(misfiled.section.items[0].links, []);
  for (const planted of [beside({ ...laws, models: laws.models.filter((item) => item.id !== model) }), beside(null)]) {
    assert.equal(planted.section.items[0].label, "The piece this part is");
    assert.equal(planted.section.items[0].lines[0], `${model} · how it stands is not said here: this page carries no Laws library that lists it`);
    assert.deepEqual(planted.doors, []);
  }
});

test("a source links to the engine at the revision the map was read at, and to the viewer's own files on its branch", () => {
  // Files move on main (D188), and a published page must keep pointing at what it cited: so no link goes to a branch's tip
  // of the engine. The scene states its revision in short; the link carries the whole of it.
  assert.match(scene.meta.source_base_url, /\/blob\/[0-9a-f]{40}\/$/, "the engine's link base is not at a revision");
  assert.ok(scene.meta.source_base_url.includes(`/blob/${scene.meta.revision}`), "the link's revision is not the one the map states");
  assert.match(scene.meta.own_source_base_url, /\/blob\/visualizer\/$/, "the viewer's own link base is not its branch");
  const model = new SceneModel(scene);
  assert.equal(model.sourceUrl({ path: "docs/DECISIONS.md" }), scene.meta.source_base_url + "docs/DECISIONS.md");
  assert.equal(model.sourceUrl({ path: "visualizer/docs/MOUSE.md" }), scene.meta.own_source_base_url + "visualizer/docs/MOUSE.md");
  // An older scene, which gives one base only, links as it always did.
  const older = new SceneModel({ ...scene, meta: { ...scene.meta, own_source_base_url: undefined } });
  assert.equal(older.sourceUrl({ path: "visualizer/docs/MOUSE.md" }), scene.meta.source_base_url + "visualizer/docs/MOUSE.md");
});

test("the Lean proofs part's counts are those of the Lean project's own index at the scene's revision", (t) => {
  const facts = Object.fromEntries(scene.entities.find((entity) => entity.id === "val.lean_proofs").facts);
  const revision = scene.meta.source_base_url.match(/\/blob\/([0-9a-f]{40})\/$/)[1];
  const shown = spawnSync("git", ["-C", ROOT, "show", `${revision}:lean/claims.json`], { encoding: "utf8", maxBuffer: 1 << 26 });
  if (shown.status !== 0) return t.skip("the scene's revision is not here to ask");
  const claims = JSON.parse(shown.stdout).claims;
  const tally = (key, named) => {
    const counts = new Map();
    for (const claim of claims) counts.set(claim[key].status, (counts.get(claim[key].status) || 0) + 1);
    return [...named, ...[...counts.keys()].filter((status) => !named.includes(status)).sort()].map((status) => `${(counts.get(status) || 0).toLocaleString("en-US")} ${status}`).join(", ");
  };
  assert.equal(facts["Read by this map"], `lean/claims.json, its index, at ${revision.slice(0, 8)}`);
  assert.equal(facts["Claims"], claims.length.toLocaleString("en-US"));
  assert.equal(facts["In Lean"], tally("formal", ["proved", "open"]));
  assert.equal(facts["Numerical checks against the engine"], tally("numerical", ["checked", "failed", "open"]));
  assert.equal(facts["Numerical checks that failed"], claims.filter((claim) => claim.numerical.status === "failed").map((claim) => claim.title).join("; ") || undefined);
});

test("a cited source that is the viewer's own is a file of this folder", () => {
  // The extractor takes such a source on this folder's word (it reaches main with the branch's next merge):
  // a note that is cited and was never committed fails here, in a fresh checkout.
  const own = new Set(scene.entities.flatMap((entity) => entity.sources || []).map((source) => source.path).filter((file) => file.startsWith("visualizer/")));
  assert.ok(own.size > 0);
  for (const file of own) assert.ok(existsSync(path.join(ROOT, file.slice("visualizer/".length))), `${file} is cited and is not in this folder`);
});

test("every status claim beyond routine use carries a source", () => {
  for (const entity of scene.entities) {
    if (!entity.status || entity.kind === "scale") continue;
    const catchAll = /^Other /.test(entity.label) || entity.plain?.includes("not grouped elsewhere");
    if (!catchAll && entity.status !== "routine") {
      assert.ok(entity.sources?.length, `${entity.id} (${entity.status}) has no source`);
    }
  }
});

test("each capability is drawn: it names a part of the cell and how it is represented", () => {
  const representations = new Set(overlay.representations.map((item) => item.id));
  for (const capability of scene.entities.filter((entity) => entity.kind === "capability")) {
    assert.ok(capability.part, `${capability.id} has no part`);
    assert.ok(representations.has(capability.representation), `${capability.id}: representation ${capability.representation}`);
  }
});

// Cell growth and the ion-driven rotors (16 December 2026, docs/CELL_STRUCTURES.md): what each part of the map says of its status, at
// what scope, on what record, and, for the rotors, what the law is not. The problems found in one entity; none when all is well.
const DECIDED = (id) => (source) => source.path === "docs/DECISIONS.md" && source.where.startsWith(`${id}:`);
function saysOfItself(entity) {
  const problems = [], plain = entity?.plain || "", first = plain.split(". ")[0];
  const cites = (test_, what) => (entity?.sources || []).some(test_) || problems.push(`cites no ${what}`);
  if (entity?.id === "cap.growth") {
    if (entity.status !== "guarded" || entity.representation !== "prescribed" || entity.as_of !== "2026-12-16") problems.push(`status ${entity.status}, ${entity.representation}, ${entity.as_of}`);
    if (entity.status_scope) problems.push("a scope for a status no protocol gave");
    for (const id of ["D503", "D509", "D513"]) cites(DECIDED(id), id);
    cites((source) => source.path === "docs/library/cells/operators/operator.cell_growth@1.md", "page of the growth operator");
    if (!/What is prescribed is the rate of growth/.test(plain) || !/the rule that sets off a split/.test(plain)) problems.push("does not say what is prescribed");
    if (!/Implemented and guarded; no registered protocol has passed or judged it\./.test(plain)) problems.push("does not say that no registered protocol has passed or judged it");
    if (!/it is not mitosis/.test(plain)) problems.push("does not say that a split is not mitosis");
  } else if (entity?.id === "cap.rotors") {
    if (entity.status !== "registered" || entity.representation !== "modelled" || entity.as_of !== "2026-12-02") problems.push(`status ${entity.status}, ${entity.representation}, ${entity.as_of}`);
    if (!/^one registered protocol, for the step law: a generic rotor, on CPU$/.test(entity.status_scope || "")) problems.push(`its status's scope is ${JSON.stringify(entity.status_scope)}`);
    cites(DECIDED("D463"), "D463");
    for (const id of ["D481", "D495", "D538", "D547", "D550"]) cites(DECIDED(id), id);
    cites((source) => source.path === "docs/library/cells/laws/cycle.ion_rotary_step@1.md", "page of the step law");
    // The first sentence says what it is and what it is not; the qualified part is said with its scope, the rest as landed.
    if (!/^A general law of a rotor in a membrane that ions turn as they cross it, with no real motor's numbers: Cells has no model of any organism's own flagellar motor, the flagellar motor that the engine declares is a general one that runs on such a law, and the ATP synthase that the engine declares is another piece, an aggregate cycle with no torque or angle of its own$/.test(first)) problems.push(`its first sentence: ${first}`);
    // The engine declares an ATP synthase (22 December 2026, D538) and a flagellar motor (23 December, D547): both halves are said of
    // each, what the motor takes from a named organism, and FR-13's own machines stay not built.
    if (!/The engine declares both as runnable machines, each landed and not qualified: that ATP synthase since 22 December 2026 \(D538\) and that flagellar motor since 23 December 2026 \(D547\), which takes from a named organism only its ion and the number of steps in a turn; the machines FR-13 plans, [^.]*, are not built\./.test(plain)) problems.push("it does not say both halves on the declared machines");
    // What runs on a GPU is said with its condition, and that no registered protocol covers it (D550).
    if (!/run on a GPU too, only when XLA's deterministic flag is set; no registered protocol covers that \(D550\)\./.test(plain)) problems.push("the GPU is said without its condition");
    if (!/Qualified within one registered protocol only: rotary-load-v3 passed on 2 December 2026 for the step law, for a generic rotor on CPU \(D463\), the third registration of its comparison, after two that failed/.test(plain)) problems.push("its pass is not said with its scope");
    if (!/Landed and guarded, not qualified: a second law, cells\.cycle\.ion_rotary_serial@1/.test(plain)) problems.push("the serial law is not said to be landed only");
    if (/models? (the|E\. coli's|its) flagellar motor|simulates|the engine's motor/i.test(plain)) problems.push("it reads as a model of a machine");
  } else problems.push(`no such part: ${entity?.id}`);
  return problems;
}

test("cell growth and the ion-driven rotors state their status with its scope and its record, and the rotors claim no machine", () => {
  const byId = (id) => scene.entities.find((entity) => entity.id === id);
  for (const id of ["cap.growth", "cap.rotors"]) {
    assert.deepEqual(saysOfItself(byId(id)), [], id);
    assert.equal(byId(id).kind, "capability");
    assert.ok(byId(id).sources.every((source) => !source.path.includes("lead-answers")), `${id}: the record, never a relayed answer`);
  }
  // The scene carries what the overlay says: since 16 December 2026 every feature that says "registered" has its scope
  // line, and nothing else is given one (growth, implemented and guarded, has none) but liquid routing, an operator whose
  // level the record gives within one comparison (17 December 2026, the engine's standing shown beside it), and the whole-number
  // populations, whose two registered comparisons the decisions give (22 December 2026; the standing record states no level for it).
  assert.deepEqual(scene.entities.filter((entity) => entity.status_scope).map((entity) => entity.id).sort(), [...scene.entities.filter((entity) => entity.kind === "capability" && entity.status === "registered").map((entity) => entity.id), "op.cells.operator.liquid_routing@1", "op.cells.operator.integer_unit_population@1"].sort());
  assert.ok(scene.entities.some((entity) => entity.id === "cap.sheet" && /negative/.test(entity.status_scope)), "the sheets' line carries E07-v1's negative result");
  // Planted: each fault is caught.
  const planted = (id, change) => saysOfItself(change(structuredClone(byId(id))));
  assert.ok(planted("cap.rotors", (entity) => (delete entity.status_scope, entity)).length, "a rotor of a registered pass with no scope beside its status");
  assert.ok(planted("cap.rotors", (entity) => ((entity.plain = entity.plain.replace(", and the ATP synthase that the engine declares is another piece, an aggregate cycle with no torque or angle of its own", "")), entity)).length, "a first sentence that leaves the synthase out");
  assert.ok(planted("cap.rotors", (entity) => ((entity.plain = entity.plain.replace(", the flagellar motor that the engine declares is a general one that runs on such a law", "")), entity)).length, "a first sentence that leaves the declared motor out");
  assert.ok(planted("cap.rotors", (entity) => ((entity.plain = entity.plain.replace("only when XLA's deterministic flag is set; no registered protocol covers that", "as on the CPU")), entity)).length, "a GPU with no condition");
  assert.ok(planted("cap.rotors", (entity) => ((entity.plain = entity.plain.replace("are not built. It is drawn", "are built. It is drawn")), entity)).length, "FR-13's machines said to be built");
  assert.ok(planted("cap.rotors", (entity) => ((entity.plain = `${entity.plain} Cells models E. coli's flagellar motor.`), entity)).length, "a sentence that reads as a machine");
  assert.ok(planted("cap.rotors", (entity) => ((entity.sources = entity.sources.filter((source) => !DECIDED("D463")(source))), entity)).length, "a pass with no decision behind it");
  assert.ok(planted("cap.growth", (entity) => ((entity.status = "registered"), entity)).length, "growth raised above its record");
  assert.ok(planted("cap.growth", (entity) => ((entity.plain = entity.plain.replace("it is not mitosis", "it is mitosis")), entity)).length, "a split said to be mitosis");
});

test("the scene and the protein snapshot hold no machine-specific paths", () => {
  for (const [name, data] of [["scene", scene], ["protein snapshot", snapshot]]) {
    assert.ok(!/\/home\/|\/mnt\/|\/Users\//.test(JSON.stringify(data)), `an absolute path leaked into the ${name}`);
  }
});

// ---------------------------------------------------------------- the protein atlas

const units = scene.entities.filter((entity) => entity.kind === "unit");

// What the overlays flag as left out of the picture for now (`left_out`): the inventory and the
// engine keep it, the scene does not draw it. The inventory's units that are left out, and the rest.
const leftOutUnits = snapshot.units.filter((unit) => atlasOverlay.units[unit.id]?.left_out);
const drawnUnits = snapshot.units.filter((unit) => !atlasOverlay.units[unit.id]?.left_out);
const leftOutCapabilities = overlay.capabilities.filter((capability) => capability.left_out);

test("the protein atlas matches the inventory it was made from, less what is left out of the picture", () => {
  const stated = snapshot.inventory.counts;
  assert.equal(snapshot.units.length, stated.functional_units);
  assert.equal(units.length, drawnUnits.length);
  assert.deepEqual(units.map((unit) => unit.id).sort(), drawnUnits.map((unit) => `unit.${unit.id}`).sort());
  assert.equal(scene.proteins.counts.units, drawnUnits.length, "the page counts the units it draws");
  assert.equal(scene.proteins.counts.inventory_units, stated.functional_units, "and still knows how many the inventory has");
  const byMapping = Object.fromEntries(scene.proteins.mappings.map((item) => [item.id, item.count]));
  for (const mapping of atlasOverlay.mappings) {
    const out = leftOutUnits.filter((unit) => unit.status === mapping.inventory).length;
    assert.equal(byMapping[mapping.id], stated.functional_units_by_status[mapping.inventory] - out, `units that are ${mapping.inventory}`);
  }
  // A record counts where a unit that is drawn has it.
  const drawn = new Set(drawnUnits.map((unit) => unit.id));
  const shown = snapshot.laws.filter((law) => [law.unit, ...(law.also_in || [])].some((unit) => drawn.has(unit)));
  const laws = scene.proteins.evidence.reduce((sum, item) => sum + item.count, 0);
  assert.equal(laws, shown.length, "every law record of a drawn unit has one kind of evidence");
  assert.equal(shown.length, stated.records - (snapshot.laws.length - shown.length));
  assert.equal(scene.proteins.counts.laws, stated.laws - snapshot.laws.filter((law) => !shown.includes(law) && (law.record_type || "law") === "law").length);
});

test("what an overlay leaves out of the picture is named once in the scene, and nothing else points at it", () => {
  const listed = scene.left_out;
  assert.ok(Array.isArray(listed), "the scene has no list of what is left out: rebuild it");
  // A species held back from the picture for now is named there too, and is nowhere else in the scene.
  const held = Object.keys(overlay.species_held || {});
  // A part whose files all stand in the map's legacy folder is left out by that rule, with its reason (the user, 17 November 2026).
  const legacyParts = listed.filter((item) => item.kind === "component");
  for (const item of legacyParts) {
    assert.ok(overlay.legacy && overlay.components.some((part) => part.id === item.id), `${item.id} is left out as legacy code, yet the map has no such part or no legacy rule`);
    assert.equal(item.reason, item.files ? overlay.legacy.reason : "its source was removed from the engine");
    assert.equal(item.since, overlay.legacy.since);
  }
  const expected = [...leftOutCapabilities.map((item) => item.id), ...leftOutUnits.map((unit) => `unit.${unit.id}`), ...held.map((id) => `species.${id}`), ...legacyParts.map((item) => item.id)];
  for (const id of held) {
    assert.ok(!scene.species.some((item) => item.id === id), `${id} is held back, yet the scene lists it as a species`);
    assert.ok(!scene.proteins.atlases.some((item) => item.id === id) && !scene.proteins.shelves.some((item) => item.id === id), `${id} is held back, yet the scene carries its atlas or its proteins`);
  }
  assert.deepEqual(listed.map((item) => item.id).sort(), [...expected].sort());
  const ids = new Set(scene.entities.map((entity) => entity.id));
  for (const item of listed) {
    assert.ok(!ids.has(item.id), `${item.id} is left out, yet it is a part of the scene`);
    assert.ok(!scene.relations.some((relation) => relation.from === item.id || relation.to === item.id), `${item.id} is left out, yet a link points at it`);
    assert.match(item.since, /^\d{4}-\d{2}-\d{2}$/);
    assert.ok(item.says?.trim() && item.reason?.trim() && item.label?.trim(), `${item.id} does not say what it is and why it is left out`);
    assert.ok(!("why" in item), "the overlay's own record of why stays in the overlay");
  }
  // A capability that is left out names its part of the cell, so the cell view does not draw it as scenery.
  for (const capability of leftOutCapabilities) assert.equal(listed.find((item) => item.id === capability.id).part, capability.part);
  // No species keeps a place for it in the scene, and no district, site or kind of evidence stays that only it held.
  for (const species of scene.species || []) for (const capability of leftOutCapabilities) assert.ok(!(capability.id in (species.cell.capabilities || {})), `${species.id} still names a place for ${capability.id}`);
  for (const district of scene.proteins.districts) assert.ok(units.some((unit) => unit.district === district.id) || !leftOutUnits.length, `the district ${district.id} holds no unit that is drawn`);
  for (const site of scene.proteins.sites) assert.ok(units.some((unit) => unit.site === site.id) || !leftOutUnits.length, `the site ${site.id} holds no unit that is drawn`);
  for (const item of scene.proteins.evidence) assert.ok(item.count > 0 || !leftOutUnits.length, `the evidence ${item.id} is of no record that is drawn`);
});

test("the page says once that a unit of the inventory is not drawn, and its numbers are of what is drawn", () => {
  const { proteins } = scene;
  const said = /The inventory has (\d+) units\. (\w+) of them, (.+), (?:is|are) left out of the picture for now: (.+?)\./;
  if (!leftOutUnits.length) {
    assert.ok(!/left out of the picture/.test(JSON.stringify(proteins)), "nothing is left out, yet the atlas says something is");
    return;
  }
  // The atlas's own summary, which the inventory's card shows, says it; each species' atlas says it under how it was made.
  const [, total, , named, reason] = said.exec(proteins.summary) || [];
  assert.equal(Number(total), snapshot.units.length, proteins.summary);
  for (const unit of leftOutUnits) {
    const flag = atlasOverlay.units[unit.id].left_out;
    assert.ok(named.includes(flag.says) && reason.includes(flag.reason), `the summary does not name ${unit.id} as its flag says it`);
  }
  for (const atlas of proteins.atlases) {
    assert.equal(atlas.counts.units, drawnUnits.length, `${atlas.id}: units counted`);
    const line = (atlas.method || []).at(-1) || "";
    assert.match(line, said, `${atlas.id} does not say that a unit is left out`);
    assert.ok(line.endsWith(`The ${drawnUnits.length} others are shown and counted here.`), line);
    if (atlas.findings) assert.equal(atlas.findings.reduce((sum, item) => sum + item.count, 0), drawnUnits.length, `${atlas.id}: one finding for each unit drawn`);
  }
});

test("while the protein cage is left out, nothing outside the Engine view names a cage but the sentence that says so", () => {
  const caged = (scene.left_out || []).filter((item) => /cage/i.test(`${item.says} ${item.label}`));
  if (!caged.length) return; // the cage is back in the picture
  const lensOf = new Map(scene.groups.map((group) => [group.id, group.lens]));
  const found = [];
  const walk = (node, where) => {
    if (typeof node === "string") {
      if (/\bcages?\b|capsid|\bmi3\b/i.test(node) && !/left out of the picture for now/.test(node)) found.push(`${where}: ${node.slice(0, 80)}`);
    } else if (Array.isArray(node)) node.forEach((item, index) => walk(item, `${where}[${index}]`));
    else if (node && typeof node === "object") for (const [key, value] of Object.entries(node)) walk(value, `${where}.${key}`);
  };
  for (const entity of scene.entities) if (lensOf.get(entity.group) !== "engine") walk(entity, entity.id);
  walk(scene.proteins, "proteins");
  walk(scene.species, "species");
  walk(scene.model_groups, "model_groups");
  walk(scene.representations, "representations");
  assert.deepEqual(found, []);
  // The engine keeps its assembly models on the map, and they say that the cage is not drawn elsewhere.
  for (const capability of leftOutCapabilities) {
    for (const target of capability.implemented_by || []) {
      const part = scene.entities.find((entity) => entity.id === target);
      assert.ok(part, `${target} is still on the Engine view`);
      if (capability.left_out.engine_note) assert.ok(part.plain.endsWith(capability.left_out.engine_note), `${target} does not say that ${capability.id} is left out`);
    }
  }
});

test("every law record of the inventory is still found in the engine", () => {
  const { found, records } = scene.proteins.stamp;
  assert.equal(found.missing || 0, 0);
  assert.equal(Object.values(found).reduce((sum, count) => sum + count, 0), records);
});

test("a protein unit states its mapping in the inventory's words, never as an engine status", () => {
  const mappings = new Set(scene.proteins.mappings.map((item) => item.id));
  const evidence = new Set(scene.proteins.evidence.map((item) => item.id));
  for (const unit of units) {
    assert.equal(unit.status, undefined, `${unit.id} must not carry an engine status`);
    assert.ok(mappings.has(unit.mapping), `${unit.id}: mapping ${unit.mapping}`);
    assert.ok(unit.evidence.length && unit.evidence.every((kind) => evidence.has(kind)), `${unit.id}: evidence ${unit.evidence}`);
    assert.ok(unit.plain && unit.short && unit.district && unit.site, `${unit.id} lacks a plain line, a short name, a district or a site`);
    assert.ok(unit.sources?.length, `${unit.id} has no source`);
  }
});

test("a generic law is drawn as a plain stand-in, with no subunits", () => {
  for (const unit of units) {
    const form = unit.form;
    if (unit.mapping === "generic") {
      assert.equal(form.style, "plain", `${unit.id} is generic but drawn as ${form.style}`);
      for (const key of ["subunits", "repeats", "trimers", "aux"]) assert.equal(form[key], undefined, `${unit.id} is generic but draws ${key}`);
    } else {
      assert.equal(form.style, unit.mapping === "assigned" ? "solid" : "glass", `${unit.id}: ${unit.mapping} drawn as ${form.style}`);
    }
  }
});

// ---------------------------------------------------------------- the units' picture (src/lenses/protein_units.js)

const unitShapes = JSON.parse(await readFile(path.join(ROOT, "data", "proteins", "shapes", "units.json"), "utf8"));
const wornBy = new UnitShapes({ ...scene, catalogue: JSON.parse(await readFile(path.join(ROOT, "data", "catalogue", "catalogue.json"), "utf8")) });

test("each unit stands in a piece of membrane of its own kind, clear of its neighbours, in a wide window's rows and a tall one's", () => {
  const districts = scene.proteins.districts.map(({ id }) => ({ id, units: units.filter((unit) => unit.district === id).map((unit) => unit.id) }));
  const radius = (id) => { const unit = units.find((item) => item.id === id), worn = wornBy.of(unit); return worn ? unitShapes.shapes[worn.name].stands.reach.radius : 5; };
  // A body's radius is its farthest reach, which it has one way only: neighbours may stand a little nearer than their two.
  const faults = ({ places, sheets, tags }) => {
    const stood = [...places], out = [];
    for (const unit of units) if (!places.has(unit.id)) out.push(`${unit.id} stands nowhere`);
    for (const [id, at] of stood) {
      const { site } = units.find((unit) => unit.id === id), under = sheets.filter((sheet) => sheet.name !== "neighbour" && Math.abs(sheet.x - at.x) + 2 < sheet.width / 2 && sheet.y === at.y && Math.abs(sheet.z + sheet.depth / 2 - at.z) < 1e-6);
      if (under.length !== 1 || under[0].name !== ({ er: "er", mito: "mitochondria" }[site] || "plasma")) out.push(`${id} stands in ${under.map((sheet) => sheet.name).join(" and ") || "no membrane"}`);
      for (const [other, there] of stood) if (other > id && there.y === at.y && Math.abs(there.x - at.x) < 0.93 * (radius(id) + radius(other))) out.push(`${id} and ${other} stand in one another`);
    }
    if (new Set(tags.map((tag) => tag.district)).size !== districts.length) out.push("a district has no name");
    return out;
  };
  for (const wide of [true, false]) {
    const laid = layoutUnits(districts, { wide });
    assert.deepEqual(faults(laid), [], wide ? "wide" : "tall");
    // Planted: a unit moved onto its neighbour, and one off its membrane.
    const [a, b] = districts[0].units, places = new Map(laid.places);
    places.set(a, { ...places.get(b), x: places.get(b).x + 3 }).set("unit.U41", { ...places.get("unit.U41"), y: 40 });
    assert.deepEqual(faults({ ...laid, places }).filter((words) => words.includes(a) || words.includes("U41")).length >= 2, true);
  }
  // A district that no row names, and more units than the rows were made for, have places too.
  const more = layoutUnits([...districts, { id: "new", units: ["x", "y"] }, { id: "sodium", units: [...districts[0].units, "z"] }].filter((item, at) => at !== 0), { wide: true });
  for (const id of ["x", "y", "z"]) assert.ok(more.places.has(id), id);
});

/** What is wrong with a shape of the pack: a surface that is open or inside out, or of another volume than its residues'; a subunit on the wrong side of the membrane. */
const shapeFaults = (shape, aux = []) => {
  const out = [], middles = [];
  for (const { vertices, triangles, residues, entity } of shape.meshes) {
    const edges = new Map(), at = (n) => vertices.slice(3 * n, 3 * n + 3).map((value) => value * shape.unit_nm);
    let volume = 0;
    for (let n = 0; n < triangles.length; n += 3) {
      const face = [triangles[n], triangles[n + 1], triangles[n + 2]], [a, b, c] = face.map(at);
      face.forEach((from, k) => edges.set(`${from} ${face[(k + 1) % 3]}`, (edges.get(`${from} ${face[(k + 1) % 3]}`) || 0) + 1));
      volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
    }
    if ([...edges].some(([edge, count]) => count !== 1 || !edges.has(edge.split(" ").reverse().join(" ")))) out.push(`${entity} is not closed`);
    if (Math.abs(volume / (0.135 * residues) - 1) > 0.03) out.push(`${entity} holds ${volume.toFixed(1)} nm³ for ${residues} residues`);
    middles.push([residues, vertices.filter((_, k) => k % 3 === 1).reduce((sum, value) => sum + value, 0) / (vertices.length / 3)]);
  }
  // The subunits that go with the channel, the smaller chains, stand on the side that the inventory gives them.
  const largest = Math.max(...middles.map(([residues]) => residues)), beside = middles.filter(([residues]) => residues < 0.99 * largest).map(([, y]) => y);
  if (aux.some((item) => item.side === "out") && beside.length && !beside.some((y) => y > 0)) out.push("nothing of it is outside");
  if (aux.some((item) => item.side === "in" && item.firm) && !beside.some((y) => y < 0)) out.push("nothing of it is inside");
  return out;
};

test("a unit assigned in source wears a published structure, whole and the right way up in its membrane, whose entry its panel names; no other unit does", () => {
  const { shapes } = unitShapes, worn = new Set();
  assert.equal(unitShapes.format, SHAPES_FORMAT);
  assert.ok(JSON.stringify(unitShapes).length < 1_300_000, "one file for them all, fetched when the picture is opened: it stays light");
  for (const unit of units) {
    const has = wornBy.of(unit), said = wornBy.words(unit), words = [said.said, ...said.lines].join(" ");
    assert.equal(Boolean(has), unit.mapping === "assigned", unit.id);
    assert.ok(!/alphafold/i.test(JSON.stringify(said)), `${unit.id}: a predicted model is never drawn`);
    if (!has) {
      assert.match(words, unit.mapping === "generic" ? /names no protein/ : /no measured shape/, unit.id);
      assert.equal(said.links.length, 0, unit.id);
      continue;
    }
    const shape = shapes[has.name], { stands } = shape;
    worn.add(has.name);
    assert.ok(has.size.entry.startsWith(shape.entry), `${unit.id} is said to be drawn from ${has.size.entry}, and is from ${shape.entry}`);
    assert.ok(words.includes(shape.entry) && said.detail.includes(has.size.of) && /viewer's estimate/.test(words) && /% of the sequence/.test(words), words);
    assert.equal(/This is not a structure of/.test(words), Boolean(has.size.stand_in), unit.id);
    assert.deepEqual(shapeFaults(shape, unit.form.aux), [], unit.id);
    // It goes through the membrane, and is no taller than the room its district has.
    const { up, down } = ROOM[unit.district];
    assert.ok(stands.reach.top > 2 && stands.reach.bottom < -2 && stands.reach.top <= up && -stands.reach.bottom <= down, `${unit.id}: ${JSON.stringify(stands.reach)}`);
    assert.ok(Math.abs(stands.told.across[0]) < 0.75 && stands.told.inside[0] < stands.told.across[0], unit.id);
    // The shelves keep room for it before its file is in.
    const most = WORN[unit.form.shape], small = { top: 1, bottom: -1, radius: 9 };
    assert.ok(stands.reach.top <= most.top && stands.reach.bottom >= most.bottom && stands.reach.radius <= most.radius, `${unit.id}: ${JSON.stringify([stands.reach, most])}`);
    assert.deepEqual(wornBy.roomFor(unit, small), { ...most, radius: 9 });
    // A protein that is drawn as it says so, and whose structure it is.
    assert.ok(wornBy.wornBy(unit).includes(shape.entry) && wornBy.wornBy(unit).includes(unit.label) && /not a structure of/.test(wornBy.wornBy(unit)) === Boolean(has.size.stand_in), wornBy.wornBy(unit));
  }
  assert.deepEqual(Object.keys(shapes).sort(), [...worn].sort(), "every shape in the file is worn");
  // Planted: a face taken away, and a channel stood on its head.
  const channel = units.find((unit) => unit.id === "unit.U06"), whole = shapes["kv1-2"];
  assert.match(shapeFaults({ ...whole, meshes: [{ ...whole.meshes[0], triangles: whole.meshes[0].triangles.slice(3) }] }).join(), /not closed/);
  assert.match(shapeFaults({ ...whole, meshes: whole.meshes.map((mesh) => ({ ...mesh, vertices: mesh.vertices.map((value, k) => (k % 3 ? -value : value)) })) }, channel.form.aux).join(), /nothing of it is inside/);
});

test("one unit is given to the close-up whole and by itself: its structure or its schematic, how far it goes, what stands beside it; its surfaces are its own", async () => {
  const palette = { bioProtein: "#3b82e0", atlasGeneric: "#8a94a0", dark: false };
  const lens = Object.assign(Object.create(ProteinLens.prototype), {
    stage: { palette }, painted: palette, tones: new Map(), dashes: new THREE.LineDashedMaterial(),
    nodes: new Map(units.map((entity) => [entity.id, { entity }])), districts: scene.proteins.districts.map((district) => ({ ...district, units: units.filter((unit) => unit.district === district.id) })),
    shapes: Object.assign(new UnitShapes({ ...scene, catalogue: wornBy.catalogue.raw }), { pack: unitShapes.shapes, loading: Promise.resolve(true) }),
  });
  assert.equal(await lens.formOfUnit("unit.U48"), null, "the protein cage is in no picture");
  for (const [id, tones, other] of [["unit.U06", ["structure"], null], ["unit.U38", ["structure"], UPPER], ["unit.U04", ["glass", "glassAlt", "ghost"], null], ["unit.U39", ["plain"], null]]) {
    const form = await lens.formOfUnit(id), { entity } = lens.nodes.get(id), meshes = form.group.children;
    assert.deepEqual([form.id, form.name, form.standing, form.sits, form.other, form.perNm], [id, entity.label, entity.mapping, "in", other, NM]);
    assert.ok(meshes.length && meshes.every((mesh) => tones.includes(mesh.userData.tone)), `${id}: ${meshes.map((mesh) => mesh.userData.tone)}`);
    const { min, max } = new THREE.Box3().setFromObject(form.group);
    assert.ok(Math.abs(max.y - form.reach.top) < 0.3 && Math.abs(min.y - form.reach.bottom) < 0.3, `${id} goes from ${min.y} to ${max.y}, and says ${JSON.stringify(form.reach)}`);
    assert.ok(form.family.length && !form.family.some((one) => one.id === id) && form.said && form.basis, id);
    // Its surfaces are its own, its geometries the picture's and marked so.
    const kept = new Set([...lens.tones.values()].flatMap(({ lit, dim }) => [lit, dim]));
    assert.ok(meshes.every((mesh) => mesh.geometry.userData.shared && !kept.has(mesh.material)), id);
  }
  // A protein that would make a unit is given its unit's structure, where the protein sits: through its membrane, clear of it on the side it is on, or by itself.
  const channel = lens.nodes.get("unit.U06").entity, HALF = 2.1;
  for (const [side, sits] of [["in", ({ top, bottom }) => top > HALF && bottom < -HALF], ["outside", ({ bottom }) => bottom > HALF], ["inside", ({ top }) => top < -HALF], ["not known", ({ top, bottom }) => Math.abs(top + bottom) < 1e-9]]) {
    const form = await lens.formWorn(channel, side), { min, max } = new THREE.Box3().setFromObject(form.group);
    assert.ok(form.sits === side && sits(form.reach) && Math.abs(max.y - form.reach.top) < 0.3 && Math.abs(min.y - form.reach.bottom) < 0.3, `${side}: ${JSON.stringify(form.reach)}`);
  }
  assert.equal(await lens.formWorn(lens.nodes.get("unit.U39").entity, "in"), null, "a schematic is not worn: such a protein is a plain body");
});

test("each protein unit is linked to the engine part that holds its law", () => {
  const ids = new Set(scene.entities.map((entity) => entity.id));
  for (const unit of units) {
    const links = scene.relations.filter((relation) => relation.from === unit.id && relation.kind === "modelled_by");
    // A unit whose laws all stand in held legacy code, which the map leaves out, links to no part, and the stamp says so.
    const inLegacy = (scene.proteins.stamp.in_legacy || {})[unit.id.replace("unit.", "")];
    const historical = unit.sections.find(section => section.key === "laws").items
      .every(item => item.lines.some(line => line === `Historical inventory record at ${scene.proteins.stamp.read_at}.`));
    const cited = unit.sources.some(source => source.revision === scene.proteins.stamp.read_at);
    assert.ok(links.length || inLegacy?.length || (historical && cited), `${unit.id} needs a current engine link or pinned inventory sources`);
    for (const link of links) assert.ok(ids.has(link.to) && !link.to.startsWith("unit."), `${unit.id} -> ${link.to}`);
  }
});

test("the protein atlas links out only to the named public resources, and copies nothing from Xenbase", () => {
  const allowed = ["www.uniprot.org", "alphafold.ebi.ac.uk", "www.proteinatlas.org", "www.rcsb.org", "pubmed.ncbi.nlm.nih.gov", "doi.org"];
  let count = 0;
  for (const unit of units) {
    for (const section of unit.sections || []) {
      for (const entry of section.items) {
        for (const link of entry.links || []) {
          count += 1;
          const url = new URL(link.url);
          assert.equal(url.protocol, "https:");
          assert.ok(allowed.includes(url.hostname), `${unit.id}: ${link.url}`);
        }
      }
    }
  }
  assert.ok(count > 100, "the atlas should carry its links out");
  for (const [name, data] of [["snapshot", snapshot], ["scene", scene.proteins], ["units", units]]) {
    // The frog's one named dependence may stand in the scene alone; the snapshot and the units are held as before.
    assert.ok(name === "scene" ? xenbaseFree(JSON.stringify(data)) : !/xenbase|XB-GENE/i.test(JSON.stringify(data).replace(/No Xenbase data/g, "")), `Xenbase content in the ${name}`);
  }
  assert.ok(snapshot.sources.some((source) => source.name === "UniProt" && source.licence === "CC BY 4.0" && source.release), "the UniProt notice with its release");
});

// The one way Xenbase may stand in the scene: the frog's shelves name it as the source behind the gene names UniProt gives,
// read through UniProt (decided on 19 November 2026), and the scene carries that source as exactly this entry. Every other
// mention fails: an identifier, a link, a second source naming it, the entry with anything more, the word anywhere else.
const NAMED_XENBASE = '{"name":"Xenbase","class":"non-commercial","through":"UniProt"}';
const xenbaseFree = (text) => !/xenbase|XB-GENE/i.test(text.replace(/No Xenbase data/g, "").replaceAll(NAMED_XENBASE, ""));

test("the scene names Xenbase only as the frog's dependence read through UniProt, in that one exact entry", () => {
  const entry = JSON.parse(NAMED_XENBASE);
  const planted = (sources, more = {}) => JSON.stringify({ shelves: [{ id: "xenopus", ...more, sources }] });
  assert.ok(xenbaseFree(planted([{ name: "UniProt", class: "permissive" }, entry])), "the one exact entry stands");
  assert.ok(!xenbaseFree(planted([{ ...entry, url: "https://www.xenbase.org/" }])), "the entry with its address");
  assert.ok(!xenbaseFree(planted([{ ...entry, holds: "gene names" }])), "the entry with anything more");
  assert.ok(!xenbaseFree(planted([entry, { name: "Xenbase", class: "non-commercial", through: "UniProt and InterPro" }])), "a second source naming it, with other fields");
  assert.ok(!xenbaseFree(planted([entry], { from: "gene names from Xenbase" })), "the word elsewhere");
  assert.ok(!xenbaseFree(planted([entry, { name: "UniProt", class: "permissive", id: "XB-GENE-1" }])), "an identifier (made up)");
  assert.ok(!xenbaseFree(planted([entry], { link: "https://www.xenbase.org/made-up-page" })), "a link");
  // The scene as built holds it once, from the frog's shelves, and the frog's atlas names no Xenbase.
  assert.equal(JSON.stringify(scene.proteins.shelves).split(NAMED_XENBASE).length - 1, (scene.proteins.shelves || []).some((item) => item.id === "xenopus") ? 1 : 0);
  assert.ok(!/xenbase/i.test(JSON.stringify((scene.proteins.atlases || []).find((atlas) => atlas.id === "xenopus") || {})), "the frog's atlas names Xenbase");
});

test("a species atlas links out only to its named sources, over https", () => {
  // The hosts a species' side of the atlas may link to: the databases its ids name, the
  // papers it cites, and the home pages of the sources it states.
  const allowed = ["www.uniprot.org", "www.rcsb.org", "parasite.wormbase.org", "www.ebi.ac.uk", "europepmc.org", "pubmed.ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov", "doi.org"];
  const links = [];
  const collect = (node, where) => {
    if (Array.isArray(node)) return node.forEach((item) => collect(item, where));
    if (!node || typeof node !== "object") return;
    if (typeof node.url === "string") links.push([where, node.url]);
    for (const value of Object.values(node)) collect(value, where);
  };
  for (const unit of units) collect(unit.species, unit.id);
  collect(scene.proteins.atlases, "atlases");
  for (const [where, link] of links) {
    const url = new URL(link);
    assert.equal(url.protocol, "https:", `${where}: ${link}`);
    assert.ok(allowed.includes(url.hostname), `${where}: ${link}`);
  }
  const others = (scene.proteins.atlases || []).filter((atlas) => !atlas.reference);
  if (others.length) assert.ok(links.length > 0, "a species atlas should carry its links out");
  // Each further species states where its entries came from and under what terms.
  for (const atlas of others) {
    assert.ok(atlas.sources.length > 0, `${atlas.id} names no source`);
    for (const source of atlas.sources) assert.ok(source.name && source.licence, `${atlas.id}: a source without a name or its terms`);
    assert.ok(!/xenbase|XB-GENE/i.test(JSON.stringify(atlas)), `Xenbase content in the ${atlas.id} atlas`);
  }
});

test("the scene carries the species the page can show, each with its shapes", () => {
  const species = scene.species || [];
  assert.ok(species.length > 0, "the scene names no species: rebuild it");
  assert.equal(species.filter((item) => item.default).length, 1, "exactly one species is the one the page opens on");
  for (const item of species) {
    // No species is said to be modelled: the record names no registered model of an organism. A word below it is the ladder's (schema/ENTRIES.md).
    assert.ok(["generic", "proposed", "planned", "designed"].includes(item.modelled.state), `${item.id} is said to be modelled`);
    assert.ok(item.modelled.text?.trim(), `${item.id} does not say what Cells models of it`);
    for (const level of item.levels) if (level.shape?.ref) assert.ok(scene.shapes?.[level.shape.ref], `${item.id}: no shape ${level.shape.ref}`);
    // Each with its cell types, its own first, and the one the page opens on (schema/CELL_TYPES.md).
    assert.ok(item.cell_types?.[0]?.own && item.cell_types.some((type) => type.id === item.default_cell_type), `${item.id}: its cell types, its own first, and its default`);
  }
  // The model systems beside them (schema/MODEL_SYSTEMS.md): each a model, not an organism, under a heading of its own, never modelled before the record says so.
  for (const item of scene.models || []) {
    assert.equal(item.kind, "model system");
    assert.ok(item.group && item.is && !("organism" in item) && !("cell" in item), `${item.id}: a model system has a heading and its line, and nothing of an organism`);
    assert.ok(["proposed", "planned", "designed"].includes(item.modelled.state) || (item.modelled.state === "modelled" && /@\d+$/.test(item.modelled.model || "") && item.modelled.record?.length > 0), `${item.id} is said to be modelled with no registered model or no line of the record`);
    for (const run of item.runs || []) assert.ok(run.path && !run.path.startsWith("data/"), `${item.id}: its run ${run.file} has the path it is published at`);
  }
});

test("the scene names each species' own proteins by file, with counts and sources, and holds none of them", () => {
  const shelves = scene.proteins.shelves || [];
  assert.ok(shelves.length > 0, "the scene names no species' proteins: rebuild it");
  for (const item of shelves) {
    assert.match(item.file, /^proteins\/[a-z0-9_-]+\/shelves\.json$/);
    assert.equal(Object.values(item.counts).reduce((sum, n) => sum + n, 0), item.proteins, item.id);
    assert.ok(item.sources.length > 0 && item.sources.every((source) => source.name && source.class), item.id);
    assert.ok(JSON.stringify(item).length < 3000, `${item.id}: a species' summary stays under 3,000 characters: its proteins and its sources in full are beside the page, not in the scene`);
  }
});

test("every part belongs to a view", () => {
  const lensOf = new Map(scene.groups.map((group) => [group.id, group.lens]));
  const lenses = new Set(scene.entities.map((entity) => lensOf.get(entity.group)));
  assert.deepEqual([...lenses].sort(), ["cell", "engine", "proteins"]);
});

test("the page builds and loads scripts only from allowed hosts", async () => {
  const page = await buildPage();
  assert.ok(page.startsWith("<title>"), "the title must come first");
  assert.ok(!/<!doctype|<html|<body/i.test(page), "the artifact service adds the document around the page");
  for (const file of threeBeside(THREE_CDN)) assert.match(page, new RegExp(`^import [^;]*"${file}";$`, "m"), "every file of three.js is asked for by the page itself, so that none waits for another");
  const allowed = [/^https:\/\/cdnjs\.cloudflare\.com\//, /^https:\/\/fonts\.googleapis\.com\//];
  for (const [, url] of page.matchAll(/(?:src|href)="(https?:\/\/[^"]+)"/g)) {
    assert.ok(allowed.some((pattern) => pattern.test(url)), `not an allowed host: ${url}`);
  }
  for (const [, url] of page.matchAll(/from\s+"(https?:\/\/[^"]+)"/g)) {
    assert.ok(allowed[0].test(url), `not an allowed script host: ${url}`);
  }
  assert.ok(Buffer.byteLength(page) < 16 * 1024 * 1024, "over the 16 MB page limit");
  // The page names no path of the machine it was built on. The bundler writes each module's path above it, and a library
  // linked from another folder was named by that folder's path until 19 November 2026; the build now names every module
  // from this folder and refuses a script that names one outside it (tools/lib/build_page.mjs, bundle).
  for (const part of ["/home/", "/mnt/", "/Users/", "\n// ../"]) assert.ok(!page.includes(part), `a path of the build's machine stands in the page (${JSON.stringify(part)})`);
  assert.ok(page.includes("\n// node_modules/three/examples/jsm/"), "the libraries bundled into the page are named from this folder");
});

// ---------------------------------------------------------------- replays in the page

/** The scene as the page carries it. */
const sceneOf = (page) => JSON.parse(/<script type="application\/json">(.*?)<\/script>/s.exec(page)[1]);

test("the page carries the replay catalogue, and the runs themselves only when asked", async () => {
  const folder = await mkdtemp(path.join(os.tmpdir(), "cells-runs-"));
  try {
    const empty = path.join(folder, "none");
    await mkdir(empty);
    assert.equal(sceneOf(await buildPage({ runsDir: empty })).replays, undefined, "no catalogue, no Experiments view");

    const runs = path.join(folder, "runs");
    await mkdir(runs);
    const run = { format: "cells.visualizer.replay@1", view: { format: "cells.run_view@1" }, payload: { encoding: "base64", byte_length: 0, data: "" } };
    await writeFile(path.join(runs, "x--arm--seed1.json"), JSON.stringify(run));
    await writeFile(
      path.join(runs, "index.json"),
      JSON.stringify({ format: "cells.visualizer.replay_index@1", experiments: [{ id: "x", label: "X" }], runs: [{ id: "x--arm--seed1", experiment: "x", file: "runs/x--arm--seed1.json" }] })
    );
    const linked = await buildPage({ runsDir: runs });
    assert.equal(sceneOf(linked).replays.runs[0].id, "x--arm--seed1");
    assert.ok(!linked.includes('<script type="application/json" data-replay='), "by default a run stays in its own file beside the page");
    const inline = await buildPage({ runsDir: runs, inlineRuns: true });
    assert.ok(inline.includes('<script type="application/json" data-replay="x--arm--seed1">'), "a standalone page carries its runs");
    const model = new SceneModel(sceneOf(linked));
    const files = model.raw.proteins.evidence_files;
    const embedded = new Map([...inline.matchAll(/<script type="application\/json" data-file="([^"]+\/unit-evidence\.json)">(.*?)<\/script>/gs)].map(([, file, json]) => [file, JSON.parse(json)]));
    assert.deepEqual([...embedded.keys()].sort(), Object.values(files).sort());
    assert.ok(!linked.includes('/unit-evidence.json">'), "a web page loads the detailed evidence on selection");
    for (const [species, file] of Object.entries(files)) {
      const units = scene.entities.filter((entity) => entity.kind === "unit" && entity.species?.[species]);
      let reads = 0;
      const read = (requested) => {
        assert.equal(requested, file);
        reads++;
        return embedded.get(requested);
      };
      const entry = model.requestUnitEvidence(units[0].id, species, read);
      assert.equal(model.requestUnitEvidence(units[1].id, species, read), entry);
      await entry.ready;
      assert.equal(entry.status, "ready");
      assert.equal(reads, 1);
      for (const unit of units) {
        const summary = model.get(unit.id).species[species];
        assert.equal(summary.items, undefined);
        assert.deepEqual({ ...summary, ...entry.units[unit.id] }, unit.species[species]);
        const shown = inSpecies(model.get(unit.id), model.raw.proteins, species);
        assert.deepEqual(shown.finding, inSpecies(unit, scene.proteins, species).finding);
        assert.deepEqual(shown.sections.find((section) => section.key === "products").items, unit.species[species].items);
      }
    }
    // A page exported without the Experiments view keeps its replays (the cell view's flux reads a species' looping run from
    // them) and says the view is hidden; the page's list of views offers Experiments only where it is not.
    assert.equal(sceneOf(linked).replays.hidden, undefined, "by default the view is offered");
    const fromSnapshot = JSON.parse(JSON.stringify(sceneOf(linked).replays));
    fromSnapshot.experiments[0].engine_entities = ["op.scheduled_cell_replacement@1"];
    const translated = sceneOf(await buildPage({replays: fromSnapshot})).replays.experiments[0];
    assert.deepEqual(translated.engine_entities, ["op.cells.operator.scheduled_cell_replacement@1"]);
    assert.deepEqual(fromSnapshot.experiments[0].engine_entities, ["op.scheduled_cell_replacement@1"]);
    const hidden = await buildPage({ runsDir: runs, hideExperiments: true });
    assert.equal(sceneOf(hidden).replays.hidden, true);
    assert.equal(sceneOf(hidden).replays.runs[0].id, "x--arm--seed1", "the replays stay with the page");
    const viewer = await readFile(path.join(ROOT, "src", "ui", "viewer.js"), "utf8");
    // Or where the page's own server keeps play packages: tools/check_spatial.mjs holds that in a browser.
    assert.match(viewer, /const firstPath = \(scene\) => Boolean\(scene\.replays\?\.runs\?\.length && !scene\.replays\.hidden\);/, "the first path's runs count only where the scene does not hide them");
    assert.match(viewer, /id: "experiments"[^\n]*needs: \(scene, page\) => firstPath\(scene\) \|\| Boolean\(page\.packagesBase\(\)\)/, "the view is offered only where the scene does not hide it, or where the page's server keeps packages");
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("every engine part an experiment's replays point at is on the map", async () => {
  const replayOverlay = JSON.parse(await readFile(path.join(ROOT, "data", "replays", "overlay.json"), "utf8"));
  const ids = new Set(scene.entities.map((entity) => entity.id));
  const tracked = new Set(scene.entities.flatMap((entity) => (entity.sources || []).map((source) => source.path)));
  for (const [name, experiment] of Object.entries(replayOverlay.experiments)) {
    for (const id of experiment.engine_entities) assert.ok(ids.has(id), `${name}: ${id} is not a part of the scene`);
    assert.ok(experiment.label && experiment.plain && experiment.sources.length, `${name} needs a label, a plain line and a source`);
    assert.ok((experiment.classes || []).every((item) => item.id && item.label && item.description), `${name}: every class is described`);
    // An example has invented numbers (schema/QUANTITY_LAYERS.md, rule 6): nothing was found, no part of the engine stands behind it, and it has no class.
    if (experiment.example === true) {
      assert.ok(!experiment.outcome && !experiment.classes && !experiment.development && experiment.engine_entities.length === 0, `${name}: an example has no outcome, no class and no engine part`);
      assert.ok(/invented numbers/.test(experiment.label) && experiment.plain.startsWith("Invented numbers") && !/example/i.test(`${experiment.label} ${experiment.plain}`), `${name}: invented numbers say so in their name and in their first words, and never "example" (18 November 2026)`);
      continue;
    }
    // What an experiment found is the record's, so it must say where the record says it.
    const outcome = experiment.outcome;
    assert.ok(outcome, `${name} says nothing about what it found`);
    assert.equal(typeof outcome.judged, "boolean", `${name}: judged or not`);
    assert.ok(outcome.status && outcome.text && outcome.sources?.length, `${name}: its outcome needs a status, the record's line and a source`);
    assert.ok(outcome.judged ? ["yes", "no", "mixed"].includes(outcome.answer) && outcome.label : outcome.answer === null, `${name}: an answer only where something is judged`);
  }
  assert.ok(tracked.size > 0);
});

