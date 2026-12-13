// The part's card filled with what step 8 gives (src/lenses/spatial_modelled.js, src/lenses/spatial_inspector.js;
// docs/spatial_replay_v2/MODELLED_PARTS.md, "How the view would draw it", "A component with nothing to press" and "What
// the view must never draw"; VIEWER_AND_PACKAGER.md, section 17), without a browser: the pieces resolved only from
// `pieces`, by their ids as written, in the viewer's own Laws library (data/laws/pieces.json) and Engine map
// (data/architecture/architecture.scene.json); the numbers as it ran; what a component reads and sets, each value the
// reader's at the time shown and the fixture's rule's by hand; the list of what the run models by label; two models
// paired by the reader; the source by the reader; a turning part's card with its state at the time shown, the motor at
// its foot (the viewer's own illustration, from its own file) and its door to the Machines side, read from the page's own
// catalogue (data/catalogue/catalogue.json). Each "never draw" is planted a fault that its check must catch.
//
// Its seconds: about 4 (three fixtures, a variant of one and the engine's run packed, seven lenses opened with nothing
// drawn, two of them building the viewer's body model of 32 bodies, the library and the map's scene read once). Its
// reason: the card's resolution in the library, its picture of reads and sets and a turning part's state and motor,
// which no other Node test reaches; the browser check's rows (tools/lib/spatial_modelled_rows.mjs) read the page.
//
//   node --test tests/spatial_part_card.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpatialLens } from "../src/lenses/spatial.js";
import { Library } from "../src/lenses/laws_data.js";
import { describe as libraryCard, drawnIn } from "../src/lenses/laws_card.js";
import { libraryOf, listOf, machineDoor, motorWords, partOf, pieceOf, readsSetsOf, sourceOf, sourceWords } from "../src/lenses/spatial_modelled.js";
import { STATUS, seconds } from "../src/lenses/spatial_words.js";
import { pageId as machinePageId } from "../src/lenses/machines_data.js";
import { owns as machinesOwn } from "../src/lenses/machines_card.js";
import { sourceOf as packageSourceOf } from "../src/spatial/modelled.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";
import { WORDED_PIECE, writeModelledPackages } from "../tools/lib/spatial_modelled_packages.mjs";
import { writeBodyPackages } from "../tools/lib/spatial_body_packages.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-part-card-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", "driven-shaft", "comparisons", "bodies-in-medium").status, 0);
for (const name of ["driven-shaft", "comparisons", "bodies-in-medium"]) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(ROOT, "tests", "engine-packages", "m0-free-rotor"), path.join(packages, "m0-free-rotor")).status, 0);
writeModelledPackages(path.join(packages, "driven-shaft"), path.join(scratch, "modelled"), ["apart"]);
writeBodyPackages(ROOT, fixtures, path.join(scratch, "work"), packages, ["medium-displays"]);

// The page's scene as the viewer holds it: its Laws library, its Engine map and its Machines catalogue
// (tools/lib/build_page.mjs puts each into the scene), and its species, from whose files the body models read their sizes.
const SCENE = { ...JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8")), laws: JSON.parse(readFileSync(path.join(ROOT, "data", "laws", "pieces.json"), "utf8")), catalogue: JSON.parse(readFileSync(path.join(ROOT, "data", "catalogue", "catalogue.json"), "utf8")) };
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
/** A machine's file by the path a species' entry gives it, read from the viewer's own data (the page reads it beside itself). */
const MACHINES = (file) => JSON.parse(readFileSync(path.join(ROOT, "data", file), "utf8"));
async function viewOf(folder, { compare = null, species = [] } = {}) {
  const lens = new SpatialLens(null, null, { resolver: folderResolver(folder), local: true, document: null, autoplay: false, species, machines: MACHINES });
  if (compare) lens.setComparison(compare);
  await lens.ready;
  for (let k = 0; k < 200 && !lens.built && !lens.failed; k += 1) await pause(5);
  for (let k = 0; k < 200 && lens.bodies.owing; k += 1) await pause(5); // a machine's file read for the model drawn
  lens.pageScene = SCENE; // as the viewer hands it to the view (src/ui/viewer.js)
  return lens;
}
const at = (lens, time, side = "at") => lens.player.seek(time, side);

/**
 * "What the view must never draw", each as a check of what a card says, returning what it finds that must not be (empty
 * where nothing is). Each is planted a fault below, and must then find it.
 */
const NEVER = {
  /** A piece that is not one of the entry's own `pieces`, as written, in its order and with its role. */
  pieceFromWords(run, entries) {
    const found = [];
    for (const entry of entries) {
      const own = (run.view.detail.physical_approximation.find((item) => item.id === entry.id).pieces ?? []).map((piece) => `${piece.id}|${piece.role}`);
      if (JSON.stringify(entry.pieces.map((piece) => `${piece.id}|${piece.role}`)) !== JSON.stringify(own)) found.push(entry.id);
    }
    return found;
  },
  /** A piece said to be held that the library does not hold by its id exactly, or one held said not to be. */
  heldWrongly(library, entries) {
    const exact = new Set([...library.pieces.filter((piece) => piece.where === "declared").map((piece) => piece.id), ...library.frames.map((frame) => frame.id), ...[...library.rowOnly.values()].map((row) => row.id)]);
    return entries.flatMap((entry) => entry.pieces.filter((piece) => piece.held !== exact.has(piece.id)).map((piece) => piece.id));
  },
  /** A number as it ran that is not the entry's own value, with the manifest's label and unit and the entry's source. */
  numberNotTheRuns(run, manifest, entries) {
    const found = [];
    for (const entry of entries) {
      const own = run.view.detail.physical_approximation.find((item) => item.id === entry.id).parameters ?? [];
      const wanted = own.map((item) => [item.parameter_id, item.value, manifest.parameters.find((one) => one.parameter_id === item.parameter_id).label, manifest.parameters.find((one) => one.parameter_id === item.parameter_id).unit, item.source]);
      if (JSON.stringify(entry.numbers.map((item) => [item.id, item.value, item.label, item.unit, item.source])) !== JSON.stringify(wanted)) found.push(entry.id);
    }
    return found;
  },
  /** An arrow the package does not state: each read and set is the entry's own, and each next a track another entry reads. */
  arrowNotStated(run, entries) {
    const found = [], all = run.view.detail.physical_approximation;
    for (const entry of entries) {
      const own = all.find((item) => item.id === entry.id), picture = entry.readsSets;
      const reads = [...(own.reads?.tracks ?? []), ...(own.reads?.fields ?? [])], sets = [...(own.sets?.tracks ?? []), ...(own.sets?.event_kinds ?? [])];
      if (!picture) {
        if (reads.length || sets.length) found.push(`${entry.id}: no picture`);
        continue;
      }
      if (JSON.stringify(picture.reads.map((item) => item.id)) !== JSON.stringify(reads)) found.push(`${entry.id}: reads`);
      if (JSON.stringify(picture.sets.map((item) => item.id)) !== JSON.stringify(sets)) found.push(`${entry.id}: sets`);
      for (const item of picture.sets) for (const next of item.next) if (!(all.find((other) => other.id === next.id)?.reads?.tracks ?? []).includes(item.id)) found.push(`${entry.id}: next ${next.id}`);
    }
    return found;
  },
  /** The card a press on a motor opens is its turning part's own (its label, and its state's lines of that part): never the body's. */
  bodyForMotor(run, part, card) {
    return card?.label === run.entities.get(part)?.label && card?.turning?.entity === part ? [] : [part];
  },
  /**
   * A card of the Machines side never passes for the run's: the door says the machine there is the viewer's own
   * illustration and not the run's, it opens an id of the Machines side, and the run's panel has no card of that id.
   */
  machinesAsRuns(lens, card) {
    const door = card?.turning?.door, found = [];
    if (!door) return found;
    if (!door.words.endsWith(": the viewer's own illustration, not the run's") || !door.label.startsWith(door.words)) found.push("words");
    if (!machinesOwn(door.target)) found.push("target");
    if (lens.inspector.find(door.target)) found.push("the run's panel");
    return found;
  },
};

test("the part's card from step 8's data: pieces resolved only from pieces by their ids as written, the library's words labelled, the numbers as it ran, the source by the reader", async () => {
  // The viewer's library holds a piece by its id exactly: not through its table of moves, not a piece a design note alone
  // names, not an id it does not list (whose card the library would still describe, as "not declared").
  // The library's data moves at every engine refresh: what it holds and says is read from it here, never copied.
  const library = libraryOf(SCENE), raw = new Library(SCENE.laws);
  const held = (id) => pieceOf(library, { id, role: "kind" }).held;
  const listed = (id) => raw.pieces.some((piece) => piece.id === id && piece.where === "declared") || raw.frames.some((frame) => frame.id === id) || [...raw.rowOnly.values()].some((row) => row.id === id);
  // An old id the library's table of moves turns into a declared piece's, a piece a design note alone names (by its bare
  // id, written with its namespace), and an id the library does not list at all.
  const moved = Object.entries(SCENE.laws.viewer_ids.aliases).find(([from, to]) => from.split("@")[0].includes(".") && from !== to && raw.piece(to)?.where === "declared")?.[0];
  const designed = raw.pieces.find((piece) => piece.where === "design" && !piece.id.split("@")[0].includes("."))?.id, named = designed && `cells.${designed}`;
  const unlisted = "cells.not_listed.no_such_piece@1";
  assert.ok(!raw.piece(unlisted));
  // Each of the kinds of id this check stands on is found in the library as it is: where it no longer has one, the check
  // fails here and is not passed holding less (choose another kind of id it holds).
  assert.ok(moved, "the library's table of moves turns no old id into a declared piece's: this check would hold nothing of it");
  assert.ok(named, "no piece of the library is named by a design note alone: this check would hold nothing of it");
  assert.deepEqual(["cells.kind.transporter@1", "cells.model.resolved_pump_tissue@3"].map(held), ["cells.kind.transporter@1", "cells.model.resolved_pump_tissue@3"].map(listed));
  assert.deepEqual([moved, named, unlisted, "example.model.driven_shaft@1"].map(held), [false, false, false, false]);
  // Planted: the library's own lookup (its moves and its bare ids) would hold the first two; its card would describe the third.
  assert.ok([moved, named].every((id) => raw.piece(id)) && libraryCard(raw, `laws:${unlisted}`));
  assert.equal(pieceOf(null, { id: "cells.kind.transporter@1", role: "kind" }).held, false); // a page with no library holds none
  // A row of a model with no piece of its own (a fuel kind) is said as the library says it: a row of that model, in its role.
  const row = [...raw.rowOnly.values()][0];
  assert.ok(row, "the library lists no row of a model with no piece of its own: this check would hold nothing of one");
  const fuel = pieceOf(library, { id: row.id, role: "kind" }), says = libraryCard(raw, `laws:${row.id}`);
  assert.deepEqual([fuel.held, fuel.label, fuel.eyebrow, fuel.plain, fuel.declares, fuel.card, fuel.places], [true, says.label, says.eyebrow, says.plain, says.facts.filter(([name]) => name === "Model" || name === "Role"), `laws:${row.id}`, []]);
  assert.deepEqual([fuel.eyebrow, fuel.declares], [`A row of ${row.frame} · ${row.role}`, [["Model", row.frame], ["Role", row.role]]]);

  // The engine's run: its rotor's two pieces held, each by the library's label, with what it declares and its places on
  // the Engine map; its drag as it ran, the run's own, with its source; it states nothing it reads or sets.
  const rotor = await viewOf(path.join(packages, "m0-free-rotor"));
  at(rotor, 1);
  const card = rotor.describe("spatial:drag-1x:rotor").stated;
  // The run names its pieces (ids and roles, its own); each is shown as the library's own card says it now: its label, its
  // kind of piece, its words, what it declares (of a piece: what it reads, owns and writes, its units and signs; of a
  // model: its type, what it holds and its rows), and its places on the Engine map the page draws, each by its label there.
  const [model, kind] = card[0].pieces, drawn = drawnIn(SCENE), parts = new Map(SCENE.entities.map((entity) => [entity.id, entity.label]));
  const shown = (piece) => ({ held: piece.held, label: piece.label, eyebrow: piece.eyebrow, plain: piece.plain, declares: piece.declares, card: piece.card, places: piece.places });
  const lines = (said, name) => {
    const section = (said.sections ?? []).find((item) => item.title === name), fact = (said.facts ?? []).find(([label]) => label === name);
    return section?.items?.length ? [[name, section.items.map((item) => (item.detail ? `${item.label}: ${item.detail}` : item.label))]] : fact ? [fact] : [];
  };
  const asSaid = (id, names) => {
    if (!listed(id)) return shown({ held: false });
    const said = libraryCard(raw, `laws:${id}`, { drawn, map: SCENE.meta });
    return { held: true, label: said.label, eyebrow: said.eyebrow, plain: said.plain, declares: names.flatMap((name) => lines(said, name)), card: `laws:${id}`, places: (said.related?.find((group) => group.title === "On the Engine view")?.ids ?? []).map((place) => ({ id: place, label: parts.get(place) ?? place })) };
  };
  assert.deepEqual([[model.id, model.role], [kind.id, kind.role]], [["cells.model.resolved_pump_tissue@3", "model"], ["cells.kind.transporter@1", "kind"]]);
  assert.deepEqual([shown(model), shown(kind)], [asSaid(model.id, ["Type", "Holds", "Rows"]), asSaid(kind.id, ["Reads", "Owns", "Writes", "Units", "Signs"])]);
  // And each of the kind's lines is one of its declaration's own keys, as many as it declares.
  if (kind.held) for (const [name, value] of kind.declares) if (Array.isArray(value)) assert.equal(value.length, Object.keys(raw.piece(kind.id).declared[name.toLowerCase()]).length, name);
  assert.deepEqual(card[0].numbers.map((item) => [item.id, item.text, item.label, item.unit]), [["drag_pN_nm_s_per_rad", "0.25", "Drag on the rotor", "pN nm s/rad"]]);
  assert.equal(rotor.describe("spatial:drag-2x:rotor").stated[0].numbers[0].value, 0.5);
  assert.equal(card[0].readsSets, null);
  assert.deepEqual([NEVER.pieceFromWords(rotor.arms[0].run, card), NEVER.heldWrongly(raw, card), NEVER.numberNotTheRuns(rotor.arms[0].run, rotor.pkg.manifest, card)], [[], [], []]);
  // Planted: a library's number for the run's (the model's count of rows for the drag), and a piece not held said to be.
  const planted = card.map((entry) => ({ ...entry, numbers: [{ ...entry.numbers[0], value: Number(model.declares?.find(([name]) => name === "Rows")?.[1] ?? raw.frames.length) }], pieces: [...entry.pieces, { id: moved, role: "law", held: true }] }));
  // (The piece said held is an old id the library's own lookup would turn into a declared one.)
  assert.deepEqual([NEVER.numberNotTheRuns(rotor.arms[0].run, rotor.pkg.manifest, planted), NEVER.heldWrongly(raw, planted), NEVER.pieceFromWords(rotor.arms[0].run, planted)], [["overdamped-rotor"], [moved], ["overdamped-rotor"]]);
  // What made the package, by the reader (pkg.source()), in words; and the same through the kept name the tests use.
  // Milestone 0's recording is a checkout's while the lane's stand-in stands, and a frozen snapshot's once the lead records
  // it at promotion: either form, held in full. A checkout's words are those of now; a snapshot's give its revision (twelve
  // of its figures), its name, and whether it was clean, as sourceWords says them; neither form's fields missing. (Turned on
  // 10 December 2026: it held the checkout's form alone.)
  const heldInFull = (source, words) => {
    if (source?.form === "checkout") return typeof source.says === "string" && source.says.trim() !== "" && words === "Made from a checkout, with no frozen snapshot: the engine's source is not named. The package says: Made from a checkout, not from a frozen snapshot: the engine's source is not named by a snapshot's identity, and the run is for development only.";
    if (source?.form === "snapshot") return /^[0-9a-f]{40}$/.test(source.git_revision ?? "") && typeof source.snapshot_name === "string" && source.snapshot_name !== "" && typeof source.clean === "boolean" && words === `Made from a frozen snapshot of revision ${source.git_revision.slice(0, 12)}, “${source.snapshot_name}”, ${source.clean ? "with no change of its own" : "with changes of its own, named by their digest"}.`;
    return false;
  };
  const made = rotor.pkg.source();
  assert.ok(heldInFull(made, sourceWords(made)?.words ?? null), JSON.stringify(made));
  assert.equal(sourceOf(rotor.pkg.manifest).words, sourceWords(made).words);
  // Planted, each failing: a source that names neither form; a checkout's with no words; a snapshot's with no revision,
  // with no name, and with no word of whether it was clean (each read by the reader from a manifest, as the package's is).
  const snapshot = { frozen_snapshot: true, git_revision: "0123456789abcdef0123456789abcdef01234567", clean: true, patch_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", snapshot_manifest_sha256: "a".repeat(64), snapshot_name: "an-invented-snapshot" };
  const read = (source) => packageSourceOf({ provenance: { source } });
  const without = (key) => Object.fromEntries(Object.entries(snapshot).filter(([name]) => name !== key));
  assert.ok(heldInFull(read(snapshot), sourceWords(read(snapshot))?.words ?? null), "a snapshot's source, in full, is held");
  for (const source of [{ frozen_snapshot: "maybe" }, { frozen_snapshot: false }, without("git_revision"), without("snapshot_name"), without("clean")]) assert.equal(heldInFull(read(source), sourceWords(read(source))?.words ?? null), false, JSON.stringify(source));
  // And the forms as read with a field taken away, the words left whole: the check itself holds each field.
  const whole = read(snapshot), wholeWords = sourceWords(whole).words;
  for (const key of ["git_revision", "snapshot_name", "clean"]) assert.equal(heldInFull(Object.fromEntries(Object.entries(whole).filter(([name]) => name !== key)), wholeWords), false, key);
  assert.equal(heldInFull({ form: "checkout" }, sourceWords(made)?.words ?? null), false, "a checkout's form with no words");
  rotor.dispose();

  // A piece named in an entry's words alone is no piece, though the library holds it (apart's one-only names one in its model).
  // That the library holds it is read from the library: were it no longer listed, this would hold nothing, and fails.
  assert.ok(listed(WORDED_PIECE), `the library no longer lists ${WORDED_PIECE}, the piece apart's words name: choose another it holds`);
  const apart = await viewOf(path.join(scratch, "modelled", "apart"));
  const bodyCard = apart.describe("spatial:drag-1:body-0"), body = bodyCard.stated, only = body.find((entry) => entry.id === "one-only");
  assert.deepEqual([only.pieces, only.numbers, only.readsSets, bodyCard.modelled.entries.find((entry) => entry.id === "one-only").fields.find(([name]) => name === "The model")[1].endsWith(WORDED_PIECE)], [[], [], null, true]);
  const worded = body.map((entry) => (entry.id === "one-only" ? { ...entry, pieces: [{ id: WORDED_PIECE, role: "kind", held: true }] } : entry)); // planted: a name read from words
  assert.deepEqual([NEVER.pieceFromWords(apart.arms[0].run, body), NEVER.pieceFromWords(apart.arms[0].run, worded)], [[], ["one-only"]]);
  // The list of what the runs model, by each entry's label, else its id.
  assert.deepEqual(listOf(apart.arms).map((item) => [item.id, item.name]), [["invented", "The invented drive"], ["speed-rule", "speed-rule"], ["one-only", "one-only"], ["two-only", "two-only"]]);
  assert.deepEqual(apart.sections().at(-2).entities.map((item) => item.label.split(":")[0]), ["The invented drive", "speed-rule", "one-only"]);
  apart.dispose();
});

test("what a component reads and sets: only what the package states, each value the reader's at the time shown and the fixture's rule's by hand, the next component that reads what it sets; two models paired by the reader", async () => {
  // The driven shaft: speed = torque / drag, the torque 64 pN nm until it is reversed at 2 s (fixture driven-shaft).
  const shaft = await viewOf(path.join(packages, "driven-shaft"));
  const run = shaft.arms[0].run, entries = partOf(run, { entityId: "shaft-0", trackIds: ["shaft-phase", "shaft-speed", "shaft-work", "shaft-heat", "shaft-torque"], shapeIds: [] }, { label: "Shaft", library: libraryOf(SCENE), who: { entity: "shaft-0" } }).stated;
  const [drive, rule] = entries;
  assert.deepEqual([drive.readsSets.reads.map((item) => item.id), drive.readsSets.sets.map((item) => [item.kind, item.id, item.next.map((next) => next.id)]), rule.readsSets.reads.map((item) => item.id), rule.readsSets.sets.map((item) => item.id)], [["shaft-phase"], [["track", "shaft-torque", ["speed-rule"]], ["track", "shaft-work", []], ["event", "example.torque_set", []]], ["shaft-torque"], ["shaft-speed", "shaft-heat"]]);
  const read = (entry, id, time, side) => [...entry.readsSets.reads, ...entry.readsSets.sets].find((item) => item.id === id).read(time, side);
  // At a saved sample, between two, just before the event and at it: by hand, and the reader's own call. Just before the
  // reversal the speed's sample is missing from the run (the fixture's): no value, and no number for it.
  for (const [time, side, torque, speed] of [[1.25, "at", 64, 64], [1.3, "at", 64, 64], [2, "before", 64, null], [2, "at", -64, -64]]) {
    await run.prepare(time, { side });
    assert.deepEqual([read(rule, "shaft-torque", time, side).value, read(rule, "shaft-speed", time, side).value], [torque, speed], `${time} ${side}`);
    assert.equal(read(rule, "shaft-heat", time, side).value, run.sample("shaft-heat", time, side, { entity: 0 }).value);
  }
  assert.equal(read(rule, "shaft-speed", 2, "before").text, "No value");
  assert.match(read(rule, "shaft-speed", 1.3, "at").title, /^between two saved samples|^held from the sample before/);
  assert.deepEqual([read(drive, "example.torque_set", 2, "before").text, read(drive, "example.torque_set", 2, "at").text], ["None so far (2 in the run)", "“The torque is reversed” at 2 s, the last of 1 so far"]);
  // The other run, drag 2: the same torque, half the speed.
  await shaft.arms[1].run.prepare(1.3, { side: "at" });
  await run.prepare(1.3, { side: "at" });
  assert.equal(readsSetsOf(shaft.arms[1].run, shaft.arms[1].run.modelledEntry("speed-rule"), { entity: "shaft-0" }).sets[0].read(1.3, "at").value, 32);
  // No arrow but what the package states; planted: the rule's work read from its equations' words.
  assert.deepEqual(NEVER.arrowNotStated(run, entries), []);
  const inferred = entries.map((entry) => (entry.id === "speed-rule" ? { ...entry, readsSets: { ...entry.readsSets, reads: [...entry.readsSets.reads, { kind: "track", id: "shaft-work" }] } } : entry));
  assert.deepEqual(NEVER.arrowNotStated(run, inferred), ["speed-rule: reads"]);
  // An entry's card read for no part: a track of one part has its value; with no part, a track of many parts would have none.
  shaft.player.seek(1.3, "at");
  const ruleCard = shaft.describe("spatial-entry:drag-1:speed-rule").modelled.sides;
  assert.deepEqual(ruleCard.map((side) => [side.runId, side.entry.readsSets.sets[0].read(1.3, "at").value, side.entry.numbers.map((item) => item.value)]), [["drag-1", 64, [1, 64]], ["drag-2", 32, [2, 64]]]);
  shaft.dispose();

  // A body among 32 in a medium: what the response reads and sets is this body's own (its place in each track's list);
  // the turning parts' entry reads the drive it sets; a field and an exchange have no one value; this body's own stock.
  const medium = await viewOf(path.join(packages, "bodies-in-medium"));
  const swim = medium.arms[0].run, said = medium.describe("spatial:swimming:body-3").stated;
  await swim.prepare(0.53, { side: "at" });
  const response = said.find((entry) => entry.id === "response"), uptake = said.find((entry) => entry.id === "uptake");
  assert.deepEqual([said.map((entry) => entry.name), response.readsSets.reads.map((item) => [item.id, item.place]), response.readsSets.sets.map((item) => [item.id, item.place, item.next.map((next) => next.id)])], [["invented", "How each body moves", "The response to the level met", "What the bodies take"], [["level-met", 3]], [["drive-setting", 3, ["turning-parts"]], ["example.drive_set", null, []]]]);
  assert.equal(response.readsSets.reads[0].read(0.53, "at").value, swim.sample("level-met", 0.53, "at", { entity: 3 }).value);
  assert.deepEqual(uptake.readsSets.reads.map((item) => [item.kind, item.read(0.53, "at").text]), [["field", "A value at each place: no one value"]]);
  assert.deepEqual(uptake.readsSets.sets.map((item) => [item.id, item.place, item.read(0.53, "at").text.split(":")[0]]), [["uptake", null, "Its rows"], ["level-samples", null, "The field's saved samples"], ["stock", 3, uptake.readsSets.sets[2].read(0.53, "at").text.split(":")[0]]]);
  assert.equal(uptake.readsSets.sets[2].read(0.53, "at").value, swim.sample("stock", 0.53, "at", { entity: 3 }).value);
  // With no part, a track of 32 bodies has no one value, and says so.
  assert.match(readsSetsOf(swim, swim.modelledEntry("response"), null).reads[0].read(0.53, "at").text, /^One value for each of its 32 parts/);
  assert.deepEqual(NEVER.arrowNotStated(swim, said), []);
  medium.dispose();

  // Two models paired by the reader (pkg.modelPairs): the entry's card sets each run's entry of one id under its run's
  // name, as the pairing says; an entry only one run has is that run's alone; the list follows the pairing.
  const compared = await viewOf(path.join(packages, "comparisons"), { compare: "two-models" });
  assert.deepEqual(compared.arms.map((arm) => arm.run.id), ["as-set-0", "with-inertia"]);
  assert.equal(compared.inspector.pairingFor(), null); // asked of the reader: until it answers, each run's entries stand by their ids
  for (let k = 0; k < 50 && !compared.inspector.pairingFor(); k += 1) await pause(2);
  const pairing = compared.inspector.pairingFor(), model = compared.describe("spatial-entry:as-set-0:shaft-model").modelled;
  assert.deepEqual([pairing.comparison, [...pairing.paired], [...pairing.b], model.paired, model.sides.map((side) => [side.runId, side.entry.pieces.map((piece) => piece.id)])], ["two-models", ["invented", "shaft-model"], ["inertia"], "two-models", [["as-set-0", ["example.model.shaft@1"]], ["with-inertia", ["example.model.shaft_with_inertia@1"]]]]);
  assert.deepEqual(compared.describe("spatial-entry:with-inertia:inertia").modelled.sides.map((side) => [side.runId, Boolean(side.entry)]), [["as-set-0", false], ["with-inertia", true]]);
  assert.deepEqual(listOf(compared.arms, pairing).map((item) => [item.id, item.sides.map((side) => Boolean(side.entry))]), [["invented", [true, true]], ["shaft-model", [true, true]], ["inertia", [false, true]]]);
  compared.dispose();
});

test("a turning part's card: its state at the time shown, each the reader's with how it was got and the variant's rule's by hand; the motor at its foot, the viewer's own illustration; the door to the Machines side, from the page's own catalogue", async () => {
  // medium-displays: bodies-in-medium, each entry naming the organism of the viewer's own file, and a rate of each motor
  // (`motor-rate`, 100 cos(pi (n + k) / 5) Hz at the control stream's sample n of part k) placed at `motor` as beads.
  const medium = await viewOf(path.join(packages, "medium-displays"), { species: SCENE.species });
  const run = medium.arms[0].run, model = medium.bodies.of(medium.arms[0])?.model, PART = "body-3-part-1", ID = `spatial:${run.id}:${PART}`, CHOICE = medium.bodies.id;
  assert.ok(model && CHOICE, "it opens drawn by the viewer's model");
  // The part as the run's entry binds it, read from the reader (RunView.bodyModels): its phase track, its state track, and
  // what the entry places at its motor that records it.
  const entry = run.bodyModels().find((one) => one.turning.some((part) => part.entity === PART)), bound = entry.turning.find((part) => part.entity === PART);
  const phase = run.frames.get(bound.frame).frame.phase_attachment.track_id, atMotor = entry.places.filter((item) => item.place === "motor" && run.tracks.get(item.track)?.entities?.includes(PART)).map((item) => item.track);
  const place = (id) => (run.tracks.get(id).entities.length === 1 ? 0 : run.tracks.get(id).entities.indexOf(PART));
  // By hand, the variant's rules: part 2 of body 4 turns 5 turns a second, forward until its body's drive is reversed at
  // 0.875 s; its state is "forward" until then; its motor's rate is 100 cos(pi (n + 16) / 5) Hz, held from sample n of the
  // drives' changes (0, 0.5 + j/8, 1.25 + j/8 and 2 s).
  const changes = [0, 2, ...[0, 1, 2, 3].flatMap((j) => [0.5 + j / 8, 1.25 + j / 8])].sort((a, b) => a - b);
  const byHand = { 0.5: [5 * Math.PI, "forward", 100 * Math.cos((Math.PI * (changes.indexOf(0.5) + 16)) / 5)], 0.53: [5.3 * Math.PI, "forward", 100 * Math.cos((Math.PI * (changes.indexOf(0.5) + 16)) / 5)], "0.875before": [8.75 * Math.PI, "forward", 100 * Math.cos((Math.PI * (changes.indexOf(0.75) + 16)) / 5)], 0.875: [8.75 * Math.PI, "reverse", 100 * Math.cos((Math.PI * (changes.indexOf(0.875) + 16)) / 5)] };
  for (const [time, side, key] of [[0.5, "at", "0.5"], [0.53, "at", "0.53"], [0.875, "before", "0.875before"], [0.875, "at", "0.875"]]) {
    at(medium, time, side);
    await run.prepare(time, { side });
    // The run's own values first; then, where the thread is drawn in its forms (VIEWER_AND_PACKAGER.md, section 19.6), its
    // motor's turning as read from its angle (the run's: forward until the drive's reversal at 0.875 s, the side `before`
    // the limit from the left) and its thread's form, the picture's own, each said as whose it is.
    const card = medium.describe(ID), all = card.turning.state, lines = all.filter((line) => !["sense", "form"].includes(line.role)), shaped = all.filter((line) => ["sense", "form"].includes(line.role));
    assert.deepEqual(lines.map((line) => [line.role, line.id, line.place]), [["angle", phase, place(phase)], ["state", bound.state, place(bound.state)], ...atMotor.map((id) => ["motor", id, place(id)])], `${time} ${side}`);
    await medium.bodies.of(medium.arms[0]).readMotors();
    assert.deepEqual(shaped.map((line) => [line.role, line.label]), [["sense", "the run's"], ["form", "the picture's own"]]);
    assert.equal(shaped[0].read(time, side).value, key === "0.875" ? -1 : 1, `${time} ${side}: the motor's sense, read from its angle`);
    lines.forEach((line) => {
      const said = line.read(time, side), sample = run.sample(line.id, time, side, { entity: line.place });
      assert.equal(said.value, sample.value, `${line.id} at ${time} ${side}: the reader's value`);
      assert.equal(said.title, `${STATUS[sample.status]}${sample.sampleTime !== undefined ? `, saved at ${seconds(sample.sampleTime)}` : ""}`, `${line.id}: how it was got`);
    });
    const [angle, state, rate] = lines.map((line) => line.read(time, side));
    assert.ok(Math.abs(angle.value - byHand[key][0]) < 1e-9 && state.text === byHand[key][1] && Math.abs(rate.value - byHand[key][2]) < 1e-9, `${time} ${side}: by hand`);
  }
  assert.deepEqual(medium.describe(ID).turning.state.filter((line) => !["sense", "form"].includes(line.role)).map((line) => line.read(0.53, "at").title.split(",")[0]), [STATUS.interpolated, STATUS.held, STATUS.held]);

  // How it is modelled stands for a turning part: the run-wide entry and the turning parts' own, each why; the parts' entry
  // reads the drive (a track of the 32 bodies: no one value on a part's card) and sets this part's state at its own place.
  const card = medium.describe(ID), parts = card.stated.find((item) => item.id === "turning-parts");
  assert.deepEqual(card.modelled.entries.map((item) => item.id), ["invented", "turning-parts"]);
  assert.deepEqual([parts.readsSets.reads.map((item) => [item.id, item.place]), parts.readsSets.sets.map((item) => [item.id, item.place, item.read(0.53, "at").value])], [[["drive-setting", null]], [["part-state", place("part-state"), run.sample("part-state", 0.53, "at", { entity: place("part-state") }).value]]]);
  assert.deepEqual([NEVER.pieceFromWords(run, card.stated), NEVER.heldWrongly(new Library(SCENE.laws), card.stated), NEVER.numberNotTheRuns(run, medium.pkg.manifest, card.stated), NEVER.arrowNotStated(run, card.stated)], [[], [], [], []]);

  // The motor at its foot: the viewer's own illustration of the species' machine, from its own file, every size the file's
  // and none the run's; the parts that turn by this part's recorded phase and those that stand, each as the file names it.
  const machine = model.machine, file = JSON.parse(readFileSync(path.join(ROOT, "data", machine.file), "utf8")), labels = new Set(file.parts.map((item) => item.label));
  const motor = card.turning.motor, drawnParts = model.motorParts(PART);
  assert.equal(machine.drawn, true, "the entries name the organism of the viewer's own file: its motor is drawn");
  assert.ok(motor.drawn && motor.words.startsWith(`the viewer's own illustration of ${machine.species.label}'s `) && motor.words.endsWith(", from its own file: every size is the file's and none the run's; what turns turns by this part's recorded phase and by nothing else; the rest stands still.") && motor.words === motorWords(machine), motor.words);
  assert.deepEqual([motor.turning, motor.still], [drawnParts.turning, drawnParts.still]);
  assert.ok(motor.turning.length > 0 && [...motor.turning, ...motor.still].every((label) => labels.has(label)), "each part by its file's own label");

  // The door: the page's own catalogue has the machine (a kind with a machine file whose id is the machine's, listing its
  // species, with a bench of it): a visit to the Machines tab on that bench with the machine chosen.
  const kind = SCENE.catalogue.kinds.find((item) => item.id === machine.id && item.machine_file);
  assert.ok(kind, "the page's catalogue has the machine the species' file names");
  assert.deepEqual([card.turning.door.target, card.turning.door.entry], [machinePageId(kind.id), machine.species.id]);
  const without = (edit) => machineDoor({ ...SCENE.catalogue, kinds: SCENE.catalogue.kinds.map((item) => (item === kind ? edit(item) : item)) }, machine);
  assert.deepEqual([without((item) => ({ ...item, species: item.species.filter((id) => id !== machine.species.id) })), without(({ machine_file: _, ...item }) => item), machineDoor({ ...SCENE.catalogue, benches: {} }, machine), machineDoor(null, machine), machineDoor(SCENE.catalogue, null), machineDoor(SCENE.catalogue, { ...machine, taxon: null })], [null, null, null, null, null, null], "no door where the catalogue has no such machine of the species, no bench of it, or no catalogue, or where the run names no organism");

  // What the view must never draw, on the card's side, each planted. A press on the motor opens the turning part's card,
  // never its body's (planted: the body's card shown for it).
  assert.deepEqual([NEVER.bodyForMotor(run, PART, card), NEVER.bodyForMotor(run, PART, medium.describe(`spatial:${run.id}:${entry.entity}`))], [[], [PART]]);
  // The Machines side never passes for the run's (planted: the door said to open the run's motor; the run's panel answering
  // the machine's id with a card of its own).
  assert.deepEqual(NEVER.machinesAsRuns(medium, card), []);
  const runsDoor = { ...card, turning: { ...card.turning, door: { ...card.turning.door, words: `Open the run's ${machine.label} in Machines`, label: `Open the run's ${machine.label} in Machines` } } };
  const real = medium.inspector.find.bind(medium.inspector);
  medium.inspector.find = (id) => (id === card.turning.door.target ? { id, arm: medium.arms[0], run, label: machine.label, place: () => ({ none: "" }), describe: () => ({ id, label: machine.label, facts: [] }) } : real(id));
  assert.deepEqual([NEVER.machinesAsRuns(medium, runsDoor), NEVER.machinesAsRuns(medium, card)], [["words", "the run's panel"], ["the run's panel"]]);
  medium.inspector.find = real;
  // No size of the machine's file is said as the run's (planted: a part's size from the file put among the numbers as it ran).
  const sized = file.parts.find((item) => Number.isFinite(item.across_nm?.nm));
  const planted = card.stated.map((item) => (item.id === "turning-parts" ? { ...item, numbers: [...item.numbers, { id: "across_nm", label: `${sized.label}, across`, value: sized.across_nm.nm, text: String(sized.across_nm.nm), unit: "nm", source: "the machine's file" }] } : item));
  assert.deepEqual(NEVER.numberNotTheRuns(run, medium.pkg.manifest, planted), ["turning-parts"]);
  medium.dispose();

  // A body whose entry names no organism, drawn by the viewer's model only by the visitor's choice: no motor, the card says
  // why in the model's words, and no door to the Machines side (its machine is no organism's of the run's); a body drawn
  // with its own shapes has no turning lines at all.
  const chosen = await viewOf(path.join(packages, "bodies-in-medium"), { species: SCENE.species });
  assert.equal(chosen.bodies.id, null);
  assert.equal(chosen.describe(ID).turning, undefined, "drawn with its own shapes, a part is no model's");
  chosen.setBody(CHOICE);
  const unnamed = chosen.describe(ID).turning, why = chosen.bodies.of(chosen.arms[0]).model.machine;
  assert.ok(unnamed && why.drawn === false && why.taxon === null && unnamed.motor.drawn === false && unnamed.motor.words.startsWith("No motor is drawn at its foot: ") && unnamed.motor.words.includes(String(why.why).slice(1, 40)) && unnamed.door === null, JSON.stringify({ motor: unnamed?.motor, door: unnamed?.door }));
  chosen.dispose();
});

test("the view reads the reader's calls, and holds no workaround of its own for them", () => {
  // The provenance's forms and the entries that apply are the reader's (src/spatial/modelled.js); the view reads neither
  // the run's physical approximations nor the manifest's provenance itself.
  for (const file of ["spatial_modelled.js", "spatial_inspector.js", "spatial_card.js"]) {
    const code = readFileSync(path.join(ROOT, "src", "lenses", file), "utf8").replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, ""); // its code, not its words
    assert.doesNotMatch(code, /\.physical_approximation\b|provenance\??\.source|\.view\?*\.detail\?*\.physical/, file);
  }
});
