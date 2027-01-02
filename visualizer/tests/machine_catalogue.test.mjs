// The Machines catalogue (schema/MACHINE_CATALOGUE.md): the generated file is what its tool
// writes; every entry says only what its records give; the view lays it out at one scale and
// draws it within a ceiling; and the page offers it second among the tabs.
//
//   node --test tests/machine_catalogue.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { FINE_BUDGET, ROOT } from "../tools/lib/build_page.mjs";
import { Catalogue, CATALOGUE_FORMAT, pageId, kindOf, byFamily } from "../src/lenses/machines_data.js";
import { describe, describePart, sections, doorsFor, doorWords, textSections, textDescribe, present, recordLines, levelsOf, lookedFor, sizeWords, organelleSizeWords } from "../src/lenses/machines_card.js";
import { Library } from "../src/lenses/laws_data.js";
import { NOT_STATED, signWords, standingOf } from "../src/lenses/laws_standing.js";
import { layoutOf, shapeOf, shelfCeiling, UNIT_NM, CARD, CEILING, TRAY } from "../src/lenses/machines_layout.js";
import { SIMPLE, simpleModel, drawnSize, costOf } from "../src/lenses/machines_shelf.js";
import { SHAPE_PACK_FORMAT } from "../src/lenses/machine_shape.js";
import { MachinesLens, MARKS, GROUP_HUE, MACHINES_LOOK } from "../src/lenses/machines.js";
import { MACHINES_LEVELS, oneSided, SURFACES } from "../src/lenses/machines_levels.js";
import { lampsOf } from "../src/core/shadow.js";
import { ringGeometry } from "../src/lenses/machine_parts.js";
import { MACHINES_CSS } from "../src/lenses/machines_styles.js";
import { organelles as organellesOfCell } from "../src/lenses/cell_structures.js";

const read = (file) => JSON.parse(readFileSync(path.join(ROOT, file), "utf8"));
// The catalogue's core (what the page carries) and its species' benches (read beside the page), read together here.
const core = read("data/catalogue/catalogue.json");
const benchOf = (species) => read(`data/catalogue/benches/${species}.json`);
const raw = { ...core, entries: Object.keys(core.benches).flatMap((species) => benchOf(species).entries), by_protein: Object.fromEntries(Object.keys(core.benches).map((species) => [species, benchOf(species).by_protein])), none_found: Object.fromEntries(Object.keys(core.benches).map((species) => [species, benchOf(species).none_found || []])), organelles: Object.keys(core.benches).flatMap((species) => benchOf(species).organelles || []) };
const overlay = read("data/catalogue/overlay.json");
// The page carries the Laws library's list beside the catalogue (with the engine's standing file in it), as tools/lib/build_page.mjs makes it.
const scene = { ...read("data/architecture/architecture.scene.json"), catalogue: raw, laws: read("data/laws/pieces.json") };
const motor = read("data/machines/ecoli.flagellar-motor.json");
const catalogue = new Catalogue(raw, scene);
const SPECIES = [...new Set([...raw.entries.map((entry) => entry.species), ...(scene.proteins.atlases || []).map((atlas) => atlas.id)])];
/** A word of a status the record has not given: none may stand on the page for a machine (D209). */
const CLAIMED = /(?<!not |no )\b(modelled|modeled|qualified|judged|designed|simulated)\b/i;
/** A panel's words (as JSON) with how its laws stand set apart: a law's level, with its scope and record, in the one resolver's
 * words (src/lenses/laws_standing.js), is the engine's standing file's, as a record's words are the record's (17 December 2026). */
const apart = (text, item) => (item?.kind ? recordLines(catalogue, item, scene) : []).flatMap((line) => line.standings || []).map(({ said }) => said && JSON.stringify(said.words).slice(1, -1)).filter(Boolean).reduce((out, said) => out.split(said).join(""), text);
/** A catalogue in which the thale cress has no size in hand (no species has none since 17 November 2026): the all-cards case. */
const bare = { ...raw, entries: raw.entries.map((entry) => (entry.species === "thalecress" ? { ...entry, size: undefined } : entry)), unit_sizes: { ...raw.unit_sizes, species: raw.unit_sizes.species.filter((value) => value !== "thalecress") } };
const bareScene = { ...scene, catalogue: bare };
/** The catalogue's copy of a source of a species' own scan that is not permissive (CDD): it stands only as the species' scan record carries it, with the
 * record's terms and class (`gathered:<species>:scan_<key>`); tests/licence_classes.test.mjs holds that record against its register DECIDED. */
function scanCopy(key, source) {
  const [, species, own] = /^gathered:([^:]+):scan_(\w+)$/.exec(key) || [];
  const record = species && read("data/catalogue/gather.json").species[species]?.atlas?.scan?.record;
  const held = record ? read(record).sources?.[own] : null;
  return Boolean(held && held.licence === source?.licence && held.class === source?.class);
}

test("the catalogue is what its tool writes, from the files it names", () => {
  // The core and every bench are what the tool writes (`--check`), and together they are its whole catalogue.
  execFileSync("python3", [path.join(ROOT, "tools", "build_catalogue.py"), "--check"], { cwd: ROOT, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
  const written = execFileSync("python3", [path.join(ROOT, "tools", "build_catalogue.py"), "--out", "-"], { cwd: ROOT, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], maxBuffer: 64 * 1024 * 1024 });
  const whole = JSON.parse(written);
  assert.deepEqual(whole.entries, raw.entries);
  assert.deepEqual(whole.by_protein, raw.by_protein);
  assert.equal(raw.format, CATALOGUE_FORMAT);
  assert.ok(!/\d{2}:\d{2}:\d{2}/.test(written), "no clock time: the same inputs give the same bytes");
  for (const file of raw.made.from) assert.ok(readFileSync(path.join(ROOT, file)), file);
});

test("each entry is a kind of the catalogue, once for its species, and a machine with a closer view keeps that view's id", () => {
  const kinds = new Set(raw.kinds.map((kind) => kind.id));
  const seen = new Set();
  for (const entry of raw.entries) {
    assert.ok(kinds.has(entry.id), entry.id);
    assert.ok(!seen.has(`${entry.species}:${entry.id}`), `${entry.species} lists ${entry.id} twice`);
    seen.add(`${entry.species}:${entry.id}`);
    assert.ok(raw.groups.some((group) => group.id === raw.kinds.find((kind) => kind.id === entry.id).group));
    if (entry.closer) assert.equal(entry.closer.file, `machines/${entry.species}.${entry.id}.json`);
  }
  assert.equal(pageId("flagellar-motor"), `machine:${motor.id}`, "one machine, one identity: the catalogue's id is its closer view's");
  assert.equal(kindOf("machine:flagellar-motor:c-ring"), "flagellar-motor");
});

test("the Physarum bench links every archived experiment and attributes each resolved chain", () => {
  const { entries, by_protein } = benchOf("physarum");
  const records = entries.flatMap((entry) => entry.structures.map((row) => row.id));
  assert.equal(entries.length, 9);
  assert.equal(records.length, 74);
  assert.equal(new Set(records).size, 74);
  for (const entry of entries) {
    assert.equal(entry.size.surface.entry, entry.structures[0].id);
    assert.ok(entry.size.chains.every((chain) => chain.organism));
    const panel = describe(catalogue, "physarum", pageId(entry.id));
    const archive = panel.sections.find((section) => section.title === "Experimental structures");
    assert.equal(archive.items.length, entry.structures.length);
    assert.equal(archive.items[0].links[0].url, `https://www.rcsb.org/structure/${entry.size.surface.entry}`);
  }
  const id = pageId("actin-fragmin-complex");
  assert.ok(catalogue.passes(catalogue.item("physarum", id), "9L2N"));
  const complex = catalogue.item("physarum", id);
  assert.deepEqual(complex.size.chains.map((chain) => [chain.organism, chain.protein]).sort(), [["Gallus gallus", "P68139"], ["Physarum polycephalum", "Q94707"]]);
  const chicken = complex.size.chains.find((chain) => chain.protein === "P68139");
  const panel = describePart(catalogue, "physarum", id, chicken.id);
  assert.ok(panel.facts.some(([key, value]) => key === "Source organism" && value === "Gallus gallus"));
  assert.ok(!panel.doors.some((door) => door.lens === "proteins"));
  assert.equal(by_protein.P68139, undefined);
  assert.deepEqual(by_protein.P08053, [["myosin-ii-regulatory-domain", "deposited chain"]]);
});

test("every number stands on a permissive source the entry names, and a size is its species file's own, never a second number", () => {
  for (const entry of raw.entries) {
    for (const block of [entry.count, entry.size, entry.named].filter(Boolean)) {
      for (const key of block.sources || []) assert.ok(raw.sources[key]?.class === "permissive" || scanCopy(key, raw.sources[key]), `${entry.species} ${entry.id}: ${key}`);
    }
    if (entry.count) assert.ok(entry.count.sources.length && /\d/.test(entry.count.text), `${entry.species} ${entry.id}: a count with its sources`);
    if (entry.size?.shape === "rod") assert.ok(entry.size.long_nm.every((n) => entry.size.text.includes(String(n))), `${entry.species} ${entry.id}`);
    // A measured size is the species file's own statement of the part where it has one, else the viewer's measure that the
    // overlay names: the same numbers, from the tool's own output, never a second number beside the species file's.
    if (entry.size?.shape === "measured") {
      // The part of its cell that the overlay names for this machine (the ribosome's `cell.parts.ribosome`), where it names one.
      const named = overlay.species[entry.species]?.find((item) => item.kind === entry.id)?.size?.part;
      const part = named ? read(`data/species/${entry.species}.json`).cell.parts?.[named] : null;
      if (entry.size.from.startsWith("cell.parts.")) assert.deepEqual(entry.size.whole.across_nm, part.across_nm, `${entry.species} ${entry.id}`);
      else {
        assert.ok(!part, `${entry.species} ${entry.id}: the species' file states the part, so the overlay's measure is not to be read`);
        const record = read(entry.size.from);
        assert.equal(record.tool, "tools/measure_particle.py");
        assert.deepEqual(entry.size.whole.across_nm, record.measured[entry.size.entry].whole.across_nm);
        const measured = record.measured[entry.size.entry], named = measured.parts || measured;
        for (const body of entry.size.parts) assert.deepEqual([body.across_nm, body.centre_nm, body.axes], [named[body.id].across_nm, named[body.id].centre_nm, named[body.id].axes], body.id);
        for (const body of entry.size.chains || []) assert.ok(measured.chains.some((chain) => `chain-${chain.chain}` === body.id && chain.across_nm.join() === body.across_nm.join()), body.id);
      }
      // Its sources hold the structure it is measured from (an entry of the Protein Data Bank, CC0); a paper beside it (one a
      // species' file cites for what it says of the part) is permissive, as every source above.
      assert.ok(entry.size.sources.some((key) => /^CC0\b/.test(raw.sources[key].licence)), `${entry.species} ${entry.id}: a structure of the Protein Data Bank (CC0) among its sources`);
      assert.match(entry.size.says, /viewer's own measure|viewer's own/, "the size says it is the viewer's measure");
    }
  }
  // The overlay holds no size of its own: a size is read from a species' fact, from a part of its cell, from the held file (a paper
  // under a non-commercial licence, which the tool checks the drawn size against: data/catalogue/held_sizes.json), or from a general
  // figure or a relative's size, which its own words say it is (`general_figures`, 22 December 2026; `relatives_sizes`, 23 December).
  for (const list of Object.values(overlay.species)) for (const item of list) if (item.size) assert.ok(item.size.part || item.size.fact || item.size.held || overlay.general_figures[item.size.figure]?.sources.length || overlay.relatives_sizes?.[item.size.relative]?.sources.length || overlay.measures[item.size.measure], JSON.stringify(item.size));
  assert.ok(!JSON.stringify(overlay).includes("across_nm"), "no width is written in the overlay");
});

test("each machine the engine declares is said as its machines manifest gives it, on the bench and on the map, and FR-13's own machine is said not to be built", () => {
  // The manifest (data/engine/machines.json, cells.machines_manifest@1) is the engine's own list, copied byte for byte: every machine
  // it lists is on the bench in one line of one kind, on the map in the part that kind's record names, and in the two parts on
  // FR-13's machines. The row finds each by the manifest's ID, and one it does not find is a fault, never a pass. Two since
  // 23 December 2026 (D547), three since 25 December (D561): each is read in its own words, on the map from its ID to the next
  // machine's, never in another's.
  const manifest = read("data/engine/machines.json"), map = read("data/architecture/architecture.scene.json");
  const FR13 = "None of them is FR-13's own machine, which is planned and not built";
  const faults = ({ machines, catalogue: made, entities }) => {
    const out = [], part = (id) => entities.find((entity) => entity.id === id), shown = new Catalogue(made, scene);
    if (!machines.length) out.push("the manifest lists no machine");
    const own = (said, id) => said.slice(said.indexOf(id) < 0 ? said.length : said.indexOf(id), Math.min(said.length, ...machines.map((machine) => said.indexOf(machine.id)).filter((at) => at > said.indexOf(id))));
    for (const machine of machines) {
      const level = machine.standing?.status, words = level && `${level} · Scope, in the engine's words: ${machine.standing.scope} · Its record: `;
      const on = made.kinds.flatMap((kind) => kind.records.filter((line) => made.records[line.machine]?.machine === machine.id).map((line) => ({ kind, line, record: made.records[line.machine] })));
      if (on.length !== 1) { out.push(`${machine.id}: ${on.length} lines on the bench`); continue; }
      const [{ kind, line, record }] = on, item = SPECIES.flatMap((species) => shown.of(species)).find((entry) => entry.kind?.id === kind.id);
      const lines = item ? recordLines(shown, item, scene) : [], panelLine = lines.find((entry) => entry.machine === machine.id), asks = lines.find((entry) => entry.label.startsWith("FR-13"));
      if (!panelLine) { out.push(`${machine.id}: its panel does not say it`); continue; }
      if (JSON.stringify([record.declared.standing, record.declared.revision, record.path]) !== JSON.stringify([machine.standing, manifest.revision, machine.module_path])) out.push(`${machine.id}: the record's copy is not the manifest's`);
      if (!level || !panelLine.lines[1].startsWith(`${machine.id} · ${words}`)) out.push(`${machine.id}: its standing is not said as the manifest gives it`);
      if (!new RegExp(`none is built yet\\. The machine the engine declares, ${machine.id.replace(/[.]/g, "\\.")} `).test(asks?.lines[0] || "")) out.push(`${machine.id}: FR-13's line does not say that its own machine is not built`);
      // The pieces: every one the builders run, and the one whose role the manifest calls paused, which they refuse.
      const paused = machine.bound_pieces.filter((piece) => /^paused_/.test(piece.role)), run = machine.bound_pieces.filter((piece) => !/^paused_/.test(piece.role));
      const COUNT = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight"], box = part(record.map_part);
      if (!box) { out.push(`${machine.id}: the map has no part ${record.map_part}`); continue; }
      for (const [where, whole] of [["the bench", line.says], ["the map", box.plain]]) {
        const said = own(whole, machine.id);
        if (!said.includes(machine.id) || !said.includes(machine.representation.replaceAll("_", " "))) out.push(`${where} does not say ${machine.id} and its form`);
        if (!new RegExp(`\\bnames ${COUNT[machine.bound_pieces.length]}\\b[^.;:]* pieces\\b|\\bnames ${COUNT[machine.bound_pieces.length]} pieces\\b`).test(said) || !new RegExp(`\\b${COUNT[run.length]} of (the ${COUNT[machine.bound_pieces.length]}|them) run through its builders`).test(said)) out.push(`${where} does not say that ${COUNT[run.length]} of its ${COUNT[machine.bound_pieces.length]} pieces run through its builders`);
        if (paused.length && !/paused \(D268\), and the builders refuse the cycle/.test(said)) out.push(`${where} does not say that the builders refuse ${paused[0].id}`);
        if (!/not qualified/.test(said) || !/no pre-registered( biological)? comparison yet/.test(said)) out.push(`${where} does not say what its standing leaves out`);
        if (!/the machine that FR-13 (asks for|plans)[^.]*not built/.test(whole)) out.push(`${where} does not say that FR-13's own machine is not built`);
      }
      for (const id of ["models.machines", "cap.machines"]) {
        const at = part(id);
        if (at?.status !== "planned" || !at.plain.includes(FR13) || !at.plain.includes(`${machine.id}, ${level} and not qualified`)) out.push(`${id} does not say both halves`);
      }
    }
    return out;
  };
  const real = { machines: manifest.machines, catalogue: raw, entities: map.entities };
  const ATP = "cells.machine.atp_synthase@1", MOTOR = "cells.machine.bacterial_flagellar_motor@1", OXIDASE = "cells.machine.quinol_oxidase@1", KIND = { [ATP]: "atp-synthase", [MOTOR]: "flagellar-motor", [OXIDASE]: "cytochrome-bo3" };
  assert.deepEqual(manifest.machines.map((machine) => machine.id), [ATP, MOTOR, OXIDASE], "the machines this row reads");
  assert.equal(manifest.format, "cells.machines_manifest@1");
  assert.equal(manifest.revision, read("data/engine/declarations.json").revision, "the machines file is of the same export as the declarations");
  assert.deepEqual(faults(real), []);
  // Planted, each caught, on each of the machines: another ID in the manifest, another level there or none, a piece more, its
  // line on the bench taken away, the words of either view on the pieces and on FR-13's half; then what one machine alone has,
  // and what is the row's own. FR-13 does not name the oxidase, so its line says of FR-13's machines that none, of any kind, is built.
  const planted = (change) => { const copy = structuredClone(real); change(copy); return faults(copy); };
  const machineOf = (copy, id) => copy.machines.find((machine) => machine.id === id), kindOfIt = (copy, id) => copy.catalogue.kinds.find((kind) => kind.id === KIND[id]), lineOfIt = (copy, id) => kindOfIt(copy, id).records.find((line) => line.machine), entity = (copy, id) => copy.entities.find((item) => item.id === id);
  const swap = (at, key, from, to) => { assert.ok(at[key].includes(from), `the plant finds ${from}`); at[key] = at[key].replace(from, to); };
  const PLANTS = {
    "a machine that nothing shows": [(copy) => { copy.machines.push({ ...copy.machines[0], id: "cells.machine.planted@1" }); }, /planted@1: 0 lines/],
    "an empty manifest": [(copy) => { copy.machines = []; }, /lists no machine/],
    "the map's part gone": [(copy) => { copy.entities = copy.entities.filter((item) => item.id !== "models.declared_machines"); }, /the map has no part/],
    "FR-13's part said to be built": [(copy) => swap(entity(copy, "models.machines"), "plain", FR13, "Each is FR-13's own machine"), /models\.machines does not say both halves/],
    "Scope's machines said to be landed": [(copy) => { entity(copy, "cap.machines").status = "guarded"; }, /cap\.machines does not say both halves/],
    "the sixth piece of the synthase run": [(copy) => { machineOf(copy, ATP).bound_pieces.find((piece) => /^paused_/.test(piece.role)).role = "cycle"; }, /six of its six pieces/],
    "the bench silent on the refused cycle": [(copy) => swap(lineOfIt(copy, ATP), "says", ", and the builders refuse the cycle", ""), /the bench does not say that the builders refuse/],
    "a piece of the motor paused": [(copy) => { machineOf(copy, MOTOR).bound_pieces[1].role = "paused_serial_law"; }, /four of its five pieces/],
  };
  const SAID = { [ATP]: { run: "five", of: "six", bench: ["five of the six run", "six of the six run"], map: ["and five of them run", "and all of them run"], more: "seven" }, [MOTOR]: { run: "five", of: "five", bench: ["all five of them run", "four of them run"], map: ["all five of them run", "four of them run"], more: "six" }, [OXIDASE]: { run: "four", of: "four", bench: ["all four of them run", "three of them run"], map: ["all four of them run", "three of them run"], more: "five", fr13: ["Nor is it the machine that FR-13 asks for of any kind, one in three layers, which is not built (D209, below).", "It is the machine that FR-13 asks for."] } };
  for (const id of [ATP, MOTOR, OXIDASE]) {
    const name = id.replace("cells.machine.", ""), exactly = id.replace(/[.]/g, "\\."), said = SAID[id];
    Object.assign(PLANTS, {
      [`${name}: another ID`]: [(copy) => { machineOf(copy, id).id = id.replace("@1", "@2"); }, new RegExp(`${exactly.replace("@1", "@2")}: 0 lines on the bench`)],
      [`${name}: another level`]: [(copy) => { machineOf(copy, id).standing.status = "qualified"; }, new RegExp(`${exactly}: its standing is not said`)],
      [`${name}: no level`]: [(copy) => { machineOf(copy, id).standing = null; }, new RegExp(`${exactly}: its standing is not said`)],
      [`${name}: a piece more`]: [(copy) => { machineOf(copy, id).bound_pieces.push({ id: "cells.binding.planted@1", role: "binding" }); }, new RegExp(`its ${said.more} pieces`)],
      [`${name}: the bench's line gone`]: [(copy) => { kindOfIt(copy, id).records = kindOfIt(copy, id).records.filter((line) => !line.machine); }, new RegExp(`${exactly}: 0 lines on the bench`)],
      [`${name}: the bench on its pieces`]: [(copy) => swap(lineOfIt(copy, id), "says", ...said.bench), new RegExp(`the bench does not say that ${said.run} of its ${said.of}`)],
      [`${name}: the bench silent on its form`]: [(copy) => swap(lineOfIt(copy, id), "says", machineOf(copy, id).representation.replaceAll("_", " "), "machine"), new RegExp(`the bench does not say ${exactly} and its form`)],
      [`${name}: the bench saying it is FR-13's`]: [(copy) => swap(lineOfIt(copy, id), "says", ...(said.fr13 || ["It is not the machine that FR-13 asks for, which is not built (D209, below).", "It is the machine that FR-13 asks for."])), /the bench does not say that FR-13's/],
      [`${name}: the map on its pieces`]: [(copy) => swap(entity(copy, "models.declared_machines"), "plain", ...said.map), new RegExp(`the map does not say that ${said.run} of its ${said.of}`)],
      [`${name}: the map saying it is qualified`]: [(copy) => { const at = entity(copy, "models.declared_machines"), from = at.plain.indexOf(id); at.plain = at.plain.slice(0, from) + at.plain.slice(from).replace("it is not qualified", "it is qualified"); }, /the map does not say what its standing leaves out/],
      [`${name}: Scope saying it is qualified`]: [(copy) => swap(entity(copy, "cap.machines"), "plain", `${id}, landed and not qualified`, `${id}, qualified`), /cap\.machines does not say both halves/],
    });
  }
  assert.equal(Object.keys(PLANTS).length, 8 + 3 * 11);
  for (const [name, [change, caught]] of Object.entries(PLANTS)) assert.ok(planted(change).some((fault) => caught.test(fault)), `${name}: ${JSON.stringify(planted(change))}`);
  // No species' own synthase is said to be modelled, and none of the four reference preparations is said to be a bench's.
  for (const species of SPECIES.filter((id) => catalogue.item(id, "machine:atp-synthase"))) assert.match(recordLines(catalogue, catalogue.item(species, "machine:atp-synthase"), scene).find((line) => line.machine).lines[0], /It is no bench species' own synthase: its four reference preparations, .+, give only how many protons go with each ATP/, species);
  // Nor is any species' own flagellar motor: every bench that holds one says whose the preparations are, by the manifest's own list,
  // that the one in E. coli is a chimera with another bacterium's kind of stator, and that no bench species' motor is among them.
  const benchesOf = SPECIES.filter((id) => catalogue.item(id, "machine:flagellar-motor"));
  assert.ok(benchesOf.includes("ecoli"), "a bench with a flagellar motor is read");
  for (const species of benchesOf) {
    const [says] = recordLines(catalogue, catalogue.item(species, "machine:flagellar-motor"), scene).find((line) => line.machine).lines;
    assert.match(says, /It is no bench species' own motor: its four reference preparations, .+, give only which ion drives the motor and how many steps make a turn/, species);
    assert.match(says, /a chimera in E\. coli that carries sodium-driven stator parts on a single stator.+ The chimera is not E\. coli's own motor, which protons drive\./, species);
    const organisms = manifest.machines.find((machine) => machine.id === MOTOR).identity.preparations.map((preparation) => preparation.organism.replace("Escherichia", "E."));
    assert.equal(organisms.length, 4);
    for (const organism of organisms) assert.ok(says.includes(organism), `${species}: ${organism}`);
  }
  // The oxidase's line stands on the benches that hold cytochrome bo3, and one of its preparations is E. coli's own: the line gives the
  // count of protons the manifest gives for it and nothing more, names the others' organisms, and says that the enzyme itself is not
  // modelled. Planted: another count in the manifest, a rate given there, an organism unsaid, and the enzyme said to be modelled.
  const preparations = manifest.machines.find((machine) => machine.id === OXIDASE).identity.preparations;
  const saysCount = (says, of) => {
    const bo3 = of.find((preparation) => preparation.preparation_id === "ecoli_cytochrome_bo3");
    return bo3?.organism === "Escherichia coli" && of.length === 4 && of.every((preparation) => preparation.parameter_status === "stoichiometry_only" && says.includes(preparation.organism.replace("Escherichia", "E.")))
      && says.includes(`One of its four reference preparations is E. coli's own cytochrome bo3. It gives how many protons cross the membrane for each O2, ${bo3.stoichiometry.n_H}, and nothing of the enzyme's rates, which are a user's to declare: E. coli's cytochrome bo3 itself is not modelled.`);
  };
  const benchesOfOxidase = SPECIES.filter((id) => catalogue.item(id, "machine:cytochrome-bo3"));
  assert.deepEqual(benchesOfOxidase, ["ecoli"], "the benches whose oxidase the line speaks of");
  const [oxidaseSays] = recordLines(catalogue, catalogue.item("ecoli", "machine:cytochrome-bo3"), scene).find((line) => line.machine).lines;
  assert.ok(saysCount(oxidaseSays, preparations), oxidaseSays);
  const changed = (change) => { const copy = structuredClone(preparations); change(copy); return copy; };
  for (const [says, of] of [[oxidaseSays, changed((list) => { list[0].stoichiometry.n_H = 4; })], [oxidaseSays, changed((list) => { list[0].parameter_status = "calibrated"; })], [oxidaseSays.replace("Mycobacterium tuberculosis", "a bacterium"), preparations], [oxidaseSays.replace("itself is not modelled", "itself is modelled"), preparations]]) assert.ok(!saysCount(says, of));
  // The sentence follows from the record: another machine, of a kind the record gives one, needs no code; and a record without
  // the manifest's words, or one that does not run, is not said, and FR-13's line keeps its older words.
  const record = raw.records[lineOfIt(real, ATP).machine];
  const other = (id, declared) => new Catalogue({ ...raw, records: { ...raw.records, planted: { ...record, machine: "cells.machine.planted@1", declared } }, kinds: raw.kinds.map((kind) => (kind.id === id ? { ...kind, records: [{ machine: "planted", label: "The machine the engine declares", says: "Planted." }, ...kind.records.filter((line) => !line.machine)] } : kind)) }, scene);
  const linesOf = (made, species, id) => recordLines(made, made.item(species, `machine:${id}`), scene);
  const second = linesOf(other("proteasome", record.declared), "human", "proteasome");
  assert.equal(second[0].machine, "cells.machine.planted@1");
  assert.match(second.find((line) => line.label.startsWith("FR-13")).lines[0], /^It names the proteasome among the machines it asks for\. .+ none is built yet\. The machine the engine declares, cells\.machine\.planted@1 \(its form: aggregate cycle\), is not such a machine\.$/);
  for (const declared of [undefined, { ...record.declared, runnable: false }]) {
    const lines = linesOf(other("atp-synthase", declared), "human", "atp-synthase");
    assert.ok(!lines.some((line) => line.machine));
    assert.equal(lines.find((line) => line.label.startsWith("FR-13")).lines[0], "It names the ATP synthase among the machines it asks for, and no model of the machine itself is built yet.");
  }
  // The bench's own card: nothing drawn is a machine of the engine, and each declared one by its ID, told of in a panel where the
  // bench holds its kind. Planted: a bench without the kind, one machine more, one alone, and none declared.
  const cardOf = (id, made = scene) => lensFor(id, { raw: made }).lens.chrome().card.text;
  const holds = (id, kind) => (catalogue.item(id, `machine:${kind}`) ? `which the panel of the ${{ "atp-synthase": "ATP synthase", "flagellar-motor": "flagellar motor", "cytochrome-bo3": "Cytochrome bo3 oxidase" }[kind]} tells of` : "of a kind this bench does not hold");
  const DECLARES = (id) => `Nothing drawn here is a machine of the engine. The engine declares three runnable machines: ${ATP} (its form: aggregate cycle), ${holds(id, "atp-synthase")}; ${OXIDASE} (its form: aggregate cycle), ${holds(id, "cytochrome-bo3")}; ${MOTOR} (its form: overdamped ion rotary motor), ${holds(id, "flagellar-motor")}.`;
  const plain = SPECIES.filter((id) => !raw.benches[id]?.structures);
  for (const id of plain) assert.ok(cardOf(id).includes(DECLARES(id)), `${id}: ${cardOf(id)}`);
  for (const kind of Object.values(KIND)) assert.ok(plain.some((id) => catalogue.item(id, `machine:${kind}`)) && plain.some((id) => !catalogue.item(id, "machine:flagellar-motor")), `a bench with the ${kind} is among them, and one without a flagellar motor`);
  for (const id of SPECIES) assert.doesNotMatch(cardOf(id), /No machine here is in the engine/, id);
  const without = (records, kinds = raw.kinds) => ({ ...scene, catalogue: { ...raw, records, kinds } });
  assert.match(cardOf("human", without({ ...raw.records, planted: { ...record, machine: "cells.machine.planted@1" } }, raw.kinds.map((kind) => (kind.id === "chemoreceptor-array" ? { ...kind, records: [...kind.records, { machine: "planted", label: "The machine the engine declares", says: "Planted." }] } : kind)))), /The engine declares four runnable machines: .*cells\.machine\.planted@1 \(its form: aggregate cycle\), of a kind this bench does not hold/);
  const undeclared = (...ids) => ({ ...raw.records, ...Object.fromEntries(ids.map((id) => [lineOfIt(real, id).machine, { ...raw.records[lineOfIt(real, id).machine], declared: undefined }])) });
  assert.match(cardOf("human", without(undeclared(ATP, OXIDASE))), /The engine declares one runnable machine: cells\.machine\.bacterial_flagellar_motor@1 \(its form: overdamped ion rotary motor\), of a kind this bench does not hold\./);
  assert.match(cardOf("human", without(undeclared(ATP, MOTOR, OXIDASE))), /No machine here is in the engine\./);
  // FR-13's status names the three layers for these kinds alone: every other machine keeps the plain one, no machine model at all.
  for (const species of SPECIES) for (const item of catalogue.of(species).filter((one) => one.kind)) {
    const asked = recordLines(catalogue, item, scene).find((line) => line.label.startsWith("FR-13"));
    if (asked) assert.equal(asked.detail, Object.values(KIND).includes(item.kind.id) ? "No three-layer machine model of its own yet (D209)" : "No machine model of its own yet (D209)", `${species} ${item.id}`);
  }
  // The panel has a way to the map's part and a chip that says no level.
  const panel = describe(catalogue, "human", "machine:atp-synthase", { scene });
  assert.deepEqual(panel.related, [{ title: "On the Engine view", ids: [record.map_part] }]);
  assert.ok(panel.chips.some((chip) => chip.label === "The engine declares one: aggregate cycle, not this drawing"));
  const own = describe(catalogue, "ecoli", "machine:flagellar-motor", { scene });
  assert.deepEqual(own.related, [{ title: "On the Engine view", ids: [record.map_part] }]);
  assert.ok(own.chips.some((chip) => chip.label === "The engine declares one: overdamped ion rotary motor, not this drawing"));
  // The tool refuses the faults where the overlay is written; it asks nothing of one machine that it does not ask of another.
  const refusals = (kind, lines, records) => JSON.parse(execFileSync("python3", ["-I", "-c", `import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import build_catalogue as b; standing = json.load(open(sys.argv[2]))["standing"]; machines = b.declared_machines(Path(sys.argv[3])); records, lines = json.loads(sys.argv[4]); print(json.dumps([b.record_line_problem(sys.argv[5], line, records, standing, machines) for line in lines]))`, path.join(ROOT, "tools"), path.join(ROOT, "data", "laws", "pieces.json"), path.join(ROOT, "data", "engine", "machines.json"), JSON.stringify([records, lines]), kind], { encoding: "utf8" }));
  const turns = lineOfIt(real, MOTOR);
  const wrong = refusals("flagellar-motor", [turns, { ...turns, says: turns.says.replace(MOTOR, "a machine") }, { ...turns, says: turns.says.replace("overdamped ion rotary motor", "motor") }, { ...turns, says: turns.says.replace("is not qualified", "is established") }, { ...turns, status: "Landed" }], overlay.records);
  assert.equal(wrong[0], null);
  for (const [at, pattern] of [/does not say 'cells\.machine\.bacterial_flagellar_motor@1'/, /does not say 'overdamped ion rotary motor'/, /says 'established'/, /gives no status of its own/].entries()) assert.match(wrong[at + 1] || "accepted", pattern);
  const says = lineOfIt(real, ATP), cases = [says, { ...says, status: "Landed" }, { ...says, ref: "d209" }, { ...says, machine: "d209" }, { ...says, machine: "short" }, { ...says, machine: "moved" }, { ...says, machine: "unlisted" }, { ...says, says: says.says.replace(record.machine, "a machine") }, { ...says, says: says.says.replace("aggregate cycle", "machine") }, { ...says, says: `${says.says} It was judged negative.` }, { ...says, says: says.says.replace("is not qualified", "is qualified") }, says.machine];
  const refused = refusals("atp-synthase", cases, { ...overlay.records, short: { ...record, revision: "d2118347b" }, moved: { ...record, path: "src/cells/machines/registry.py" }, unlisted: { ...record, machine: "cells.machine.planted@1" } });
  assert.equal(refused[0], null);
  for (const [at, pattern] of [/gives no status of its own/, /names one record/, /is not a record of the overlay that names a declared machine/, /is not a record of the overlay/, /lists no runnable machine/, /lists no runnable machine cells\.machine\.planted@1/, /does not say 'cells\.machine\.atp_synthase@1'/, /does not say 'aggregate cycle'/, /says 'judged negative'/, /says 'qualified'/, /only a line on that machine names/].entries()) assert.match(refused[at + 1] || "accepted", pattern);
});

test("the Haloferax bench holds the archive results, the DS2 matches and the mixed-species RNA experiment", () => {
  const { entries, by_protein } = benchOf("haloferax");
  assert.equal(entries.length, 18);
  assert.equal(new Set(entries.flatMap((entry) => entry.structures.map((row) => row.id))).size, 32);
  assert.ok(entries.every((entry) => entry.size.surface.entry === entry.structures[0].id));
  assert.deepEqual(by_protein.P25062, [["haloferax-s-layer", "deposited chain"]]);
  const ribosome = catalogue.item("haloferax", pageId("haloferax-70s-ribosome"));
  assert.equal(ribosome.size.chains.length, 53);
  assert.ok(ribosome.size.parts.some((part) => part.id === "hibernation-factor"));
  const mixed = catalogue.item("haloferax", pageId("haloferax-trna-fragment"));
  assert.ok(mixed.size.chains.some((chain) => chain.organism === "Haloferax volcanii" && chain.label.startsWith("Valine tRNA fragment")));
  assert.ok(mixed.size.chains.filter((chain) => chain.organism.startsWith("Sulfolobus")).every((chain) => !chain.in_atlas));
});

test("what Cells models of a machine is said only as a record says it: a status line of a kind's own is the ATP synthase's alone, a line on a machine the engine declares is its, the flagellar motor's and cytochrome bo3's, and a line on the engine's laws names each law in its file", (t) => {
  for (const record of Object.values(raw.records)) if (record.revision) assert.match(record.revision, /^[0-9a-f]{40}$/, "a link at a full revision, never a branch");
  // Since 16 December 2026 the six kinds whose cycle, or whose class, the engine holds in laws say so in a line of their own; the
  // V-ATPase and the chloroplast's synthase are not among them, since whether a general law counts for them is not settled. Each
  // law is a record that names it in its file, at the line the record gives, at the revision it was read at, with the line of the
  // engine's own record that names the machine (or its class: then the line's label says so) in the words the record quotes.
  // Read where the checkout holds the revision the records are pinned at (main's); a frozen copy with no history skips these
  // rows alone, as tests/laws_library.test.mjs does, and every other row of this test still runs.
  const pinned = new Set(Object.values(raw.records).filter((record) => record.law).map((record) => record.revision));
  const history = [...pinned].every((revision) => spawnSync("git", ["-C", ROOT, "cat-file", "-e", `${revision}^{commit}`]).status === 0);
  if (!history) t.diagnostic(`the revision the law records are pinned at (${[...pinned].join(", ")}) is not in this checkout: their lines are not read`);
  const withLaws = [], withMachine = [];
  for (const kind of raw.kinds) {
    for (const line of kind.records) {
      if (typeof line !== "object") continue;
      if (line.machine) {
        // A line on a machine the engine declares (22 December 2026): held to the engine's machines manifest in a row of its own, above.
        withMachine.push(kind.id);
        continue;
      }
      if (line.laws) {
        withLaws.push(kind.id);
        for (const key of line.laws) {
          const record = raw.records[key], at = Number(/^LAW_ID, line (\d+)$/.exec(record.where)?.[1]);
          assert.ok(line.says.includes(record.law), `${kind.id} says ${record.law} by its ID`);
          assert.equal(record.revision, "088e53f8e197cd2ef10c1d05cf9a7c64b725eb26", `${kind.id}: ${key} is read at main's revision`);
          if (!history) continue;
          const file = execFileSync("git", ["-C", ROOT, "show", `${record.revision}:${record.path}`], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
          assert.equal(file.split("\n")[at - 1], `LAW_ID = "${record.law}"`, `${kind.id}: ${key}`);
          const naming = execFileSync("git", ["-C", ROOT, "show", `${record.revision}:${record.names.path}`], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
          assert.ok(naming.split("\n")[Number(/line (\d+)$/.exec(record.names.where)[1]) - 1].includes(record.names.words), `${kind.id}: ${key} names its ${record.names.scope} where it says`);
          assert.equal(/^(A law|Laws) of its class$/.test(line.label), record.names.scope === "class", `${kind.id}: ${line.label}`);
        }
        assert.match(line.says, /not a machine (that turns|of its own)|neither is a model of this motor/, `${kind.id}: its laws are not a model of the machine itself`);
        // A law from a model of mitochondria says, on every bench (a bacterium's too), that it claims nothing of any organism's own;
        // a grade is the record's own: "not judged" only beside "development", as FR-13's row says it.
        if (/model of oxidative phosphorylation in mitochondria/.test(line.says)) assert.match(line.says, /in mitochondria and claims nothing of any organism's own/, kind.id);
        // How a law stands is the engine's standing file's, said by the one resolver: a line on laws gives no status of its own (17 December 2026).
        assert.ok(!("status" in line), `${kind.id}: a line on laws gives no status of its own`);
        assert.doesNotMatch(line.says, /not judged/, kind.id);
        continue;
      }
      assert.equal(kind.id, "atp-synthase", `${kind.id} has a status line of its own`);
      assert.ok(raw.records[line.ref]?.revision, `${kind.id}: its line names a record read at a revision`);
      assert.match(line.says, /^Decided \d{1,2} [A-Z][a-z]+ \d{4} \(D\d+\): /, "said as what was decided, in plain past tense, with its date and its decision");
    }
  }
  for (const species of SPECIES) {
    for (const item of catalogue.of(species)) {
      const panel = describe(catalogue, species, item.id, { scene });
      // UniProt's own sentences are quoted as UniProt's (one says a domain "has been modeled": a structure's model, not Cells').
      // A law's standing in the resolver's words is set apart, as the record's words are; any other word of a status still fails.
      const words = apart(JSON.stringify({ ...panel, sections: (panel.sections || []).filter((section) => section.key !== "laws" && !section.title?.startsWith("Copies, in UniProt's words")) }), item);
      assert.ok(!CLAIMED.test(words.replace(/E\. coli is proposed, not modelled/g, "")), `${species} ${item.id}: ${words.match(CLAIMED)?.[0]}`);
      const own = raw.kinds.find((kind) => kind.id === "atp-synthase").records.find((line) => line.ref === "d209");
      if (item.kind) assert.equal(words.includes(own.status), item.id === "machine:atp-synthase", `${species} ${item.id}`);
      if (item.kind) for (const line of recordLines(catalogue, item, scene)) assert.ok(line.source.path, `${item.id}: a record line names its record`);
    }
  }
  assert.deepEqual(withMachine.sort(), ["atp-synthase", "cytochrome-bo3", "flagellar-motor"], "the kinds with a line on a declared machine");
  assert.deepEqual(withLaws.sort(), ["atp-synthase", "complex-i", "complex-iii", "complex-iv", "cytochrome-bo3", "flagellar-motor"]);
  // FR-13's line beside them says that no model of the machine itself is built, never that the engine has nothing of it; for the
  // kinds of which the engine declares a machine, named by FR-13 or not, that none in FR-13's three layers is, and that the declared one is not such a one.
  const fr13 = (species, id) => recordLines(catalogue, catalogue.item(species, `machine:${id}`), scene).find((line) => line.label.startsWith("FR-13")).lines[0];
  assert.equal(fr13("human", "atp-synthase"), "It names the ATP synthase among the machines it asks for. Each is to be one machine in three layers, the aggregate, the cycle's states and the assembly of its subunits, with a level of detail that changes with what is looked at: none is built yet. The machine the engine declares, cells.machine.atp_synthase@1 (its form: aggregate cycle), is not such a machine.");
  assert.equal(fr13("ecoli", "flagellar-motor"), "It names the flagellar motor among the machines it asks for. Each is to be one machine in three layers, the aggregate, the cycle's states and the assembly of its subunits, with a level of detail that changes with what is looked at: none is built yet. The machine the engine declares, cells.machine.bacterial_flagellar_motor@1 (its form: overdamped ion rotary motor), is not such a machine.");
  assert.equal(fr13("ecoli", "cytochrome-bo3"), "It asks for molecular machines in general and does not name this one: FR-13's own machine of this kind is not on the engine's plan. Each is to be one machine in three layers, the aggregate, the cycle's states and the assembly of its subunits, with a level of detail that changes with what is looked at: none is built yet. The machine the engine declares, cells.machine.quinol_oxidase@1 (its form: aggregate cycle), is not such a machine.");
  assert.equal(fr13("human", "complex-iv"), "It asks for molecular machines in general and does not name this one: a model of the machine itself is not on the engine's plan.");
  assert.equal(fr13("thalecress", "v-atpase"), "It asks for molecular machines in general and does not name this one: it is not on the engine's plan.");
  const laws = recordLines(catalogue, catalogue.item("human", "machine:atp-synthase"), scene).find((line) => line.laws);
  assert.deepEqual([laws.detail, laws.laws, laws.sources.map((source) => source.path)], ["Three laws; the engine states a level for each, given below with its scope and its record", ["cells.cycle.proton_coupled_atp_synthesis_cycle@1", "cells.cycle.proton_coupled_atp_synthase_stoichiometric@1", "cells.cycle.proton_coupled_multi_atp_synthase@1"], ["src/cells/laws/cycles/proton_coupled_atp_synthesis_cycle.py", "docs/history/DECISIONS_D001_D400.md", "src/cells/laws/cycles/proton_coupled_atp_synthase_stoichiometric.py", "docs/library/cells/laws/cycle.proton_coupled_atp_synthase_stoichiometric@1.md", "src/cells/laws/cycles/proton_coupled_multi_atp_synthase.py", "docs/library/cells/laws/cycle.proton_coupled_multi_atp_synthase@1.md"]]);
  assert.ok(describe(catalogue, "human", "machine:atp-synthase", { scene }).sources.some((source) => source.path.endsWith("proton_coupled_multi_atp_synthase.py")), "every law's file stands in the panel's list");
  // Planted: a line on laws that names a record of no law, or a law's record read at no revision, is not said, and FR-13's line
  // keeps its general words.
  const planted = (change) => {
    const records = structuredClone(raw.records);
    const kinds = raw.kinds.map((kind) => (kind.id === "complex-i" ? { ...kind, records: kind.records.map((line) => (line.laws ? { ...line, laws: change(records, line.laws) } : line)) } : kind));
    const other = new Catalogue({ ...raw, records, kinds }, scene);
    return recordLines(other, other.item("human", "machine:complex-i"), scene);
  };
  for (const change of [() => ["fr13"], (records, keys) => { delete records[keys[0]].revision; return keys; }, (records, keys) => { delete records[keys[0]].law; return keys; }, (records, keys) => { delete records[keys[0]].names; return keys; }, () => []]) {
    const lines = planted(change);
    assert.ok(!lines.some((line) => line.laws), String(change));
    assert.equal(lines.find((line) => line.label.startsWith("FR-13")).lines[0], "It asks for molecular machines in general and does not name this one: it is not on the engine's plan.");
  }
  // The tool refuses the same faults, and a line of a kind's own that names a law's record.
  const real = raw.kinds.find((kind) => kind.id === "complex-i").records.find((line) => line.laws);
  const problems = JSON.parse(execFileSync("python3", ["-I", "-c", `import json, sys; sys.path.insert(0, sys.argv[1]); import build_catalogue as b; records, lines = json.loads(sys.argv[2]); print(json.dumps([b.record_line_problem("complex-i", line, records) for line in lines]))`, path.join(ROOT, "tools"),
    JSON.stringify([{ ...overlay.records, short: { ...overlay.records[real.laws[0]], revision: "1eee3617f" }, unnamed: { ...overlay.records[real.laws[0]], names: { ...overlay.records[real.laws[0]].names, where: "its docstring" } }, ofclass: { ...overlay.records[real.laws[0]], names: { ...overlay.records[real.laws[0]].names, scope: "class" } } },
      [real, "fr13", { ...real, laws: ["fr13"] }, { ...real, laws: ["short"] }, { ...real, label: "" }, { ...real, ref: "fr13" }, { ...real, says: real.says.replace(/cells\.cycle\.\w+@1/, "its law") }, real.laws[0], { ref: real.laws[0], status: "Landed", says: "a law" }, { ...real, laws: ["unnamed"] }, { ...real, laws: ["ofclass"] }, { ...real, label: "A law of its class" }]])], { encoding: "utf8" }));
  assert.equal(problems[0], null);
  assert.equal(problems[1], null);
  assert.deepEqual(problems.slice(2).map((value) => typeof value === "string" && value.startsWith("the kind complex-i")), [true, true, true, true, true, true, true, true, true, true]);
  // How each law stands (17 December 2026): the engine's standing file's, as the page carries it, said by the one resolver
  // (src/lenses/laws_standing.js), law by law. Every law a line names is a piece the declarations list; the line shows the
  // resolver's words unaltered (a stated level with its scope and record, as the Laws library's List gives them, or its words
  // for none), with how many records the file gives; and no line on laws carries a level word of the file's vocabulary that the
  // file does not state for one of its laws.
  const library = new Library(scene.laws);
  const vocabulary = Object.keys(scene.laws.standing.status_vocabulary);
  // What a line says by hand is read with each law's standing in the resolver's words set apart, as the panel's are above: those
  // words are the engine's, its scope whole, and since D528 (18 December 2026) the four older laws' scopes say they "landed on
  // main" on 20 November 2026 while no record of theirs is landed. A word after or in place of the resolver's is still read.
  const unstated = (line, standings) => {
    const allowed = new Set(standings.flatMap((standing) => (standing.stated ? [standing.word, ...standing.records.map((record) => record.word)] : [])));
    const own = line.lines.map((text, index) => {
      const said = index > 0 && standings[index - 1] ? `${line.laws[index - 1]} · ${resolved(standings[index - 1])}` : null;
      return said && text.startsWith(said) ? text.slice(said.length) : text;
    });
    const text = [line.label, line.detail, ...own].join(" ");
    return vocabulary.filter((word) => !allowed.has(word) && new RegExp(`\\b${word.split("_").join("[_ ]")}\\b`, "i").test(text));
  };
  const resolved = (standing) => (standing.stated ? signWords(standing) : standing.words);
  const mismatched = (line, standings) => line.laws.filter((law, index) => !line.lines[index + 1].startsWith(`${law} · ${resolved(standings[index])}`) || /standing file gives \w+ records? for it/.test(line.lines[index + 1]) !== standings[index].records.length > 0);
  const shown = (species, id, at = scene) => {
    const other = at === scene ? catalogue : new Catalogue(raw, at);
    return recordLines(other, other.item(species, `machine:${id}`), at).find((line) => line.laws);
  };
  const benches = { "atp-synthase": "human", "complex-i": "human", "complex-iii": "human", "complex-iv": "human", "cytochrome-bo3": "ecoli", "flagellar-motor": "ecoli" };
  assert.deepEqual(Object.keys(benches).sort(), withLaws);
  for (const [id, species] of Object.entries(benches)) {
    const line = shown(species, id), standings = line.laws.map((law) => standingOf(law, library));
    assert.ok(standings.every(Boolean) && line.laws.every((law) => library.piece(law)?.where === "declared"), `${id}: each of its laws is a piece the declarations list`);
    assert.deepEqual(line.standings.map(({ said }) => said.words), standings.map(resolved), id);
    assert.deepEqual(mismatched(line, standings), [], id);
    assert.deepEqual(unstated(line, standings), [], id);
  }
  // The page's own file states complex I's law since 17 December 2026 (D524): its line says it in the resolver's words, with
  // its scope and its record, and that the file gives two records for it, each apart on its card.
  const complexI = shown("human", "complex-i");
  assert.equal(complexI.detail, "One law; the engine states a level for it, given below with its scope and its record");
  assert.match(complexI.lines[1], /^cells\.cycle\.nadh_ubiquinone_proton_cycle@1 · paused · Scope, in the engine's words: .+ · Its record: DECISIONS_D001_D400\.md, D268 · The engine's standing file gives two records for it, each apart on its card in the Laws library$/);
  // Planted, in a copy of the page's list, with the standing file's entry and the declarations' level (which the resolver also
  // reads) changed together: another level for complex I's law is said in the resolver's words, with its scope and record, and
  // counted; a law the record does not state (complex I's, or each of the synthase's three) is said not stated, and counted as none.
  const restated = (ids, entry) => {
    const copy = structuredClone(scene.laws);
    for (const id of ids) {
      if (entry) copy.standing.pieces[id] = entry;
      else delete copy.standing.pieces[id];
      const piece = copy.pieces.find((item) => item.declared?.id === id);
      Object.assign(piece.declared, { status: entry ? entry.status : null, status_source: entry ? entry.status_source : null });
    }
    return { ...scene, laws: copy };
  };
  const moved = shown("human", "complex-i", restated(["cells.cycle.nadh_ubiquinone_proton_cycle@1"], { status: "qualified", scope: "A planted scope.", status_source: "docs/DECISIONS.md#d999-planted" }));
  assert.deepEqual([moved.detail, moved.lines[1]], ["One law; the engine states a level for it, given below with its scope and its record", "cells.cycle.nadh_ubiquinone_proton_cycle@1 · qualified · Scope, in the engine's words: A planted scope. · Its record: DECISIONS.md, D999"]);
  const unsaid = shown("human", "complex-i", restated(["cells.cycle.nadh_ubiquinone_proton_cycle@1"], null));
  assert.deepEqual([unsaid.detail, unsaid.lines[1]], ["One law; the engine states no level for it", `cells.cycle.nadh_ubiquinone_proton_cycle@1 · ${NOT_STATED}`]);
  const unsaidAll = shown("human", "atp-synthase", restated(laws.laws, null));
  assert.deepEqual([unsaidAll.detail, unsaidAll.lines.slice(1)], ["Three laws; the engine states a level for none of them", laws.laws.map((law) => `${law} · ${NOT_STATED}`)]);
  // Planted: a level word the file does not state for complex I's law ("qualified", and "landed" since D528 made its first
  // record established; it states "paused", and "established" in one of its records), in the line's words or in place of its
  // standing, is caught; a word it does state is not, nor is "landed" on the motor's line, whose file states it for one of its laws.
  const complex = shown("human", "complex-i"), engine = complex.laws.map((law) => standingOf(law, library));
  assert.deepEqual(unstated({ ...complex, lines: [complex.lines[0].replace("came to main", "qualified"), ...complex.lines.slice(1)] }, engine), ["qualified"]);
  assert.deepEqual(unstated({ ...complex, lines: [complex.lines[0].replace("came to main", "landed"), ...complex.lines.slice(1)] }, engine), ["landed"]);
  assert.deepEqual(unstated({ ...complex, lines: [complex.lines[0].replace("came to main", "established"), ...complex.lines.slice(1)] }, engine), []);
  // A word after the resolver's words is still read: only the resolver's own words are set apart.
  assert.deepEqual(unstated({ ...complex, lines: [complex.lines[0], `${complex.lines[1]} It is qualified.`] }, engine), ["qualified"]);
  const forged = { ...complex, lines: [complex.lines[0], `${complex.laws[0]} · development`] };
  assert.deepEqual([unstated(forged, engine), mismatched(forged, engine)], [["development"], complex.laws]);
  const rotor = shown("ecoli", "flagellar-motor"), rotorStandings = rotor.laws.map((law) => standingOf(law, library));
  assert.deepEqual(unstated({ ...rotor, lines: [rotor.lines[0].replace("came to main", "landed"), ...rotor.lines.slice(1)] }, rotorStandings), unstated(rotor, rotorStandings));
  // The tool refuses both faults where the overlay is written: a status of a line on laws, and a level word of the vocabulary
  // that the standing file does not state for any of the line's laws ("qualified" on complex I's line, and "landed" there since
  // D528; "landed" on the motor's line it states for one, and "established" on complex I's).
  const motorLine = raw.kinds.find((kind) => kind.id === "flagellar-motor").records.find((line) => line.laws);
  const refusals = JSON.parse(execFileSync("python3", ["-I", "-c", `import json, sys; sys.path.insert(0, sys.argv[1]); import build_catalogue as b; standing = json.load(open(sys.argv[2]))["standing"]; records, lines = json.loads(sys.argv[3]); print(json.dumps([b.record_line_problem(kind, line, records, standing) for kind, line in lines]))`, path.join(ROOT, "tools"), path.join(ROOT, "data", "laws", "pieces.json"),
    JSON.stringify([overlay.records, [["complex-i", real], ["complex-i", { ...real, status: "Landed" }], ["complex-i", { ...real, says: real.says.replace("came to main", "qualified") }], ["complex-i", { ...real, says: `${real.says} It was judged negative.` }], ["flagellar-motor", motorLine], ["flagellar-motor", { ...motorLine, says: motorLine.says.replace("came to main", "landed") }], ["flagellar-motor", { ...motorLine, says: `${motorLine.says} Paused.` }], ["complex-i", { ...real, says: real.says.replace("came to main", "landed") }], ["complex-i", { ...real, says: real.says.replace("came to main", "established") }]]])], { encoding: "utf8" }));
  assert.equal(refusals[0], null);
  assert.match(refusals[1], /gives no status of its own/);
  assert.match(refusals[2], /says 'qualified', a level of the engine's standing vocabulary/);
  assert.match(refusals[3], /says 'judged negative'/);
  assert.deepEqual([refusals[4], refusals[5]], [null, null]);
  assert.match(refusals[6], /says 'Paused'/);
  assert.match(refusals[7], /says 'landed', a level of the engine's standing vocabulary/);
  assert.equal(refusals[8], null);
  // The same tool refuses any level word of the vocabulary in what a machine's own file says Cells models of it (the motor's
  // closer view, which also stands alone in the Cell view, with no scope or record beside it): the file's own sentence
  // passes; "landed", which the standing file does state for one of the motor's laws, does not, and nor does "qualified".
  const closer = read("data/machines/ecoli.flagellar-motor.json").modelled.text;
  const closerRefusals = JSON.parse(execFileSync("python3", ["-I", "-c", `import json, sys; sys.path.insert(0, sys.argv[1]); import build_catalogue as b; standing = json.load(open(sys.argv[2]))["standing"]; print(json.dumps([b.closer_view_problem("flagellar-motor", text, standing) for text in json.loads(sys.argv[3])]))`, path.join(ROOT, "tools"), path.join(ROOT, "data", "laws", "pieces.json"),
    JSON.stringify([closer, closer.replace("and cells.cycle.ion_rotary_serial@1.", "and cells.cycle.ion_rotary_serial@1, which landed on 7 December 2026."), `${closer} One of them is qualified.`])], { encoding: "utf8" }));
  assert.equal(closerRefusals[0], null);
  assert.match(closerRefusals[1], /says 'landed', a level of the engine's standing vocabulary/);
  assert.match(closerRefusals[2], /says 'qualified'/);
});

test("a species' machines: its own entries, and the law inventory's units its atlas found there", () => {
  const planarian = catalogue.of("planarian");
  assert.ok(planarian.some((item) => item.id === "machine:ribosome"), "every cell has ribosomes (docs/CELL_STRUCTURES.md)");
  const units = planarian.filter((item) => item.unit);
  assert.ok(units.length > 30 && units.every((item) => ["found", "different family"].includes(item.unit.species.planarian.finding)), String(units.length));
  assert.equal(catalogue.of("ecoli").filter((item) => item.unit).length, 0, "no unit of the inventory was found in E. coli");
  // The inventory's own species (human): every unit that names gene products, whatever its mapping; none that names none.
  const leftOut = raw.units_left_out.units;
  const withProducts = scene.entities.filter((entity) => entity.kind === "unit" && entity.group === "proteins" && !leftOut[entity.id] && entity.sections.some((section) => section.key === "products" && section.items?.length));
  assert.deepEqual(catalogue.of("human").filter((item) => item.unit).map((item) => item.id).sort(), withProducts.map((entity) => entity.id).sort());
  // Since 13 December 2026 every machine of E. coli's bench has a size: its own entry's, a named piece's where no entry holds
  // the whole, or (UvrA and UvrB) another bacterium's; with the pilus's rod, the porins and a piece of an FtsZ filament (in a tray of its own, Dividing the cell) the bench held 24; with DNA gyrase, Cascade and the efflux pump (29 December 2026) it holds 27.
  assert.deepEqual(catalogue.of("ecoli").filter((item) => item.sized).map((item) => item.id).sort(), ["machine:atp-synthase", "machine:bam-complex", "machine:cascade", "machine:chaperonin", "machine:chemoreceptor-array", "machine:clpxp", "machine:complex-i", "machine:complex-ii", "machine:cytochrome-bo3", "machine:degradosome", "machine:dna-gyrase", "machine:dna-polymerase-iii", "machine:drug-efflux-pump", "machine:flagellar-motor", "machine:ftsh", "machine:ftsz", "machine:hslv", "machine:lon", "machine:porin", "machine:protein-translocon", "machine:recbcd", "machine:ribosome", "machine:rna-polymerase", "machine:signal-recognition-particle", "machine:tat-translocase", "machine:type-1-pilus", "machine:uvrabc"], "every E. coli machine has a size: measured from a structure, or the motor's from its own file");
  // A machine drawn as a piece, or from another organism's structure, says so in its size's own words and in its name on the bench.
  for (const [id, said, name] of [["ftsh", /its cytoplasmic part, which unfolds and cuts proteins, is not in them and is not drawn; another entry, 7WI4, holds six chains of that part alone$/, /cage/], ["chemoreceptor-array", /^one core signalling unit, not the array/, /one core unit/], ["dna-polymerase-iii", /^a piece of the machine, not the whole/, /clamp loader/], ["tat-translocase", /^a piece of the machine, not the whole/, /TatB and TatC/], ["degradosome", /^a piece of the machine, not the whole/, /RNase E/], ["type-1-pilus", /^a piece of the rod, not a whole pilus/, /a piece of its rod/], ["ftsz", /^a piece of one filament, not the ring/, /a piece of a filament/], ["uvrabc", /^a piece of the machine, and of another bacterium/, /another bacterium/]]) {
    const item = catalogue.item("ecoli", `machine:${id}`);
    assert.match(item.size.note, said, `${id}: what is drawn and what is not`);
    assert.match(item.label, name, `${id}: its name on the bench says what is drawn`);
  }
  assert.equal(catalogue.item("ecoli", "machine:uvrabc").size.of, "Mycobacterium tuberculosis", "no entry holds E. coli's own UvrA and UvrB together");
  // The two small bacteria (22 December 2026): their machines at E. coli's measures, but for the degradosome, a card: its one piece in
  // hand is of RNase E, for which neither has a candidate.
  const fact = (panel, label) => panel.facts.find(([name]) => name === label)?.[1] || "";
  const SMALL = { ribosome: "7K00", "rna-polymerase": "6P1K", "atp-synthase": "6OQR", "protein-translocon": "9RBF", ftsh: "7WI4", lon: "6U5Z", "signal-recognition-particle": "2XXA-assembly1", "dna-polymerase-iii": "9OYH", "dna-gyrase": "9GBV" };
  const entriesOf = (species) => Object.fromEntries(catalogue.of(species).filter((item) => item.size?.entry).map((item) => [item.id.replace("machine:", ""), item.size.entry]).sort());
  assert.deepEqual(entriesOf("syn3a"), Object.fromEntries(Object.entries(SMALL).sort()));
  assert.deepEqual(entriesOf("mpneumoniae"), Object.fromEntries(Object.entries({ ...SMALL, chaperonin: "8BKZ" }).sort()));
  for (const species of ["syn3a", "mpneumoniae"]) {
    assert.deepEqual(catalogue.of(species).filter((item) => !item.size).map((item) => item.id), ["machine:degradosome"], species);
    assert.match(fact(describe(catalogue, species, "machine:degradosome", { scene }), "How big"), /^No shape stands for it: .* RNase E, .* has none by its family\./);
    for (const item of catalogue.of(species).filter((value) => value.size?.entry)) assert.match(fact(describe(catalogue, species, item.id, { scene }), "How big"), /^Drawn from Protein Data Bank entry \S+, a structure of Escherichia coli(?: \(.*\))?\. An approximation for this species: /, `${species} ${item.id}`);
  }
  // FtsH is drawn alone, never in the cage of E. coli's bench: of the named parts of what is drawn, fewer than half may be proteins
  // looked for with no candidate. Planted: the cage.
  const strangers = (species, id, measure) => {
    const found = new Set(catalogue.item(species, id).entry.gathered.looked_for.filter((row) => row[2] === "candidates").map((row) => row[0]));
    const parts = Object.values(overlay.measures[measure].parts).filter((part) => part.genes);
    return parts.length ? parts.filter((part) => !part.genes.some((gene) => found.has(gene))).length / parts.length : 0;
  };
  const measureOf = (species, id) => overlay.species[species].find((item) => `machine:${item.kind}` === id).size?.measure;
  for (const species of ["syn3a", "mpneumoniae"]) {
    for (const item of catalogue.of(species).filter((value) => measureOf(species, value.id))) assert.ok(strangers(species, item.id, measureOf(species, item.id)) < 0.5, `${species} ${item.id}`);
    assert.ok(strangers(species, "machine:ftsh", "ecoli-ftsh") > 0.5, "the cage: two of its three parts are HflK and HflC");
  }
  // Why M. pneumoniae's own entries of two machines are passed over is said; and the builder refuses such words beside an own size.
  const passed = catalogue.of("mpneumoniae").filter((item) => item.size?.own_not_taken).map((item) => item.id).sort();
  assert.deepEqual(passed, ["machine:protein-translocon", "machine:rna-polymerase"]);
  for (const id of passed) assert.match(fact(describe(catalogue, "mpneumoniae", id, { scene }), "How big"), /Its own entries hold .* set .*into maps of whole cells \(9SL.* Å\): their shape is the .*, not a measurement/, id);
  const words = JSON.parse(execFileSync("python3", ["-I", "-c", `import json, sys; sys.path.insert(0, sys.argv[1]); import build_catalogue as b
def tried(of):
    try:
        return b.not_taken("Why", {"of": of}, "Mycoplasma pneumoniae M129", "made")
    except b.Breach as error:
        return str(error)
print(json.dumps([tried("Escherichia coli"), tried("Mycoplasma pneumoniae")]))`, path.join(ROOT, "tools")], { encoding: "utf8" }));
  assert.equal(words[0], "Why");
  assert.match(words[1], /own_not_taken stands beside a size that is of the species' own/);
  // The thale cress: its 80S drawn at the human's measure, and its ER calcium pump at the human's SERCA2b, the unit its atlas finds.
  assert.deepEqual(catalogue.of("thalecress").filter((item) => item.unit).map((item) => [item.id, Boolean(item.sized)]), [["unit.U40", true], ["unit.U41", true], ["unit.U44", true], ["unit.U45", true]]); // the units its atlas finds there, each at a human structure: two calcium pumps and, since 22 December 2026 both, the two cotransporters of chloride
  // The list and the text page: every machine once, by group (what was looked for by family and not found, apart).
  for (const species of SPECIES) {
    const shelfLabel = core.benches[species]?.shelf_label || "Organelles";
    const listed = sections(catalogue, species).filter((section) => section.label !== "Looked for by family, no candidate found" && section.label !== shelfLabel).flatMap((section) => section.entities.map((entity) => entity.id));
    assert.deepEqual(listed.sort(), catalogue.of(species).map((item) => item.id).sort(), species);
    // Its organelles, on the shelf, under their own heading and in no group of machines (20 November 2026).
    assert.deepEqual(sections(catalogue, species).find((section) => section.label === shelfLabel)?.entities.map((entity) => entity.id) || [], catalogue.organellesOf(species).map((item) => item.id), `${species}: its organelles, apart`);
    assert.deepEqual(textSections(scene, species), sections(catalogue, species));
  }
});

test("no unit that is no protein assembly is a machine of the catalogue, and the catalogue never says the atlas's count of units", () => {
  const units = new Map(scene.entities.filter((entity) => entity.kind === "unit" && entity.group === "proteins").map((entity) => [entity.id, entity]));
  for (const [id, why] of Object.entries(raw.units_left_out.units)) {
    const unit = units.get(id);
    assert.ok(unit, `${id} is a unit of the scene`);
    const products = unit.sections.some((section) => section.key === "products" && section.items?.length);
    assert.ok(/leak|permeab/i.test(`${unit.label} ${unit.eyebrow}`) || !products, `${id} (${unit.label}) is left out as ${why}`);
    for (const species of SPECIES) assert.ok(!catalogue.of(species).some((item) => item.id === id), `${species} holds ${id}`);
  }
  // Every unit with gene products that is not left out stands in the catalogue for the inventory's own species.
  for (const unit of units.values()) if (!raw.units_left_out.units[unit.id] && unit.sections.some((section) => section.key === "products" && section.items?.length)) assert.ok(catalogue.item("human", unit.id), unit.id);
  for (const species of SPECIES) assert.ok(!/\b48\b/.test(JSON.stringify(sections(catalogue, species))), species);
});

test("its doors: the Protein atlas where the species' own proteins hold the set, the closer view, the cell's ribosomes; and the doors other views get into it", () => {
  const ribosome = describe(catalogue, "ecoli", "machine:ribosome", { scene });
  assert.deepEqual(ribosome.doors.map((door) => door.label), ["Show its 59 proteins in the Protein atlas", "Show where it sits in the cell"]);
  assert.deepEqual(describe(catalogue, "ecoli", "machine:flagellar-motor", { scene }).doors.find((door) => door.look), { label: "Look closer in the cell", lens: "cell", look: "closer", machine: "flagellar-motor" });
  // Each law its lines on laws name: a door to that law's card in the Laws library (17 December 2026); a page with no library, none.
  assert.deepEqual(describe(catalogue, "ecoli", "machine:flagellar-motor", { scene }).doors.filter((door) => door.lens === "laws"), ["cells.cycle.ion_rotary_step@1", "cells.cycle.ion_rotary_serial@1"].map((law) => ({ label: `Explore ${law} in the Laws atlas`, lens: "laws", value: `laws:${law}` })));
  const unlawed = { ...scene, laws: undefined };
  assert.equal(describe(new Catalogue(raw, unlawed), "ecoli", "machine:flagellar-motor", { scene: unlawed }).doors.filter((door) => door.lens === "laws").length, 0);
  assert.equal(describe(catalogue, "mpneumoniae", "machine:ribosome", { scene }).doors.filter((door) => door.lens === "proteins").length, 0, "no set of its proteins is marked, so no door into the atlas");
  assert.ok(describe(catalogue, "mpneumoniae", "machine:attachment-organelle", { scene }).doors.some((door) => door.mark === "where" && door.value === "attachment organelle"));
  // A machine the species shown does not have says which do.
  const away = describe(catalogue, "planarian", "machine:flagellar-motor", { scene });
  assert.match(away.note, /E\. coli/);
  const { lens: lacking } = lensFor("planarian");
  assert.ok(lacking.has("machine:flagellar-motor") && !lacking.has("machine:no-such-machine") && !lacking.has("unit.U49"), "a machine the species lacks can be chosen, to say which species have it; a unit left out cannot");
  // Other views' doors: the Cell view's ribosomes, the closer view's machine, an atlas unit the species has.
  assert.deepEqual(doorsFor(scene.entities.find((entity) => entity.id === "cap.ribosomes"), scene, { species: "syn3a" }), [{ label: "Show it in the Machines catalogue", lens: "machines", value: "machine:ribosome" }]);
  assert.equal(doorsFor({ id: "machine:flagellar-motor" }, scene, { species: "ecoli" }).length, 1);
  assert.equal(doorsFor({ id: "machine:flagellar-motor:c-ring" }, scene, { species: "ecoli" }).length, 0, "a part of the closer view is not a machine of the catalogue");
  const unit = catalogue.of("planarian").find((item) => item.unit).unit;
  assert.equal(doorsFor(unit, scene, { species: "planarian" }).length, 1);
  assert.equal(doorsFor(unit, scene, { species: "ecoli" }).length, 0);
  // A unit is shown under Machines as the atlas shows it for the species, with the way into the atlas.
  const shown = present(unit, scene, "planarian");
  assert.ok(shown.finding && shown.doors.some((door) => door.select === unit.id && door.lens === "proteins"));
  assert.equal(textDescribe(scene, "machine:ribosome", "syn3a").label, "Ribosome");
});

test("the layout: one scale for every shape, a card's size the same for all, nothing outside its tray", () => {
  const ecoli = layoutOf(catalogue.of("ecoli"), raw.groups, { columns: 3, measured: { "machine:flagellar-motor": { w: 14, d: 6, h: 23 } } });
  assert.ok(ecoli.scale && ecoli.scale.length * UNIT_NM === ecoli.scale.nm);
  // A measured machine's bodies: each at its size, centre and axes; the room it takes is the box round them.
  const ribosome = ecoli.items.find((item) => item.id === "machine:ribosome");
  assert.equal(ribosome.shape.kind, "measured");
  const one = shapeOf({ size: { shape: "measured", parts: [{ across_nm: [20, 10, 6], centre_nm: [0, 0, 0], axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] }] } });
  assert.deepEqual([one.w, one.h, one.d].map((n) => Math.round(n * UNIT_NM * 1000) / 1000), [20, 10, 6]);
  assert.ok(ribosome.shape.w * UNIT_NM >= 20 && ribosome.shape.w * UNIT_NM <= 30, `the ribosome's room: ${ribosome.shape.w * UNIT_NM} nm`);
  for (const item of ecoli.items) {
    const tray = ecoli.trays.find((value) => value.group === item.group);
    assert.ok(item.x - item.w / 2 >= tray.x - tray.w / 2 - 1e-6 && item.x + item.w / 2 <= tray.x + tray.w / 2 + 1e-6 && item.z - item.d / 2 >= tray.z - tray.d / 2 - 1e-6 && item.z + item.d / 2 <= tray.z + tray.d / 2 + 1e-6, `${item.id} in its tray`);
    if (item.type === "card") assert.deepEqual([item.w, item.d], [CARD.w, CARD.d]);
  }
  const rod = shapeOf(catalogue.item("mpneumoniae", "machine:attachment-organelle"));
  assert.equal(rod.length * UNIT_NM, 300, "drawn at the top of its range");
  // Cards never overlap.
  const planarian = layoutOf(catalogue.of("planarian"), raw.groups, { columns: 1 });
  const cards = planarian.items.filter((item) => item.type === "card");
  for (const a of cards) for (const b of cards) if (a !== b) assert.ok(Math.abs(a.x - b.x) >= CARD.w - 1e-6 || Math.abs(a.z - b.z) >= CARD.d - 1e-6, `${a.id} and ${b.id}`);
  // Shapes and cards in one tray never overlap either, and every one stays in its tray.
  for (const item of planarian.items) {
    const tray = planarian.trays.find((value) => value.group === item.group);
    assert.ok(item.x - item.w / 2 >= tray.x - tray.w / 2 - 1e-6 && item.x + item.w / 2 <= tray.x + tray.w / 2 + 1e-6 && item.z - item.d / 2 >= tray.z - tray.d / 2 - 1e-6 && item.z + item.d / 2 <= tray.z + tray.d / 2 + 1e-6, `${item.id} in its tray`);
    for (const other of planarian.items) if (other !== item && other.group === item.group) assert.ok(Math.abs(item.x - other.x) >= (item.w + other.w) / 2 - 1e-6 || Math.abs(item.z - other.z) >= (item.d + other.d) / 2 - 1e-6, `${item.id} and ${other.id}`);
  }
  assert.ok(planarian.scale, "the planarian's bench has shapes drawn to scale, and its scale bar");
  // In a tray, the shapes stand in front of the cards (nearer the eye), and a tray is no wider than its machines and name need.
  for (const tray of planarian.trays) {
    const inTray = planarian.items.filter((item) => item.group === tray.group);
    const cardsBack = Math.max(-Infinity, ...inTray.filter((item) => item.type === "card").map((item) => item.z + item.d / 2));
    for (const shape of inTray.filter((item) => item.type === "shape")) assert.ok(shape.z - shape.d / 2 > cardsBack, `${shape.id} in front of the cards`);
  }
  const proteinsTray = planarian.trays.find((tray) => tray.group === "proteins");
  assert.ok(proteinsTray.w * UNIT_NM <= 130, `the ribosome's tray: ${proteinsTray.w * UNIT_NM} nm wide`);
  // A group that stands behind (the particles whose job is not known: the vault is the largest shape on a bench) has its tray at the very
  // back, behind the units' tray, at one column and at three: nothing stands behind it to be hidden (19 November 2026).
  assert.equal(raw.groups.find((group) => group.id === "unknown").stands, "behind");
  for (const columns of [1, 3]) {
    const bench = layoutOf(catalogue.of("planarian"), raw.groups, { columns });
    const unknown = bench.trays.find((tray) => tray.group === "unknown"), ions = bench.trays.find((tray) => tray.group === "ions");
    assert.ok(unknown.z + unknown.d / 2 < ions.z - ions.d / 2, `${columns} across: the vault's tray stands behind the units'`);
    assert.ok(bench.trays.every((tray) => tray === unknown || tray.z - tray.d / 2 > unknown.z + unknown.d / 2), `${columns} across: no tray stands behind the vault's`);
    assert.ok(bench.bounds.minZ < unknown.z - unknown.d / 2, `${columns} across: the bench reaches past it`);
  }
  // A tray made as wide as its shapes in one row holds them in one row, on every bench (23 December 2026: on the mouse's and the fruit
  // fly's, myosin II stood alone before the axonemal dynein, its name over it, since the same widths added in another order differ in the
  // last place). Planted: the same widths asked without a tolerance send a shape to a row of its own.
  let astray = 0;
  for (const species of Object.keys(raw.benches)) for (const columns of [1, 3]) {
    const bench = layoutOf(catalogue.of(species), raw.groups, { columns });
    for (const tray of bench.trays) {
      const shapes = bench.items.filter((item) => item.group === tray.group && item.type === "shape"), inside = tray.w - 2 * TRAY.pad, between = 3;
      if (shapes.length < 2 || shapes.reduce((sum, item) => sum + item.w, (shapes.length - 1) * between) > inside + 1e-6) continue;
      assert.equal(new Set(shapes.map((item) => Math.round((item.z - item.d / 2) * 1e6))).size, 1, `${species}, ${columns} across, ${tray.group}: one row`);
      let x = 0;
      for (const item of shapes) {
        if (x > 0 && x + item.w > inside) astray += 1;
        x += item.w + between;
      }
    }
  }
  assert.ok(astray > 0, "planted: asked without a tolerance");
  assert.equal(layoutOf(new Catalogue(bare, bareScene).of("thalecress"), raw.groups, { columns: 1 }).scale, null, "no scale bar where nothing is drawn to scale");
});

/** The view with stand-ins for the stage and the labels: no WebGL, the view only makes objects. */
function lensFor(species, { width = 1400, height = 900, raw: model = scene, load = null } = {}) {
  const shown = [];
  const labels = { add: (spec) => (shown.push(spec), spec), clear: () => shown.splice(0), remove() {} };
  const palette = { ghost: "#77889a", fg: "#12283a", plate: "#e3eaf1", edge: "#566878", plateEdge: "#bccad7", accent: "#1f6fd0", bg: "#eef2f6", bioRibosome: "#4c4aa8", bioProtein: "#3f86e0", bioMito: "#f0874a", bioIon: "#37b58c", dark: false };
  const flights = [];
  const stage = { palette, scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(34, width / height, 0.1, 5000), width, height, reducedMotion: true, beforeDraw: new Set(), invalidate() {}, rig: { setView() {}, flyTo: (view) => flights.push(view) }, dress() {} };
  const lens = new MachinesLens(stage, { raw: model }, labels);
  // A bench read from beside the page by the test's own reader (the core alone in the page).
  if (load) {
    const read = lens.catalogue.loadBench.bind(lens.catalogue);
    lens.catalogue.loadBench = (name, options = {}) => read(name, { load, ...options });
  }
  lens.machines.set("machine:flagellar-motor", motor);
  lens.setSpecies(species);
  lens.activate();
  if (lens.relayout) lens.update(16);
  return { lens, stage, shown, flights };
}

test("the view draws within a ceiling, with the flagellar motor at each of its levels", () => {
  const { lens } = lensFor("ecoli");
  const outline = lens.cost();
  // The measured machines' outlines are one instanced mesh for the whole bench: a bench of many machines stays light on a phone.
  console.log(`# E. coli's bench: ${JSON.stringify(outline)}`);
  assert.ok(outline.draws <= CEILING.draws && outline.triangles <= CEILING.triangles, JSON.stringify(outline));
  lens.setSelection("machine:flagellar-motor");
  assert.equal(lens.built.get("machine:flagellar-motor").level, 2, "chosen, it shows its parts");
  assert.ok(lens.has("machine:flagellar-motor:c-ring") || [...lens.built.get("machine:flagellar-motor").ids].length > 3, "its parts can be chosen under their closer view's ids");
  lens.setMode("3");
  const subunits = lens.cost();
  assert.ok(subunits.draws <= 120 && subunits.triangles <= 120000, JSON.stringify(subunits));
  // The thale cress with no size in hand, every machine a card (its filaments are drawn since 16 December 2026).
  const { lens: many } = lensFor("thalecress", { raw: bareScene });
  const cards = many.cost();
  assert.ok(cards.draws <= 30 && cards.triangles <= 10000, `the cards are instances: ${JSON.stringify(cards)}`);
  // The animals' benches, at a phone's size: the outlines of every measured machine and unit are one draw, and a
  // chosen machine's bodies one more, however many chains it has (the innexin channel's sixteen).
  for (const species of ["human", "mouse", "planarian", "fruitfly"]) {
    const { lens: bench } = lensFor(species, { width: 390, height: 844 });
    const cost = bench.cost();
    console.log(`# ${species}'s bench at 390 by 844: ${JSON.stringify(cost)}`);
    assert.ok(cost.draws <= CEILING.draws && cost.triangles <= CEILING.triangles, `${species}: ${JSON.stringify(cost)}`);
  }
  const { lens: planarian } = lensFor("planarian", { width: 390, height: 844 });
  const before = planarian.cost();
  planarian.setSelection("unit.U36");
  planarian.setMode("3");
  assert.equal(planarian.built.get("unit.U36").ids.size, 16, "the innexin channel's sixteen chains");
  const chosen = planarian.cost();
  assert.ok(chosen.draws <= before.draws + 2 && chosen.draws <= 40, `chosen, at its chains: ${JSON.stringify(chosen)} (the bench alone: ${JSON.stringify(before)})`);
});

test("a machine pressed is gone to, from the side one stands at, and stands in the middle; a press on a part of it moves nothing", () => {
  const { lens, stage, flights } = lensFor("human");
  const own = { azimuth: 1.1, polar: 0.7, distance: 200, target: new THREE.Vector3() }, last = () => flights.at(-1);
  stage.rig.view = () => own;
  const press = (id) => { const held = lens.selectedPart || lens.selected, before = flights.length; lens.setSelection(id); lens.pressed(id, held); return flights.length - before; };
  assert.equal(press("machine:rna-polymerase"), 1);
  const at = lens.focusBox(lens.layout.items.find((item) => item.id === "machine:rna-polymerase")).getCenter(new THREE.Vector3());
  assert.deepEqual([last().azimuth, last().polar], [1.1, 0.7]);
  // The room is clear of the scale rail alone here (no panel is open): the target stands aside of the machine by that, across the picture and not up or down it.
  assert.ok(Math.abs(last().target.y - at.y) < 1e-9 && last().distance < 100, JSON.stringify(last()));
  assert.equal(press("machine:rna-polymerase"), 0, "the same again");
  assert.equal(press("machine:proteasome"), 1);
  const part = [...lens.built.get("machine:proteasome").ids.keys?.() ?? lens.built.get("machine:proteasome").ids].find((id) => id !== "machine:proteasome");
  assert.ok(part && press(part) === 0, `a part of it: ${part}`);
  // Its card opens: framed again in the room that leaves, from the same side. Let go at once: the camera stays.
  press("machine:rna-polymerase");
  const seen = flights.length;
  stage.insets = { right: 380 };
  lens.update(16);
  assert.deepEqual([flights.length - seen, last().azimuth], [1, 1.1]);
  lens.setSelection(null);
  stage.insets = {};
  lens.update(16);
  assert.equal(flights.length - seen, 1, "let go, it is not gone back to");
  press("machine:proteasome");
  lens.band = "shelf"; // from the shelf one looks along the bench: seen from the bench's own side then
  assert.ok(press("machine:rna-polymerase") === 1 && last().polar !== 0.7, JSON.stringify(last()));
  lens.selected = "scale.nucleus";
  lens.loupe = { machine: "machine:proteasome", organelle: "scale.nucleus" };
  lens.pressed("machine:proteasome", "scale.nucleus");
  assert.ok(last().polar !== 0.7, "held in the loupe, it stays there");
});

test("the animals' benches: the machines they share, each measured from a structure, whose organism the panel names", () => {
  const sized = (species) => catalogue.of(species).filter((item) => item.size).map((item) => item.id).sort();
  for (const species of ["human", "mouse", "planarian", "fruitfly"]) {
    assert.ok(catalogue.item(species, "machine:ribosome").size.entry === "8YOP", `${species}: the eukaryotic ribosome, from a structure of the human one`);
    for (const unit of ["unit.U06", "unit.U36", "unit.U39", "unit.U41", "unit.U43"]) if (catalogue.item(species, unit)) assert.ok(catalogue.item(species, unit).size, `${species}: ${unit}`);
  }
  // Since 13 December 2026 the planarian's machines may take a relative's size (the overlay's borrowed_sizes): first the eight the human's bench had measured, then the twenty it measured the same day, and the units with a size.
  assert.deepEqual(sized("planarian"), ["machine:actin-filament", "machine:apoptosome", "machine:atp-synthase", "machine:axonemal-dynein", "machine:cct", "machine:cmg-helicase", "machine:cohesin", "machine:complex-i", "machine:complex-ii", "machine:complex-iii", "machine:complex-iv", "machine:condensin", "machine:cytoplasmic-dynein", "machine:dynactin", "machine:emc", "machine:g-protein-receptor", "machine:gamma-tubulin-ring", "machine:kinesin", "machine:mediator", "machine:microtubule", "machine:mitochondrial-ribosome", "machine:myosin-ii", "machine:nicotinic-receptor", "machine:nuclear-pore", "machine:nucleosome", "machine:oligosaccharyltransferase", "machine:origin-recognition-complex", "machine:p97", "machine:piezo", "machine:proteasome", "machine:protein-translocon", "machine:ribosome", "machine:rna-exosome", "machine:rna-polymerase", "machine:rna-polymerase-i", "machine:rna-polymerase-iii", "machine:ryanodine-receptor", "machine:signal-recognition-particle", "machine:spliceosome", "machine:tim22", "machine:tom-complex", "machine:v-atpase", "machine:vault", ...catalogue.of("planarian").filter((item) => item.unit).map((item) => item.id).sort()]);
  // No machine of it stays a card since 16 December 2026 (the nuclear pore a ring, the axonemal dynein an outer arm on a strip of its
  // doublet, a piece, from the alga Chlamydomonas reinhardtii's 7KZM), and no unit since 22 December 2026 (its 39 are listed above).
  assert.deepEqual([catalogue.of("planarian").filter((item) => !item.size).map((item) => item.id), catalogue.counts("planarian").laws], [[], 39]);
  const howBig = (species, id) => describe(catalogue, species, id, { scene }).facts.find(([label]) => label === "How big")[1];
  // The arm: a relative's measure, said to be a piece of a cilium's axoneme, its parts the entry's own entities.
  const arm = catalogue.item("planarian", "machine:axonemal-dynein");
  assert.deepEqual([arm.size.entry, arm.size.of, arm.size.parts.map((part) => part.id)], ["7KZM", "Chlamydomonas reinhardtii", ["arm", "docking-complex", "doublet"]]);
  assert.match(howBig("planarian", "machine:axonemal-dynein"), /Protein Data Bank entry 7KZM, a structure of Chlamydomonas reinhardtii \(one of Schmidtea mediterranea: none in hand\).* An approximation for this species.* a piece of a cilium's axoneme, not the whole: one outer dynein arm .* standing on a strip of its doublet microtubule's wall, two protofilaments seven tubulins long/);
// On the human's own bench too since 22 December 2026: its own entry (8J07) holds the arm's heavy chains at 16 to 18 per cent.
  assert.match(howBig("human", "machine:axonemal-dynein"), /^Drawn from Protein Data Bank entry 7KZM, a structure of Chlamydomonas reinhardtii \(the gathering's pick of Homo sapiens's own, entry 8J07, is not measured\)\. An approximation for this species/);
  // Every machine of the human's, the mouse's and the fruit fly's benches is drawn since 22 December 2026, and the thale cress's but
  // five: four that no protein of it is named with, and cytoplasmic dynein, of which it is named with light chains alone.
  const cards = (species) => catalogue.of(species).filter((item) => !item.size).map((item) => item.id.replace("machine:", "")).sort();
  assert.deepEqual(["human", "mouse", "fruitfly", "thalecress"].map(cards), [[], [], [], ["axonemal-dynein", "cytoplasmic-dynein", "dynactin", "myosin-ii", "tom-complex"]]);
  for (const id of cards("thalecress")) assert.match(howBig("thalecress", `machine:${id}`), id === "cytoplasmic-dynein" ? /are light chains, and none is a heavy chain, which is its motor/ : /name none of its proteins with this machine/, id);
  // A species' own structure first, wherever one holds the machine: these, and no other (its filaments, vault and ribosome are told above).
  const OWN = {
    mouse: { "complex-i": "7PSA", "complex-iii": "7O3H", "complex-iv": "8PW6", dicer: "7ZPK", "g-protein-receptor": "9PWS", nucleosome: "5B1M", p97: "3CF2-assembly1", piezo: "7WLT", "ryanodine-receptor": "9NMO", "v-atpase": "9BRS" },
    fruitfly: { apoptosome: "3J9K", "cmg-helicase": "6RAY", "complex-i": "8B9Z", dicer: "8DFV", kinesin: "2Y5W", nucleosome: "2NQB", "origin-recognition-complex": "7JK6", "rna-polymerase": "9MU7", "tom-complex": "9ETM" },
    thalecress: { "complex-i": "8BPX", "complex-iii": "8BPX", "mitochondrial-ribosome": "6XYW", "nuclear-pore": "9SOB", nucleosome: "9K40", p97: "9M3Z", "photosystem-i": "8J6Z", "photosystem-ii": "9I4T", resistosome: "6J5T", ribosome: "9H3G", rubisco: "9L58", "v-atpase": "36QU" },
  };
  const organismOf = (species) => read(`data/species/${species}.json`).organism.split(" ").slice(0, 2).join(" ");
  for (const [species, entries] of Object.entries(OWN)) {
    const own = catalogue.of(species).filter((item) => !item.unit && item.size?.of === organismOf(species));
    assert.deepEqual(Object.fromEntries(own.map((item) => [item.id.replace("machine:", ""), item.size.entry]).sort()), entries, species);
    for (const item of own) assert.doesNotMatch(howBig(species, item.id), /approximation|none in hand/, `${species} ${item.id}`);
  }
  // A relative's structure joins none of its proteins to the species' own; the species' own does. Planted: a relative's size with a
  // protein on a chain; and in the builder, a size borrowed for a machine that no protein of the species is named with.
  const joined = (from) => ["human", "mouse", "planarian", "fruitfly", "thalecress", "syn3a", "mpneumoniae"].flatMap((species) => from.of(species).filter((item) => !item.unit && item.size?.of && item.size.of !== organismOf(species) && [...(item.size.chains || []), ...(item.size.parts || [])].some((body) => body.protein || body.proteins)).map((item) => `${species} ${item.id}`));
  assert.deepEqual(joined(catalogue), []);
  assert.ok(catalogue.item("mouse", "machine:complex-i").size.chains.filter((chain) => chain.protein).length >= 40, "the mouse's own complex I: its chains are its proteins");
  const planted = structuredClone(raw.entries);
  planted.find((entry) => entry.species === "mouse" && entry.id === "atp-synthase").size.chains[0].protein = "P25705";
  assert.deepEqual(joined(new Catalogue({ ...raw, entries: planted }, scene)), ["mouse machine:atp-synthase"]);
  const asked = JSON.parse(execFileSync("python3", ["-I", "-c", `import json, sys; sys.path.insert(0, sys.argv[1]); import build_catalogue as b
def tried(rows, of, route=None):
    machine = {"kind": "made", "proteins": {"rows": rows}}
    try:
        return b.joined_to(machine, {"organism": "Mus musculus C57BL/6", "route": route}, {"of": of}, "made") is machine
    except b.Breach as error:
        return str(error)
print(json.dumps([tried([1], "Mus musculus"), tried([1], "Homo sapiens"), tried([1], "Mus musculus", "family"), tried([], "Homo sapiens")]))`, path.join(ROOT, "tools")], { encoding: "utf8" }));
  assert.deepEqual(asked.slice(0, 3), [true, false, false], "joined: the species' own, by its own records; not a relative's, nor by family");
  assert.match(asked[3], /no protein of the species is named with this machine, so no relative's size is borrowed for it/);
  // One model alone gives the thale cress's own pore: said as one, and its size as an indication from it.
  assert.match(howBig("thalecress", "machine:nuclear-pore"), /^A ring .* 130\.9 nm across and 67\.5 nm tall, with an opening of 44\.2 nm, by the viewer's own measure of a model, a structure of Arabidopsis thaliana: an indication, from one model\. The model: 9SOB/);
  // Laid along its strip (the measure's --frame-along), the arm standing on it, as its card says; the human entry's two kinds of
  // outer-arm heavy chain beside the alga's three, and that no source in hand gives another species'. Planted: laid along a part
  // the size does not hold, the card says nothing of it.
  assert.equal(arm.size.laid_along, "doublet");
  assert.match(howBig("planarian", "machine:axonemal-dynein"), /The human's entry 8J07 holds two kinds of outer-arm heavy chain, DNAH5 and DNAH9, four copies each in its 96 nm repeat, where the alga's arm drawn here holds three; no source in hand gives the number for the other species it is drawn for\..* Laid with a strip of its doublet's wall along the tray, the rest standing on it\./);
  assert.doesNotMatch(sizeWords(catalogue, { ...arm.size, laid_along: "stalk" }, { organism: "Schmidtea mediterranea", species: "planarian" }), /along the tray/);
  assert.deepEqual(arm.size.parts.find((part) => part.id === "doublet").axes[0], [1, 0, 0], "the strip's longest axis along the tray");
  assert.ok(arm.size.parts.find((part) => part.id === "arm").centre_nm[1] > arm.size.parts.find((part) => part.id === "doublet").centre_nm[1], "the arm above its strip");
  for (const [id, said] of [["unit.U04", /^This is not a structure of the current this unit names, .* What stands here is the human NaV1\.2 channel/], ["unit.U05", /^This is not a structure of the Kv1\.1 channel\. What stands here is the Kv1\.2 channel of the rat .* holds no whole Kv1\.1 channel, only a domain of one/], ["unit.U21", /^This is not a structure of the HCN2 channel\. What stands here is the human HCN4 channel .* chimeras of it with HCN1/], ["unit.U38", /the innexin-6 channel of the worm .* one kind of innexin in both halves/]]) assert.match(howBig("planarian", id), said, id);
  // The nuclear pore, a ring with an opening on both benches (16 December 2026): the range of the human pore's three models, which
  // model gives each end, an indication from models; drawn at one model's measure, never at a size worked out from several; on the
  // planarian's, of another organism, an approximation for this species.
  for (const species of ["planarian", "human"]) {
    const said = howBig(species, "machine:nuclear-pore");
    assert.match(said, species === "human" ? /^A ring/ : /^Drawn from 3 models of the Protein Data Bank, each a structure of Homo sapiens .* An approximation for this species/, species);
    assert.match(said, /A ring with an opening through its middle: 121\.5 to 159\.7 nm \(5A9Q to 7R5J\) across and 71\.4 to 76\.5 nm \(5A9Q to 7R5J\) tall, with an opening of 41\.1 to 73\.4 nm \(7R5K to 5A9Q\), by the viewer's own measure of (3|those) models/, species);
    assert.match(said, /an indication, from models, and not one number\..*Drawn at 7R5J's: 159\.7 nm across, 76\.5 tall, open 53\.1 nm, its axis upright; a ring is never drawn at a size worked out from several models\./, species);
  }
  assert.match(howBig("planarian", "machine:nuclear-pore"), /a structure of Homo sapiens \(one of Schmidtea mediterranea: none in hand\).* An approximation for this species/);
  assert.doesNotMatch(howBig("human", "machine:nuclear-pore"), /An approximation for this species|none in hand/);
  // The ring as the bench lays it out: as wide as its measure, as tall, open through its middle. Planted: its opening left out,
  // or as wide as the ring, it is no ring and no shape.
  const pore = catalogue.item("planarian", "machine:nuclear-pore");
  const laid = shapeOf(pore);
  assert.deepEqual([laid.kind, ...[laid.w, laid.d, laid.h, laid.bore].map((n) => Number(n.toFixed(3)))], ["ring", 15.97, 15.97, 7.65, 5.31], "in tens of nanometres");
  for (const opening_nm of [0, undefined, 159.7]) assert.equal(shapeOf({ ...pore, size: { ...pore.size, opening_nm } }), null, `a ring opened ${opening_nm} nm`);
  // Drawn on the bench as one mesh, open through its middle: a ray down its axis meets nothing of it, one through its wall meets
  // it. Planted: the same ring drawn with no opening is met down its axis, and the rule fails it.
  const { lens: planarianBench } = lensFor("planarian");
  const drawnPore = planarianBench.shapeMeshes.get("machine:nuclear-pore");
  assert.equal(drawnPore.entry.shape.kind, "ring");
  const open = (holder, radius) => {
    holder.updateMatrixWorld(true);
    const top = holder.localToWorld(new THREE.Vector3(radius, drawnPore.entry.shape.h + 5, 0));
    return new THREE.Raycaster(top, new THREE.Vector3(0, -1, 0)).intersectObject(holder, true).length === 0;
  };
  const wall = (drawnPore.entry.shape.bore + drawnPore.entry.shape.w) / 4;
  assert.ok(open(drawnPore.holder, 0) && !open(drawnPore.holder, wall), "open down its axis, solid through its wall");
  const shut = new THREE.Group().add(new THREE.Mesh(ringGeometry(0, drawnPore.entry.shape.w / 2, 0, drawnPore.entry.shape.h, 40)));
  shut.position.copy(drawnPore.holder.position);
  assert.ok(!open(shut, 0), "a ring drawn with no opening is met down its axis");
  assert.ok(planarianBench.cost().draws <= CEILING.draws && planarianBench.cost().triangles <= CEILING.triangles, JSON.stringify(planarianBench.cost()));
  // The filaments, a repeat along an axis on every bench whose own Protein atlas files their subunits' families (16 December
  // 2026): the human's, the mouse's, the fruit fly's, the thale cress's and the planarian's; none on a bacterium's, whose atlas
  // files no tubulin and no actin, nor on the structure benches. Each is the stretch its card says: its units carried by the
  // measured screw, the stretch as long as its count of steps.
  const filaments = Object.keys(core.benches).filter((species) => catalogue.item(species, "machine:microtubule") || catalogue.item(species, "machine:actin-filament"));
  assert.deepEqual(filaments.sort(), ["fruitfly", "human", "mouse", "planarian", "thalecress"]);
  // By the rule of each bench's other machines: on the planarian's, read by family, they are candidates by family (its card's
  // count of them rises by two, and of what its own records name stays 1); on the others, read from their own reviewed entries,
  // their own records name them. Planted: a filament counted as named by its own records on the planarian's bench.
  for (const species of filaments) for (const id of ["machine:microtubule", "machine:actin-filament"]) assert.match(describe(catalogue, species, id, { scene }).facts.find(([label]) => label === (species === "planarian" ? "Candidates by family" : "Named by"))[1], /^Its own Protein atlas files \d+ under /, `${species} ${id}`);
  assert.deepEqual(["named", "family"].map((key) => catalogue.counts("planarian")[key]), [1, 42]);
  assert.ok(["machine:microtubule", "machine:actin-filament"].every((id) => byFamily(catalogue.item("planarian", id))) && !byFamily(catalogue.item("human", "machine:microtubule")));
  const counted = new Catalogue({ ...raw, entries: raw.entries.map((entry) => (entry.species === "planarian" && entry.id === "microtubule" ? { ...entry, named: { ...entry.named, by: "its Protein atlas" } } : entry)) }, scene);
  assert.deepEqual(["named", "family"].map((key) => counted.counts("planarian")[key]), [2, 41], "planted: the rule's count catches a filament named by its own records");
  const tube = catalogue.item("planarian", "machine:microtubule"), rope = catalogue.item("human", "machine:actin-filament");
  assert.deepEqual([tube.size.shape, tube.size.entry, tube.size.around, tube.size.count, tube.size.length_nm], ["repeat", "7SJ7", 13, 12, 97.91]);
  assert.deepEqual([rope.size.shape, rope.size.entry, rope.size.around ?? null, rope.size.count, rope.size.length_nm], ["repeat", "8V2O", null, 36, 99.22]);
  assert.match(howBig("planarian", "machine:microtubule"), /^Drawn from Protein Data Bank entry 7SJ7, a structure of Homo sapiens \(one of Schmidtea mediterranea: none in hand\)\. An approximation for this species.* A filament 29\.1 nm across .* one tubulin dimer every 8\.16 nm along each of its 13 protofilaments.* Drawn: a stretch of 12 of its repeats along each protofilament, 156 tubulin dimers in all, 97\.9 nm long, of a filament that runs far longer/);
  assert.match(howBig("human", "machine:actin-filament"), /^A filament 9\.3 nm across .* one actin subunit every 2\.76 nm along it, each turned 166\.66° round the axis.* Drawn: a stretch of 36 of its repeats, 36 actin subunits, 99\.2 nm long, of a filament that runs far longer/);
  assert.doesNotMatch(howBig("human", "machine:actin-filament"), /approximation/, "the human's own structure");
  assert.match(howBig("mouse", "machine:actin-filament"), /^Drawn from Protein Data Bank entry \w+, a structure of Homo sapiens \(one of Mus musculus: none in hand\)\. An approximation for this species: the viewer has measured no whole structure of the mouse's own/);
  // Drawn: every unit placed by the screw, lying along the tray; the stretch's units span its length along the tray, less one
  // step (and, round a microtubule, the twelve steps up from the first protofilament to the last).
  const span = (bodies) => Math.max(...bodies.map((body) => body.centre_nm[0])) - Math.min(...bodies.map((body) => body.centre_nm[0]));
  const laidTube = shapeOf(tube), laidRope = shapeOf(rope);
  assert.ok(laidTube.repeat && laidTube.chains.length === 156 && laidRope.chains.length === 36);
  assert.ok(Math.abs(span(laidTube.chains) - (11 * tube.size.along.rise_nm + 12 * tube.size.screw.rise_nm)) < 0.01, String(span(laidTube.chains)));
  assert.ok(Math.abs(span(laidRope.chains) - 35 * rope.size.screw.rise_nm) < 0.01, String(span(laidRope.chains)));
  // Each unit at the same distance from the axis as the measure's unit: a tube, not a rod.
  const fromAxis = (body) => Math.hypot(body.centre_nm[1], body.centre_nm[2]);
  assert.ok(laidTube.chains.every((body) => Math.abs(fromAxis(body) - Math.hypot(tube.size.unit.centre_nm[0], tube.size.unit.centre_nm[2])) < 1e-6));
  // Planted: a stretch whose stated length is not its count of steps, a count of one, a step along with no count round, a
  // unit with no axes: no shape, and a card.
  for (const planted of [{ length_nm: 120 }, { count: 1, length_nm: rope.size.screw.rise_nm }, { unit: { ...rope.size.unit, axes: undefined } }]) assert.equal(shapeOf({ ...rope, size: { ...rope.size, ...planted } }), null, JSON.stringify(Object.keys(planted)));
  assert.equal(shapeOf({ ...tube, size: { ...tube.size, around: undefined } }), null, "a step along with no count round");
  // Its outline is the bench's instanced outlines; it never coarsens the other machines': the detail is set by them alone.
  for (const species of ["mouse", "fruitfly", "thalecress"]) {
    const { lens } = lensFor(species);
    const others = lens.outlineItems.filter((item) => !item.entry.shape.repeat).length;
    const detail = [[16, 12], [12, 9], [10, 8], [8, 6]].find(([across, down]) => others * across * down * 2 <= 30000) || [8, 6];
    assert.deepEqual(lens.outlineDetail, detail, species);
    assert.ok(lens.outlineItems.length - others === 192, `${species}: the two stretches' 192 units are outlines too`);
    assert.ok(lens.cost().draws <= CEILING.draws && lens.cost().triangles <= CEILING.triangles, `${species}: ${JSON.stringify(lens.cost())}`);
  }
  // The tool refuses a repeat whose stretch names no count, or a count of one, and a screw round a microtubule that does not
  // close in a whole number of steps (a twist of 27° gives 13.3); the measure as it is gives the stretch the card says.
  const spec = overlay.measures["human-microtubule"];
  const refused = JSON.parse(execFileSync("python3", ["-I", "-c", `import json, sys; sys.path.insert(0, sys.argv[1]); import build_catalogue as b
spec, record = json.loads(sys.argv[2]), json.load(open(sys.argv[3]))
def tried(spec, record):
    try:
        size = b.repeat_from_record(spec, record, "planted", lambda key: key)
        return [size["count"], size["around"], size["length_nm"]]
    except b.Breach as error:
        return str(error)
bent = json.loads(json.dumps(record)); bent["measured"]["7SJ7"]["screw"]["twist_deg"] = -27.0
print(json.dumps([tried(spec, record), tried({**spec, "stretch": {}}, record), tried({**spec, "stretch": {"count": 1}}, record), tried(spec, bent)]))`, path.join(ROOT, "tools"), JSON.stringify(spec), path.join(ROOT, spec.file)], { encoding: "utf8" }));
  assert.deepEqual(refused[0], [12, 13, 97.91]);
  assert.match(refused[1], /names how many repeats are drawn/);
  assert.match(refused[2], /names how many repeats are drawn/);
  assert.match(refused[3], /does not close in a whole number of steps/);
  // Each such size says whose structure it is and that it is an approximation for this species; no protein of the relative's structure is joined to the planarian's candidates; the human's own bench says neither.
  for (const id of ["machine:proteasome", "machine:atp-synthase", "machine:ribosome", "unit.U39"]) assert.match(howBig("planarian", id), /a structure of Homo sapiens \(one of Schmidtea mediterranea: none in hand\).* An approximation for this species: the Protein Data Bank holds no structure of Schmidtea mediterranea/, id);
  assert.doesNotMatch(howBig("human", "machine:proteasome"), /An approximation for this species/);
  assert.ok(!catalogue.item("planarian", "machine:proteasome").size.chains.some((chain) => chain.protein) && !catalogue.item("planarian", "machine:proteasome").size.parts.some((part) => part.proteins?.length), "candidates by family are joined to no chain or part of the human structure");
  assert.ok(catalogue.item("human", "machine:proteasome").size.chains.some((chain) => chain.protein), "the human's own chains keep their proteins");
  // Every unit of the animals' benches has a size since 22 December 2026: of its own protein's structure, or of a relative's that
  // stands in for it (Kv1.1 is not Kv1.2; a current is no one channel). What each panel must say first is worked out here from the
  // records alone, never from the panel's own words: the measured file's entities against the unit's gene products by their
  // UniProt names, and the structure's organism against the species'.
  const units = Object.keys(raw.unit_sizes.units).sort();
  assert.deepEqual([units.length, units.filter((id) => raw.unit_sizes.units[id].found.stand_in).length, raw.unit_sizes.no_size || null], [41, 16, null]);
  const nameOf = new Map(readFileSync(path.join(ROOT, "data/proteins/human/proteins.tsv"), "utf8").split("\n").map((line) => line.split("\t")).map(([, gene, name]) => [gene, name]));
  const loose = (name) => String(name).toLowerCase().replace(/,.*fusion/, "").replace(/[-,]/g, " ").replace(/\s+/g, " ").trim();
  // Three entries whose own names for the protein are not UniProt's (read by hand): type 3 IP3 receptor, Kv3.1 and Kv1.3's fusion.
  const READ = { "6DQJ": "ITPR3", "7PHH": "KCNC1" };
  const ownProtein = (unit, size) => {
    const certain = unit.sections.find((section) => section.key === "products").items.filter(({ detail }) => !/auxiliary|inference|cited model|label/.test(detail || "")).map(({ label }) => label);
    const measured = Object.values(read(size.from).measured)[0].entities.map(({ description }) => loose(description));
    return certain.some((gene) => measured.includes(loose(nameOf.get(gene))) || READ[size.entry] === gene);
  };
  /** What is wrong with the words of a size that is not of the species' own organism, or not of the unit's own protein. */
  const untold = (from, species, item) => {
    const panel = describe(from, species, item.id, { scene }), all = panel.facts.find(([label]) => label === "How big")[1], words = all.slice(Math.max(0, all.indexOf("The viewer's measure of a structure: "))), first = words.split(/\d nm\b/)[0], out = [];
    const { size, unit } = item, family = unit?.species?.[species]?.finding === "different family" && unit.id === "unit.U36";
    const own = !unit || family || ownProtein(unit, size);
    if (!own && !(first.startsWith("This is not a structure of ") && first.includes("an approximation for this unit") && first.includes(size.of) && first.includes(size.entry))) out.push("a relative's structure, and its size does not say first that it is not of what the unit names");
    if (!own && (/of its own kind/.test(panel.note) || !panel.chips.some(({ label }) => label === "A relative's shape"))) out.push("a stand-in that reads as the unit's own protein");
    if (own && /This is not a structure of/.test(words)) out.push("its own protein's structure, said not to be");
    const elsewhere = size.of && !size.of.startsWith(raw.benches[species].organism || read(`data/species/${species}.json`).organism);
    if (elsewhere && !(first.includes(`a structure of ${size.of}`) && first.includes("An approximation for this species"))) out.push("another organism's structure, and its size does not say so first");
    if (size.of && !elsewhere && /An approximation for this species/.test(words)) out.push("its own organism's structure, said to be an approximation");
    return out;
  };
  const wrong = (from, among) => among.flatMap((species) => from.of(species).filter((item) => item.size?.of).flatMap((item) => untold(from, species, item).map((why) => `${species} ${item.id}: ${why}`)));
  const BENCHES = ["human", "mouse", "planarian", "fruitfly", "thalecress"];
  assert.deepEqual(wrong(catalogue, BENCHES), []);
  // On every bench (23 December 2026, after a review found three cards that did not): where a structure is not of the species' own
  // organism, or holds another's chains, that organism is named before the first size, in the machine's panel and in each part's.
  // The vault's panel gives two published sizes first, each with whose it is, so its rule begins at the viewer's own measure.
  const two = (name) => String(name || "").split(/\s+/).slice(0, 2).join(" ");
  const SIZE = /\d[\d.,]*\s*(?:nm|µm)\b|\d[\d.,]* (?:by|×) \d/;
  const checked = {};
  const sizeFirst = (species, item, panelOf = (id) => (id === item.id ? describe(catalogue, species, id, { scene }) : describePart(catalogue, species, item.id, id, { scene }))) => {
    const { size, entry } = item, own = raw.benches[species].organism || read(`data/species/${species}.json`).organism;
    if (!size.of) return size.entry || size.shape === "measured" ? [`${species} ${item.id}: a structure's size that names no organism`] : []; // a size the species' file states, of its own cell
    const others = [...new Set(entry?.structures ? size.chains.map((chain) => chain.organism) : [size.of])].filter((name) => two(name) !== two(own) && !/^No source organism/.test(name));
    if (!others.length) return [];
    checked[species] = (checked[species] || 0) + 1;
    const said = (id) => {
      const facts = panelOf(id).facts.filter(([label]) => entry?.structures || id !== item.id || label === "How big").map((fact) => fact.join(": ")).join(" ");
      return entry?.gathered?.vault && id === item.id ? facts.slice(facts.indexOf("The viewer's measure of a structure: ")) : facts;
    };
    // A structure bench's part is a chain, whose own organism its panel gives first.
    const parts = entry?.structures ? [] : [...(size.parts || []), ...(size.chains || [])].map((part) => part.id);
    return [item.id, ...parts].filter((id) => { const words = said(id), at = words.search(SIZE); return at < 0 || !others.every((name) => words.slice(0, at).includes(name)); }).map((id) => `${species} ${id === item.id ? id : `${item.id}:${id}`}: a size before whose structure it is`);
  };
  const benches = Object.keys(core.benches), drawnOf = (species) => catalogue.of(species).filter((item) => item.size);
  assert.deepEqual(benches.flatMap((species) => drawnOf(species).flatMap((item) => sizeFirst(species, item))), []);
  assert.deepEqual(benches.filter((species) => !checked[species]), [], "every bench has at least one such structure, so none passes unread");
  // Planted: the words as they were (the size, then the entry), a part's size before its entry, a structure bench's span before its organisms, a size with no organism.
  const reversed = (panel) => ({ ...panel, facts: [...panel.facts].reverse().map(([label, words]) => [label, label === "How big" ? `26.1 by 21.1 by 17.3 nm. ${words}` : words]) });
  const [ribosome, chimera] = [catalogue.item("syn3a", "machine:ribosome"), catalogue.item("physarum", "machine:actin-fragmin-complex")];
  assert.deepEqual(sizeFirst("syn3a", ribosome, (id) => reversed(id === ribosome.id ? describe(catalogue, "syn3a", id, { scene }) : describePart(catalogue, "syn3a", ribosome.id, id, { scene }))), ["syn3a machine:ribosome", "syn3a machine:ribosome:large", "syn3a machine:ribosome:small"].map((id) => `${id}: a size before whose structure it is`));
  assert.deepEqual(sizeFirst("physarum", chimera, (id) => reversed(describe(catalogue, "physarum", id, { scene }))), ["physarum machine:actin-fragmin-complex: a size before whose structure it is"]);
  assert.match(sizeFirst("syn3a", { ...ribosome, size: { ...ribosome.size, of: undefined } })[0], /names no organism/);
  // Planted: a species with no sentence for a relative's size; Kv1.2's channel given to Kv1.1 as its own; a stand-in with no words
  // of its own (no size at all, a card); and in the builder a stand-in that does not say why, and a species with no sentence.
  const unsaid = new Catalogue({ ...raw, borrowed_sizes: { species: { ...raw.borrowed_sizes.species, mouse: undefined } } }, scene);
  assert.ok(wrong(unsaid, ["mouse"]).some((line) => /^mouse machine:ribosome: another organism's structure/.test(line)) && !wrong(unsaid, ["planarian"]).length);
  const given = (size) => new Catalogue({ ...raw, unit_sizes: { ...raw.unit_sizes, units: { ...raw.unit_sizes.units, "unit.U05": { found: size } } } }, scene);
  assert.deepEqual(wrong(given(raw.unit_sizes.units["unit.U06"].found), ["human"]), ["human unit.U05: a relative's structure, and its size does not say first that it is not of what the unit names", "human unit.U05: a stand-in that reads as the unit's own protein"]);
  assert.equal(given({ as: "unit.U06", finding: "found" }).item("human", "unit.U05").size, null);
  const kept = JSON.parse(execFileSync("python3", ["-I", "-c", `import copy, json, sys; sys.path.insert(0, sys.argv[1]); import build_catalogue as b
overlay = b.read(b.ROOT / "data" / "catalogue" / "overlay.json")
def tried(change):
    planted = copy.deepcopy(overlay); change(planted["unit_sizes"]["units"])
    try:
        return len(b.unit_measures(planted, set(), lambda key: key))
    except b.Breach as error:
        return str(error)
print(json.dumps([tried(lambda units: None), tried(lambda units: units["unit.U05"]["found"]["stand_in"].pop("why")), tried(lambda units: units["unit.U05"]["found"].pop("stand_in"))]))`, path.join(ROOT, "tools")], { encoding: "utf8" }));
  assert.equal(kept[0], 41);
  for (const said of kept.slice(1)) assert.match(said, /^unit_sizes unit\.U05: a relative's structure stands in for it, and its stand_in does not say/);
  for (const species of ["ecoli", "syn3a", "mpneumoniae"]) assert.equal(catalogue.of(species).filter((item) => item.unit && item.size).length, 0, species);
  assert.deepEqual(catalogue.of("thalecress").filter((item) => item.unit && item.size).map((item) => item.id), ["unit.U40", "unit.U41", "unit.U44", "unit.U45"], "the plant: the four units its atlas finds there (two calcium pumps and the two cotransporters of chloride)");
  // The gap-junction unit: a connexin channel where the species builds it of connexins, an innexin channel where of innexins.
  assert.equal(catalogue.item("human", "unit.U36").size.entry, "7Z22");
  assert.equal(catalogue.item("mouse", "unit.U36").size.entry, "7Z22");
  assert.equal(catalogue.item("planarian", "unit.U36").size.entry, "5H1R");
  assert.equal(catalogue.item("fruitfly", "unit.U36").size.entry, "5H1R");
  // Where the shape is of the family the species has, the panel does not repeat the atlas's line that the shape drawn is of
  // the family the engine's law names: it says whose family the shape here is. A species that builds it of connexins keeps none.
  const said = (species) => describe(catalogue, species, "unit.U36", { scene }).finding?.more || "";
  assert.match(said("planarian"), /The shape drawn here is of the family this species has\.$/);
  assert.doesNotMatch(said("planarian"), /the shape drawn, the assembly/);
  assert.doesNotMatch(said("human"), /The shape drawn here/);
  // Said plainly: whose structure it is, and that none of the species' own is in hand.
  const big = (species, id) => describe(catalogue, species, id, { scene }).facts.find(([label]) => label === "How big")[1];
  assert.match(big("planarian", "machine:ribosome"), /a structure of Homo sapiens \(one of Schmidtea mediterranea: none in hand\)/);
  assert.match(big("planarian", "machine:ribosome"), /RACK1 \(entity 70\), whose name says neither subunit, stands in the small subunit/);
  assert.doesNotMatch(big("human", "machine:ribosome"), /none in hand/);
  assert.match(big("human", "unit.U06"), /a structure of Rattus norvegicus \(one of Homo sapiens: none in hand\)/);
  assert.match(big("fruitfly", "unit.U36"), /a structure of Caenorhabditis elegans \(one of Drosophila melanogaster: none in hand\)/);
  assert.match(big("mouse", "unit.U41"), /Of its one kind of chain, \d+% of the sequence/);
  // Where the species' file says whose structure it is (\`whose\`), its words stand, and no second sentence of it is added.
  for (const species of SPECIES) {
    const size = catalogue.item(species, "machine:ribosome")?.size;
    if (!size?.whose) continue;
    assert.doesNotMatch(big(species, "machine:ribosome"), /none in hand/, species);
    assert.ok(big(species, "machine:ribosome").includes(size.whose), species);
    assert.doesNotMatch(describePart(catalogue, species, "machine:ribosome", "large", { scene }).facts.find(([label]) => label === "Measured from")[1], /none in hand/, species);
  }
  // A unit with a size says it is drawn to scale; one with none keeps the card's words.
  const unit = describe(catalogue, "fruitfly", "unit.U36", { scene });
  assert.equal(unit.swatch, "mach-sized");
  assert.match(unit.note, /^A unit of the law inventory, and a protein assembly\..*drawn to scale from the viewer's own measure of a structure of the family Fruit fly's atlas finds it built from/);
  assert.match(describe(catalogue, "human", "unit.U39", { scene }).note, /of its own kind: an illustration, not the structure\.$/);
  assert.match(describe(catalogue, "planarian", "unit.U05", { scene }).note, /own measure of a structure, but not of the Kv1\.1 channel: the Kv1\.2 channel of the rat stands in for it: an illustration, not the structure\.$/);
  assert.match(big("planarian", "unit.U33"), /^This is not a structure of the channel this unit names, .* What stands here is the human BK channel \(Slo1\) \(Protein Data Bank entry 6V38, a structure of Homo sapiens\), an approximation for this unit\./);
  assert.match(describePart(catalogue, "planarian", "unit.U17", "channel", { scene }).facts.find(([label]) => label === "Measured from")[1], /It is of the human Kv4\.2 channel with its partners KChIP1 and DPP6, not of the current this unit names/);
  // With no size, a card and its words.
  assert.match(describe(given(undefined), "planarian", "unit.U05", { scene }).note, /No size of it is in hand, so it is a card, not a shape\.$/);
  // Nothing on a sized unit's panel says it is modelled, qualified or judged.
  for (const id of units) assert.doesNotMatch(JSON.stringify(describe(catalogue, "mouse", id, { scene }).facts), /\bmodell?ed\b|qualified|judged/i, id);
  // Its parts and chains are chosen under the unit's id, and their panels say whose structure they are of.
  const { lens } = lensFor("planarian");
  lens.setSelection("unit.U39");
  assert.equal(lens.built.get("unit.U39").level, 2);
  assert.deepEqual([...lens.built.get("unit.U39").ids].sort(), ["unit.U39:alpha", "unit.U39:beta", "unit.U39:gamma"]);
  assert.ok(lens.has("unit.U39:alpha"));
  const alpha = lens.describe("unit.U39:alpha");
  assert.match(alpha.label, /α, the pump/);
  assert.match(alpha.facts.find(([label]) => label === "Measured from")[1], /7E1Z, a structure of Homo sapiens \(one of Schmidtea mediterranea: none in hand\)/);
  // Named by an address before its machine shows it, a part (or a chain) still opens: its machine drawn at its level.
  const { lens: fresh } = lensFor("planarian");
  assert.ok(fresh.has("unit.U39:beta") && !fresh.has("unit.U39:delta") && !fresh.has("unit.U05:alpha"));
  fresh.setSelection("unit.U39:beta");
  assert.deepEqual([fresh.selected, fresh.selectedPart, fresh.built.get("unit.U39").level], ["unit.U39", "unit.U39:beta", 2]);
  assert.match(fresh.describe("unit.U39:beta").label, /β, outside the cell/);
  fresh.setSelection("unit.U36:chain-C");
  assert.deepEqual([fresh.selected, fresh.selectedPart, fresh.built.get("unit.U36").level], ["unit.U36", "unit.U36:chain-C", 3]);
  assert.equal(fresh.built.get("unit.U39").group, null, "the machine chosen before is an outline again");
  lens.setSelection("unit.U36");
  lens.setMode("3");
  const shades = lens.bodyColours("unit.U36");
  assert.ok(new Set(shades).size >= 2, "the chains of one kind are told apart by the hemichannel that holds them");
  assert.notEqual(shades[0], shades[8], "the two hemichannels differ");
  // A machine or unit chosen is never as pale as those that are not: at Subunits a body of it at least is within a tenth of the way
  // from its full colour (its part's hue, or its tray's) to the ground, and with one kind of chain and no named part every body is within a seventh of the way to the ground;
  // at Shape a chain that no part holds has that colour too (22 December 2026: the BK channel stood washed out). Planted: the shades
  // it had then.
  const paleness = (view, id) => {
    const { bodies } = view.built.get(id).bodies.userData, palette = view.stage.palette;
    const group = palette[GROUP_HUE[view.shapeMeshes.get(id).entry.group]] || palette.ghost, ground = new THREE.Color(palette.bg);
    return bodies.map((body, index) => {
      const full = new THREE.Color(palette[body.hue] || group), now = new THREE.Color();
      view.built.get(id).bodies.getColorAt(index, now);
      const all = Math.hypot(ground.r - full.r, ground.g - full.g, ground.b - full.b);
      return Math.hypot(now.r - full.r, now.g - full.g, now.b - full.b) / all;
    });
  };
  const washed = (view, id) => { const pale = paleness(view, id); return Math.min(...pale) > 0.1 || (!view.item(id).size.parts.length && new Set(view.item(id).size.chains.map((chain) => chain.entity)).size === 1 && Math.max(...pale) > 1 / 7); };
  for (const species of SPECIES) {
    const { lens: bench } = lensFor(species);
    for (const item of catalogue.of(species).filter((value) => value.size?.shape === "measured" && value.size.chains?.length > 1)) {
      bench.setSelection(item.id);
      bench.setMode("3");
      assert.ok(!washed(bench, item.id), `${species} ${item.id}: ${paleness(bench, item.id).map((share) => share.toFixed(2)).join(" ")}`);
      const [first] = item.size.chains, part = item.size.parts.find((value) => value.entities?.includes(first.entity) || value.chains?.includes(first.id));
      if (!part && !first.hue) assert.equal(bench.surfaceColour(bench.shapeMeshes.get(item.id).entry)(null, "protein", first).getHexString(), new THREE.Color(bench.stage.palette[GROUP_HUE[item.group]] || bench.stage.palette.ghost).getHexString(), `${species} ${item.id}: at Shape`);
    }
  }
  lens.setSelection("unit.U33");
  assert.equal(lens.built.get("unit.U33").level, 3, "with no named part it opens at its chains");
  assert.ok(!washed(lens, "unit.U33"));
  lens.built.get("unit.U33").bodies.userData.bodies.forEach((body, index) => { body.shade = 0.7 + (index % 2) * 0.3; });
  lens.shadeParts("unit.U33");
  assert.ok(washed(lens, "unit.U33"));
  // A unit of like chains stands on the axis they turn about (22 December 2026), wherever its measure gives one: a ring's chains at
  // one height and one distance from it. Planted: the same channel on its side.
  const lying = (size) => [...(size.parts.length ? size.parts : [null])].some((part) => {
    const like = size.chains.filter((chain) => chain.entity === size.chains[0].entity && (!part || part.entities?.includes(chain.entity) || part.chains?.includes(chain.id)));
    if (like.length < 2) return false;
    const heights = like.map((chain) => chain.centre_nm[1]), out = like.map((chain) => Math.hypot(chain.centre_nm[0], chain.centre_nm[2]));
    return Math.max(...heights) - Math.min(...heights) > 0.2 || Math.max(...out) - Math.min(...out) > 0.2;
  });
  const upright = units.map((id) => catalogue.item("human", id).size).filter((size) => size.chains.length > 1);
  assert.deepEqual(upright.filter(lying).map((size) => size.entry), []);
  for (const id of ["unit.U07", "unit.U11", "unit.U13", "unit.U19", "unit.U20", "unit.U22", "unit.U33"]) assert.match(big("human", id), /it stands on its pore, the axis its four chains turn about, the outside of the cell up/, id);
  const bk = catalogue.item("human", "unit.U33").size;
  assert.ok(lying({ ...bk, chains: bk.chains.map((chain) => ({ ...chain, centre_nm: [chain.centre_nm[1], chain.centre_nm[0], chain.centre_nm[2]] })) }));
});

test("a measured machine chosen shows its parts, each in its own shade, and each can be chosen", () => {
  const { lens } = lensFor("ecoli");
  lens.setSelection("machine:ribosome");
  const built = lens.built.get("machine:ribosome");
  assert.equal(built.level, 2);
  assert.equal(lens.outlineItems.filter((item) => item.id === "machine:ribosome").length, 2, "its outline is two instances of the bench's outlines");
  assert.deepEqual([...built.ids].sort(), ["machine:ribosome:large", "machine:ribosome:small"]);
  const [large, small] = lens.bodyColours("machine:ribosome");
  assert.notEqual(large, small, "the two subunits are told apart");
  // While it is chosen, every other machine is faint.
  const other = lens.outlineItems.findIndex((item) => item.id === "machine:hslv");
  const colourOf = (index) => lens.outlines.getColorAt(index, new THREE.Color()) ?? (() => { const c = new THREE.Color(); lens.outlines.getColorAt(index, c); return c; })();
  const faintNow = colourOf(other).getHexString();
  assert.ok(lens.has("machine:ribosome:small") && /Small subunit/.test(lens.describe("machine:ribosome:small").label));
  lens.setSelection(null);
  assert.notEqual(colourOf(other).getHexString(), faintNow, "let go, the others are in their colours again");
  assert.equal(lens.built.get("machine:ribosome").level, 1, "let go, it is an outline again");
  assert.equal(lens.built.get("machine:ribosome").group, null, "drawn by the bench's instanced outlines, with no bodies of its own");
});

test("the ATP synthase stands as its measured parts, ring below head, and shows its parts and then each chain", () => {
  const { lens } = lensFor("ecoli");
  const atp = catalogue.item("ecoli", "machine:atp-synthase").entry.size;
  assert.deepEqual(atp.parts.map((part) => part.id), ["head", "central-stalk", "peripheral-stalk", "ring", "stator-foot"]);
  const at = (id) => atp.parts.find((part) => part.id === id).centre_nm[1];
  assert.ok(at("ring") < at("central-stalk") && at("central-stalk") < at("head"), "the frame runs from the ring to the head: the ring stands lowest");
  // The frame's own axis: the head stands straight above the ring, so the ring's extent along y is its extent across the membrane.
  const centre = (id) => atp.parts.find((part) => part.id === id).centre_nm;
  const [dx, dy, dz] = centre("head").map((n, k) => n - centre("ring")[k]);
  assert.ok(Math.hypot(dx, dz) < 0.02 * Math.abs(dy), JSON.stringify([dx, dy, dz]));
  assert.equal(atp.chains.length, 22, "α3 β3 γ δ ε a b2 c10");
  assert.deepEqual(levelsOf(catalogue.item("ecoli", "machine:atp-synthase")).map((level) => level.label), ["Outline", "Parts", "Subunits", "Shape"]);
  assert.deepEqual(levelsOf(catalogue.item("ecoli", "machine:lon")).map((level) => level.label), ["Outline", "Subunits", "Shape"], "Lon has no named parts: its whole, then its six chains, then its shape");
  lens.setSelection("machine:atp-synthase");
  assert.equal(lens.built.get("machine:atp-synthase").level, 2);
  assert.equal(lens.built.get("machine:atp-synthase").ids.size, 5);
  const slab = lens.built.get("machine:atp-synthase").group.children.find((mesh) => mesh.userData.slab);
  assert.ok(slab, "where its membrane lies, as thick as the ring reaches along its axis");
  const ring = atp.parts.find((part) => part.id === "ring");
  // Centred on the ring, as thick as the ring's farthest atoms reach along the axis (the frame's axis is the ring's first, nearly).
  assert.ok(Math.abs(slab.position.y - ring.centre_nm[1] / UNIT_NM) < 1e-9 && Math.abs(slab.geometry.parameters.height * UNIT_NM - ring.farthest_nm[0]) < 0.1, String(slab.geometry.parameters.height * UNIT_NM));
  assert.match(describe(catalogue, "ecoli", "machine:atp-synthase", { scene }).facts.find(([label]) => label === "How big")[1], new RegExp(`as thick as the ring's farthest atoms reach along the machine's axis: ${slab.geometry.parameters.height * UNIT_NM >= 6.65 && slab.geometry.parameters.height * UNIT_NM < 6.75 ? "6\\.7" : "x"} nm\\.`));
  // It stays inside its tray, wider than the machine, and is no part that can be chosen.
  lens.root.updateMatrixWorld(true);
  const placed = lens.layout.items.find((item) => item.id === "machine:atp-synthase");
  const tray = lens.layout.trays.find((value) => value.group === placed.group);
  const box = new THREE.Box3().setFromObject(slab);
  assert.ok(box.min.x >= tray.x - tray.w / 2 && box.max.x <= tray.x + tray.w / 2 && box.min.z >= tray.z - tray.d / 2 && box.max.z <= tray.z + tray.d / 2, JSON.stringify([box, tray]));
  assert.ok(box.max.x - box.min.x > placed.w && slab.userData.unpickable);
  lens.setMode("3");
  assert.equal(lens.built.get("machine:atp-synthase").ids.size, 22);
  assert.match(lens.describe("machine:atp-synthase:chain-A").label, /ATP synthase subunit alpha, chain A/);
  lens.setSelection("machine:lon");
  assert.equal(lens.built.get("machine:lon").level, 3, "chosen, Lon goes to its first deeper level, its chains");
  const words = describe(catalogue, "ecoli", "machine:atp-synthase", { scene }).facts.find(([label]) => label === "How big")[1];
  assert.match(words, /Protein Data Bank entry 6OQR, a structure of Escherichia coli/);
  assert.match(words, /Drawn as its chains' ellipsoids, each at its measured size, centre and axes, in the colour of the part that holds it/);
  // At Parts each part is its chains, in one colour, chosen as the part: the peripheral stalk is its three chains, not one slab.
  lens.setSelection("machine:atp-synthase");
  lens.setMode("2");
  const parts = lens.built.get("machine:atp-synthase");
  assert.equal(parts.bodies.count, 22, "its 22 chains, drawn as its five parts");
  const stalk = parts.bodies.userData.bodies.filter((body) => body.id === "machine:atp-synthase:peripheral-stalk");
  assert.equal(stalk.length, 3, "b2 and δ");
  assert.equal(new Set(lens.bodyColours("machine:atp-synthase").filter((_, index) => parts.bodies.userData.bodies[index].id === "machine:atp-synthase:head")).size, 1, "a part in one colour");
  assert.match(lens.describe("machine:atp-synthase:peripheral-stalk").facts.find(([label]) => label === "Drawn as")[1], /^Its 3 chains' ellipsoids/);
});

test("a species the catalogue holds no bench for says so, by rule: its units of the law inventory stand alone", () => {
  // A catalogue made here without the mouse's bench: the mouse, which has an atlas, is shown for its units and the card says why.
  const without = { ...raw, benches: Object.fromEntries(Object.entries(raw.benches).filter(([id]) => id !== "mouse")), entries: raw.entries.filter((entry) => entry.species !== "mouse") };
  const { lens } = lensFor("mouse", { raw: { ...scene, catalogue: without } });
  // Its units are cards where the catalogue gives them no size (the mouse's have sizes; the frog's, today, none).
  assert.equal(lens.chrome().card.notice, `No bench of machines has been gathered for Mouse yet: only the units of the law inventory that its atlas finds stand here${lens.counts.sized ? "" : ", each a card"}.`);
  assert.ok(lens.catalogue.of("mouse").every((item) => item.unit), "nothing but its units");
  // A species with its bench says nothing of it; and in the scene as built, every species with an atlas and no bench says the same.
  assert.doesNotMatch(lensFor("mouse").lens.chrome().card.notice || "", /No bench/);
  for (const atlas of (scene.proteins.atlases || []).filter((item) => !item.reference && !catalogue.species.includes(item.id))) assert.match(lensFor(atlas.id).lens.chrome().card.notice, /^No bench of machines has been gathered for .+ yet/, atlas.id);
});

test("the legend names every mark that is drawn, and the card says what is and is not in hand", () => {
  const { lens } = lensFor("thalecress", { raw: bareScene });
  const chrome = lens.chrome();
  assert.ok(!chrome.legend.items.some((item) => item.id === "mach-sized"), "no shape is drawn where no size is in hand");
  assert.match(chrome.card.notice, /^No machine of Thale cress has a size in hand/);
  assert.ok(chrome.card.species.options.length > 1);
  const { lens: ecoli } = lensFor("ecoli");
  // E. coli's bench has no card left (13 December 2026), so its legend names none; Syn3A's, with shapes and cards, names both. Each has a shelf of cell structures, and its mark (23 December 2026).
  assert.deepEqual(ecoli.chrome().legend.items.filter((item) => MARKS.some((mark) => mark.id === item.id)).map((item) => item.id), ["mach-sized", "mach-organelle", "mach-chosen"]);
  // Every group of the catalogue's trays has its colour on the bench and its swatch in the legend, in the same token (Dividing the cell had none in the legend until 13 December 2026); the organelles stand on the shelf, with a mark of their own.
  for (const group of raw.groups.filter((value) => value.id !== "organelles")) assert.ok(GROUP_HUE[group.id] && MACHINES_CSS.includes(`.swatch-mach-g-${group.id} { background: var(--${GROUP_HUE[group.id].replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}); }`), group.id);
  assert.deepEqual(lensFor("syn3a").lens.chrome().legend.items.filter((item) => MARKS.some((mark) => mark.id === item.id)).map((item) => item.id), ["mach-sized", "mach-card", "mach-organelle", "mach-chosen"]);
  ecoli.setSelection("machine:flagellar-motor");
  assert.deepEqual(ecoli.chrome().card.modes.options.map(([, label]) => label), ["Outline", "Parts", "Subunits"]);
});

test("the page offers it second among the tabs, owning the ids it makes, and keeps the rest of the order", () => {
  const viewer = readFileSync(path.join(ROOT, "src", "ui", "viewer.js"), "utf8");
  const list = viewer.slice(viewer.indexOf("const LENSES = ["), viewer.indexOf("];", viewer.indexOf("const LENSES = [")));
  assert.deepEqual([...list.matchAll(/\{ id: "([a-z]+)"/g)].map((match) => match[1]), ["cell", "machines", "proteins", "engine", "laws", "experiments"]);
  const entry = list.split("\n").find((line) => line.includes('id: "machines"'));
  for (const word of ["needs: (scene) => scene.catalogue?.entries?.length || Object.keys(scene.catalogue?.benches || {}).length", "owns: machinesOwn", "doorsFor: machinesDoors", "textSections: machinesSections", "present: machinesPresent", "styles: MACHINES_CSS"]) assert.ok(entry.includes(word), word);
  // The view shown keeps an id it holds itself: a closer view in the Cell view keeps machine:<id>.
  assert.match(viewer, /const owner = id && !this\.current\?\.has\?\.\(id\) && this\.views\?\.find/);
});

test("the dossiers on the benches: which machines, named by what, their proteins by tier, their counts, and the way to and from the atlas", () => {
  const dossier = (species) => read(`data/catalogue/dossiers/${species}.json`);
  // Every machine a dossier names is on its species' bench; the overlay's entry stands where both name one.
  for (const species of ["ecoli", "human"]) {
    const kinds = dossier(species).machines.map((machine) => `machine:${machine.kind}`);
    for (const id of kinds) assert.ok(catalogue.item(species, id), `${species}: ${id}`);
  }
  assert.equal(catalogue.of("ecoli").filter((item) => !item.unit).length, 27); // its dossier's 24 (21 until 29 December 2026), and the pilus's rod, the porins and FtsZ, which its species' file names (13 December 2026)
  assert.equal(catalogue.of("human").filter((item) => !item.unit).length, 45); // 42 (32 until 29 December 2026), the vault (19 November 2026) and the two filaments (16 December 2026)
  const words = (species, id) => describe(catalogue, species, id, { scene });
  const fact = (panel, label) => panel.facts.find(([name]) => name === label)?.[1];
  const rnap = words("ecoli", "machine:rna-polymerase");
  assert.match(fact(rnap, "Named by"), /^E\. coli's file: “/, "the species' file names it, as decided");
  assert.match(fact(rnap, "Also named by"), /reviewed UniProt entries carry the Gene Ontology's term/);
  // A count from an open paper: the number, what it counts, in what cell, the paper and where in it.
  assert.match(fact(rnap, "How many"), /^1,844 per cell: RNA polymerase: .*, in wild-type cells grown in M9 glucose medium \(.*2023.*, RESULTS > .*paragraph 1\)$/);
  // Its proteins by tier, each said as such.
  const proteasome = words("human", "machine:proteasome");
  assert.deepEqual(proteasome.sections.map((section) => section.title).filter((title) => /^Its parts|^Named with/.test(title)), ["Its parts, held by the structure", "Its parts by UniProt's keyword, not held by the structure", "Named with it by the Gene Ontology alone"].filter((title) => proteasome.sections.some((section) => section.title === title)));
  assert.match(fact(proteasome, "Its proteins"), /^\d+ parts and \d+ named with it alone, by the Gene Ontology and UniProt \(its dossier\)/);
  // What Cells models of it: FR-13 names the proteasome among the machines with no model; a kind it does not name is said so,
  // and a kind whose cycle the engine holds in a law (complex I, since 16 December 2026) says that law beside it.
  assert.ok(proteasome.sections[0].items.some((line) => /It names the proteasome among the machines the engine has no model of/.test(line.lines[0])));
  assert.ok(words("human", "machine:complex-ii").sections[0].items.some((line) => /does not name this one: it is not on the engine's plan/.test(line.lines[0])));
  assert.ok(words("human", "machine:complex-i").sections[0].items.some((line) => line.label === "A law of its cycle in aggregate" && /cells\.cycle\.nadh_ubiquinone_proton_cycle@1/.test(line.lines[0])));
  // The mitochondrial ATP synthase reads D209's line as the kind's own, in its own words.
  assert.ok(words("human", "machine:atp-synthase").chips.some((chip) => chip.label === "FR-13's own: planned first, not built · D209"));
  // The gathering's pick, beside the entry measured where they differ.
  assert.match(fact(words("ecoli", "machine:ribosome"), "The gathering's pick"), /^Protein Data Bank entry 6BU8, “70S ribosome with S1 domains 1 and 2 \(Class 1\)” \(3\.5 Å\), which holds 53 of the 55 proteins its dossier seeks: not the entry this size is measured from$/);
  // The nuclear pore, a card from 17 November to 16 December 2026 (its entry, 9AAV, holds about a third of its proteins), is drawn
  // as a ring from three integrative models of the whole pore; the gathering's pick stays beside it, not measured.
  const pore = catalogue.item("human", "machine:nuclear-pore");
  assert.ok(pore.sized && pore.size.shape === "ring" && pore.size.entry === "7R5J");
  assert.match(fact(words("human", "machine:nuclear-pore"), "The gathering's pick"), /^Protein Data Bank entry 9AAV,.*: not the entry this size is measured from$/);
  // Parts are sub-assemblies, each the genes the overlay groups from the dossier's rows; subunits are chains, each its protein.
  const size = catalogue.item("human", "machine:proteasome").size;
  assert.deepEqual(size.parts.map((part) => part.id), ["core", "base", "lid"]);
  assert.equal(size.parts.find((part) => part.id === "core").proteins.length, 14);
  assert.ok(size.chains.length === 46 && size.chains.every((chain) => /^[OPQ]\d/.test(chain.protein || "")), "every chain joined to its protein by the dossier's reading of its entity");
  assert.ok(size.membrane === undefined && catalogue.item("human", "machine:atp-synthase").size.membrane.part === "ring");
  // E. coli's ATP synthase is measured from the dossier's own entry, so its chains are joined too; the ribosome's 7K00 is not the dossier's.
  assert.ok(catalogue.item("ecoli", "machine:atp-synthase").size.chains.every((chain) => chain.protein));
  assert.ok(!(catalogue.item("ecoli", "machine:ribosome").size.chains || []).some((chain) => chain.protein));
  // From a chain to its protein in the atlas, and from a protein of the atlas back to its machine.
  const { lens } = lensFor("human");
  lens.setSelection("machine:proteasome");
  lens.setMode("3");
  const chain = [...lens.built.get("machine:proteasome").ids][0];
  const panel = lens.describe(chain);
  const door = panel.doors.find((value) => value.lens === "proteins");
  assert.ok(door && door.show === "own" && /^[OPQ]\d/.test(door.find) && /^Show \S+ in the Protein atlas$/.test(door.label), JSON.stringify(panel.doors));
  assert.match(fact(panel, "Its protein"), /as its dossier reads the entry's entity/);
  const back = doorsFor({ id: `own:human:p@x:${door.find}` }, scene, { species: "human" });
  assert.ok(back.some((value) => value.lens === "machines" && value.value === "machine:proteasome" && /^It is a part of the proteasome: show it in Machines$/.test(value.label)), JSON.stringify(back));
  // The thale cress's ribosome: the human's structure, said plainly; the ER calcium pump's choice of entry, said in the overlay.
  assert.match(fact(words("thalecress", "machine:ribosome"), "How big"), /^28\.3 by 22\.0 by 20\.1 nm.* from Protein Data Bank entry 9H3G, a structure of Arabidopsis thaliana, .* the thale cress's own 80S, whole;/); // the human's stood in for it until 29 December 2026
  assert.match(overlay.measures["animals-serca"].chosen, /1SU4/);
  // "Also named by" is a dossier's sentence with its sources, never a file's text (a record's words stay the record's).
  for (const species of SPECIES) for (const item of catalogue.of(species)) if (item.entry?.also_named) assert.ok(typeof item.entry.also_named.text === "string" && item.entry.also_named.text.length < 600 && item.entry.also_named.sources?.length, `${species} ${item.id}`);
  assert.match(fact(words("human", "machine:ribosome"), "Also named by"), /reviewed UniProt entries carry the Gene Ontology's term/);
  // Nothing on any panel of the two benches claims a model.
  for (const species of ["ecoli", "human"]) for (const item of catalogue.of(species)) if (!item.unit) {
    const panel = words(species, item.id);
    assert.doesNotMatch(apart(JSON.stringify({ ...panel, sections: panel.sections.filter((value) => !value.title.startsWith("Copies, in UniProt's words")) }), item), CLAIMED, `${species} ${item.id}`);
  }
});

test("the Shape level: offered where a shape file is published, one draw, each surface chosen as its chain or part and lit when chosen", async () => {
  const file = (name) => read(`data/catalogue/shapes/${name}`);
  // Offered wherever the catalogue names a published shape file: every measured machine and unit (the mycoplasmas'
  // ribosomes at E. coli's, whose measure they are drawn at), and nowhere a size has none.
  for (const species of SPECIES) for (const item of catalogue.of(species)) if (item.size?.shape === "measured") assert.ok(item.size.surface, `${species} ${item.id}: a measured size, and its shape`);
  assert.equal(catalogue.item("syn3a", "machine:ribosome").size.surface.file, "shapes/ecoli.ribosome.json");
  assert.equal(catalogue.item("planarian", "unit.U39").size.surface.file, "shapes/animals.sodium-pump.json");
  assert.equal(catalogue.item("syn3a", "machine:ftsh").size.surface.file, "shapes/ecoli.ftsh-cytosolic.json");
  assert.ok(!(levelsOf(catalogue.item("syn3a", "machine:degradosome")) || []).some((level) => level.label === "Shape"), "no size, no shape, no level");
  // On every bench, a chosen machine or unit at Shape stays within the ceiling: the bench's draws and triangles plus its shape's.
  for (const species of SPECIES) {
    const { lens: bench } = lensFor(species, { width: 390, height: 844 });
    const cost = bench.cost();
    const heaviest = Math.max(0, ...catalogue.of(species).map((item) => item.size?.surface?.triangles || 0));
    assert.ok(cost.draws + 1 <= CEILING.draws && cost.triangles + heaviest <= CEILING.triangles, `${species}: the bench ${JSON.stringify(cost)} and its heaviest shape, ${heaviest} triangles`);
  }
  // A measure that asks for it opens at its shape (29 December 2026: a nucleosome's DNA is wound round its histones, and its ellipsoid would hide them); no other does.
  const { lens: opening } = lensFor("ecoli");
  assert.deepEqual(["dna-gyrase", "drug-efflux-pump"].map((id) => (opening.setSelection(`machine:${id}`), opening.level)), [4, 2], "DNA gyrase at its shape, its DNA wound round it; the efflux pump at its parts");
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  const { lens } = lensFor("ecoli");
  lens.surfaces = new Map(["ecoli.atp-synthase.json", "ecoli.translocon.json", "ecoli.ribosome.json"].map((name) => [`shapes/${name}`, { status: "found", data: file(name) }]));
  const bench = lens.cost();
  lens.setSelection("machine:atp-synthase");
  lens.setMode("4");
  await settle();
  const built = lens.built.get("machine:atp-synthase");
  assert.equal(built.level, 4);
  assert.ok(built.surface && !built.bodies.visible, "the surfaces drawn, the ellipsoids put away");
  const cost = lens.cost();
  assert.ok(cost.draws <= CEILING.draws && cost.triangles <= CEILING.triangles && cost.triangles - bench.triangles <= 9348 + 400, `${JSON.stringify(cost)} against the bench's ${JSON.stringify(bench)}`);
  // A press on a surface chooses its chain; the chain is lit in the page's accent, the others are not.
  const row = built.surface.surfaces.find((value) => value.partId === "head");
  const picked = built.surface.mesh.userData.pick({ faceIndex: row.first });
  assert.equal(picked, `machine:atp-synthase:${row.id}`);
  lens.setSelection(picked);
  assert.equal(lens.built.get("machine:atp-synthase"), built, "choosing a chain does not rebuild the machine");
  const colourAt = (vertex) => new THREE.Color().fromBufferAttribute(built.surface.mesh.geometry.getAttribute("color"), vertex).getHexString();
  const accent = new THREE.Color("#1f6fd0").getHexString();
  assert.equal(colourAt(row.firstVertex), accent);
  const other = built.surface.surfaces.find((value) => value.id !== row.id);
  assert.notEqual(colourAt(other.firstVertex), accent);
  // The chain's panel: its protein, its door into the atlas, and a door to its part.
  const panel = lens.describe(picked);
  assert.ok(panel.doors.some((door) => door.find) && panel.doors.some((door) => /^Its part: Head/.test(door.label)), JSON.stringify(panel.doors));
  // The machine's panel says what its shape is, in the contract's words.
  lens.setSelection("machine:atp-synthase");
  const said = lens.describe("machine:atp-synthase").facts.find(([label]) => label === "Its shape")[1];
  assert.match(said, /^The viewer's own smooth surface of Protein Data Bank entry 6OQR's coordinates \(a chain at 1\.0 nm\), worked out by tools\/shape_particle\.py: .* An illustration, not the structure and not a measurement; the Protein Data Bank states no surface\.$/);
  assert.doesNotMatch(said, /It is the shape of a structure of/, "E. coli's own entry");
  assert.doesNotMatch(said, CLAIMED);
  // Above Standard the shape's finer copy takes its place, where the page's files block names one: here a copy of the same surfaces,
  // each triangle cut in four. The choice in it stands; at Standard the shape's own file is drawn again; a file that is not the same shape is left alone.
  const plain = file("ecoli.atp-synthase.json"), had = { document: globalThis.document, fetch: globalThis.fetch }, asked = [];
  const cut = (mesh) => {
    const vertices = [...mesh.vertices], triangles = [], middle = (a, b) => (vertices.push(...[0, 1, 2].map((k) => Math.round((mesh.vertices[a * 3 + k] + mesh.vertices[b * 3 + k]) / 2))), vertices.length / 3 - 1);
    for (let at = 0; at < mesh.triangles.length; at += 3) {
      const [a, b, c] = mesh.triangles.slice(at, at + 3), [ab, bc, ca] = [middle(a, b), middle(b, c), middle(c, a)];
      triangles.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca);
    }
    return { ...mesh, vertices, triangles };
  };
  const block = JSON.stringify({ format: "cells.visualizer.files@1", store: "/r/store/", files: { "shapes-fine/ecoli.atp-synthase.json": "0123456789abcdef0123456789abcdef" } });
  let served = { ...plain, meshes: plain.meshes.map(cut) };
  globalThis.document = { getElementById: () => ({ getAttribute: () => "application/json", textContent: block }), querySelector: () => null, querySelectorAll: () => [], createElement: () => ({ getContext: () => null }) };
  globalThis.fetch = async (address) => (asked.push(address), { ok: true, status: 200, json: async () => served });
  try {
    lens.setSelection(picked);
    const triangles = () => built.surface.cost.triangles, own = triangles();
    const level = async (word) => {
      Object.assign(lens.stage, { level: word, sun: lens.stage.sun || new THREE.DirectionalLight(), sky: lens.stage.sky || new THREE.HemisphereLight() });
      lens.restyle();
      await settle();
      await settle();
    };
    await level("high");
    assert.deepEqual([triangles(), asked, lens.selectedPart, colourAt(built.surface.surfaces.find((value) => value.id === row.id).firstVertex)], [4 * own, ["/r/store/0123456789abcdef0123456789abcdef/ecoli.atp-synthase.json"], picked, accent]);
    assert.equal(built.group.children.filter((child) => child.name.endsWith(":shape")).length, 1);
    await level("standard");
    assert.equal(triangles(), own);
    lens.fineSurfaces.clear();
    served = { ...served, meshes: served.meshes.slice(1) };
    await level("high");
    assert.deepEqual([triangles(), asked.length, lens.catalogue.shapeWords.size], [own, 2, 0], "not the same surfaces: the shape stays, and nothing is said");
    await level("standard");
    lens.setSelection("machine:atp-synthase");
  } finally {
    for (const [key, value] of Object.entries(had)) if (value === undefined) delete globalThis[key]; else globalThis[key] = value;
  }
  // Let go, its surfaces are freed.
  const mesh = built.surface.mesh;
  lens.setSelection(null);
  assert.equal(mesh.parent, null);
  // A coarser width than the setting's is said; the human's proteasome was made at 1.5 nm.
  assert.match(levelsOf(catalogue.item("human", "machine:proteasome")).at(-1).says, /a chain at 1\.5 nm, coarser than the setting's 1\.0 nm to hold the budget/);
  // The translocon: the catalogue names no chains of it, so a surface is chosen as its part.
  lens.setSelection("machine:protein-translocon");
  lens.setMode("4");
  await settle();
  const translocon = lens.built.get("machine:protein-translocon");
  assert.match(translocon.surface.mesh.userData.pick({ faceIndex: 0 }), /^machine:protein-translocon:sec[yeg]$/);
  // The ribosome: its two subunits as solids, each chosen as its part.
  lens.setSelection("machine:ribosome");
  lens.setMode("4");
  await settle();
  const ribosome = lens.built.get("machine:ribosome");
  assert.deepEqual(ribosome.surface.surfaces.map((value) => value.partId).sort(), ["large", "small"]);
  assert.match(ribosome.surface.mesh.userData.pick({ faceIndex: 0 }), /^machine:ribosome:(large|small)$/);
  // A shape file that cannot be read: the ellipsoids stay, and the panel says why.
  lens.surfaces.set("shapes/ecoli.hslv.json", { status: "failed", data: null, words: "The shape file shapes/ecoli.hslv.json could not be read (a test)." });
  lens.setSelection("machine:hslv");
  lens.setMode("4");
  await settle();
  const hslv = lens.built.get("machine:hslv");
  assert.ok(!hslv.surface && hslv.bodies.visible);
  assert.equal(lens.describe("machine:hslv").facts.find(([label]) => label === "Its shape")[1], "The shape file shapes/ecoli.hslv.json could not be read (a test).");
  // At Subunits a chosen chain is lit too, by its instance.
  lens.setMode("3");
  const chain = [...lens.built.get("machine:hslv").ids][0];
  lens.setSelection(chain);
  const index = lens.built.get("machine:hslv").bodies.userData.bodies.findIndex((body) => body.id === chain);
  assert.equal(lens.bodyColours("machine:hslv")[index], accent);
});

test("what Version 33's looks found: the card's words where there are units, polymerase II's name, the opening view", () => {
  // The card speaks of the law inventory's tray only where the species has units.
  assert.doesNotMatch(lensFor("ecoli").lens.chrome().card.text, /law inventory/);
  assert.match(lensFor("planarian").lens.chrome().card.text, /The membrane machines in the tray of moving ions are units of the law inventory/);
  // The human's RNA polymerase II, named by its dossier's term, beside I and III; E. coli's keeps the kind's label.
  assert.deepEqual(["rna-polymerase", "rna-polymerase-i", "rna-polymerase-iii"].map((kind) => catalogue.item("human", `machine:${kind}`).label), ["RNA polymerase II", "RNA polymerase I", "RNA polymerase III"]);
  assert.equal(catalogue.item("ecoli", "machine:rna-polymerase").label, "RNA polymerase");
  // The Detail asks for one row.
  const { lens } = lensFor("ecoli");
  lens.setSelection("machine:atp-synthase");
  assert.equal(lens.chrome().card.modes.oneRow, true);
  assert.deepEqual(lens.chrome().card.modes.options.map(([, label]) => label), ["Outline", "Parts", "Subunits", "Shape"]);
});

test("a unit's shape: drawn by its page id, its surfaces chosen as its chains, and whose structure it is", async () => {
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  const { lens } = lensFor("planarian");
  const file = (name) => read(`data/catalogue/shapes/${name}`);
  lens.surfaces = new Map(["animals.innexin-channel.json", "animals.ribosome.json"].map((name) => [`shapes/${name}`, { status: "found", data: file(name) }]));
  lens.setSelection("unit.U36");
  assert.ok(levelsOf(lens.item("unit.U36")).some((level) => level.id === 4 && level.label === "Shape"));
  lens.setMode("4");
  await settle();
  const built = lens.built.get("unit.U36");
  assert.ok(built.surface, "the innexin channel's surfaces drawn");
  const picked = built.surface.mesh.userData.pick({ faceIndex: 0 });
  assert.match(picked, /^unit\.U36:chain-[A-P]$/);
  assert.ok(lens.cost().draws <= CEILING.draws && lens.cost().triangles <= CEILING.triangles, JSON.stringify(lens.cost()));
  const said = lens.describe("unit.U36").facts.find(([label]) => label === "Its shape")[1];
  assert.match(said, /Protein Data Bank entry 5H1R's coordinates \(a chain at 1\.0 nm\)/);
  assert.match(said, /It is the shape of a structure of Caenorhabditis elegans, as its size is\.$/);
  // The planarian's ribosome: the human 80S's shape, its two subunits as solids, said whose.
  lens.setSelection("machine:ribosome");
  lens.setMode("4");
  await settle();
  assert.deepEqual(lens.built.get("machine:ribosome").surface.surfaces.map((row) => row.partId).sort(), ["large", "small"]);
  assert.match(lens.describe("machine:ribosome").facts.find(([label]) => label === "Its shape")[1], /each part as one solid, at 2\.0 nm, coarser than the setting's 1\.6 nm to hold the budget.*It is the shape of a structure of Homo sapiens, as its size is\.$/);
});

test("the page carries the catalogue's core; each species' bench is read beside it when shown, and one that cannot be read says so", async () => {
  // The core holds what every bench needs, and no entry; it is far lighter than the benches together.
  assert.ok(!core.entries && !core.by_protein && core.benches.human.file === "catalogue/human.json");
  const size = (value) => JSON.stringify(value).length;
  const benches = Object.keys(core.benches).reduce((sum, species) => sum + size(benchOf(species)), 0);
  console.log(`# the core ${size(core)} bytes; the eight benches ${benches} bytes together`);
  assert.ok(size(core) < benches / 5);
  for (const kind of core.kinds) assert.deepEqual(kind.species, [...new Set([...raw.entries, ...raw.organelles].filter((entry) => entry.id === kind.id).map((entry) => entry.species))], kind.id);
  // Before its bench is read a species has its units alone, and its machines once it is in.
  const coreScene = { ...scene, catalogue: core };
  const shown = new Catalogue(core, coreScene);
  assert.ok(!shown.hasBench("human") && shown.of("human").every((item) => item.unit));
  const read = await shown.loadBench("human", { load: async (where) => readJSON(where) });
  assert.equal(read.status, "found");
  assert.equal(shown.of("human").filter((item) => !item.unit).length, raw.entries.filter((entry) => entry.species === "human").length);
  assert.ok(shown.machinesOf("human", "P25786").some(([kind]) => kind === "proteasome"), "its proteins' machines with it, for the atlas's way back");
  // A bench that cannot be read: plain words, and the units stand.
  const failed = await new Catalogue(core, coreScene).loadBench("mouse", { load: async () => { throw new Error("catalogue/mouse.json answered 404"); } });
  assert.equal(failed.status, "failed");
  assert.match(failed.words, /^The machines of this species could not be read \(catalogue\/mouse\.json: catalogue\/mouse\.json answered 404\)\. The units of the law inventory stand without them\.$/);
  // The view: its card says so, and the tab still works with the units.
  const { lens } = lensFor("mouse", { raw: coreScene });
  lens.catalogue.benches.set("mouse", failed);
  lens.catalogue.cache.delete("mouse");
  lens.build();
  assert.equal(lens.chrome().card.notice, failed.words);
  assert.ok(lens.layout.items.length > 0 && lens.layout.items.every((item) => item.item.unit));
});

const readJSON = (where) => JSON.parse(readFileSync(path.join(ROOT, "data", "catalogue", where.replace(/^catalogue\//, "benches/")), "utf8"));

test("the eight dossiers on the benches: candidates by family said as such, and each of the dossiers' records said as what it is", () => {
  const words = (species, id) => describe(catalogue, species, id, { scene });
  const fact = (panel, label) => panel.facts.find(([name]) => name === label)?.[1];
  const section = (panel, start) => panel.sections.find((value) => value.title.startsWith(start));
  // Every dossier's machines on its species' bench.
  for (const species of ["ecoli", "human", "mouse", "fruitfly", "thalecress", "planarian", "syn3a", "mpneumoniae"]) {
    // (A machine its family route alone names, with no candidate, is listed apart: below.)
    for (const machine of read(`data/catalogue/dossiers/${species}.json`).machines) assert.ok(catalogue.item(species, `machine:${machine.kind}`) || catalogue.noneFound(species).some((row) => row.id === machine.kind), `${species} ${machine.kind}`);
  }
  // The thale cress's machines of light stand in a tray of their own, its label and plain line gather.json's.
  assert.ok(catalogue.of("thalecress").some((item) => item.group === "light"));
  assert.equal(raw.groups.find((group) => group.id === "light").label, read("data/catalogue/gather.json").groups_proposed.find((group) => group.id === "light").label);
  // A species by family: its proteins are candidates by their family, never the machine's parts, with what was looked for.
  const proteasome = words("planarian", "machine:proteasome");
  assert.match(fact(proteasome, "Its proteins"), /candidates by their family \(InterPro\) for parts of Human's machine: candidates, not the machine's parts/);
  // Nothing of the species names it: its line says what was looked for, labelled so, and never "Named by".
  assert.equal(fact(proteasome, "Named by"), undefined);
  assert.equal(fact(proteasome, "Looked for, by family"), "64 of Planarian's proteins are candidates, by their InterPro family, for 31 of the 32 parts of Human's machine. For 1 part no line of Planarian's table carries the family, which says what the table holds, not that Planarian lacks the protein; for 0 the table cannot tell, its scan being older than the family; 0 have no family to look for.");
  assert.ok(section(proteasome, "Candidates by family, not its parts").items.length > 0);
  assert.ok(!proteasome.sections.some((value) => /^Its parts/.test(value.title)), "no list calls them parts");
  const looked = section(proteasome, "What was looked for, part by part").items.map((value) => value.detail);
  // Since the planarian's own scan (19 November 2026) no part is left as "cannot tell": each has candidates, or no line of the table carries its family.
  assert.ok(looked.some((value) => /not in the table: no line of the species' table carries its family, which says what the table holds, not that the species lacks the protein/.test(value)) && !looked.some((value) => /cannot tell/.test(value)));
  // The words for a table that cannot tell stay, for a species whose table's scan is older than a family: on planted rows.
  assert.match(lookedFor({ looked_for: [["A", "part", "cannot tell"], ["B", "part", "candidates"], ["C", "part", "cannot tell"]], proteins: [["p1"]] }, "Planarian", "Human"), /^1 of Planarian's proteins is a candidate, by its InterPro family, for 1 of the 3 parts of Human's machine\. For 0 parts no line of Planarian's table carries the family, which says what the table holds, not that Planarian lacks the protein; for 2 the table cannot tell, its scan being older than the family; 0 have no family to look for\.$/);
  // The proteasome is drawn at the human structure's size since 13 December 2026, so its size names that entry; a machine drawn at a relative's measure keeps the line of a structure elsewhere (the axonemal dynein, an alga's arm since 16 December 2026, keeps the human's pick).
  assert.match(fact(proteasome, "How big"), /Protein Data Bank entry 7QYB, a structure of Homo sapiens \(one of Schmidtea mediterranea: none in hand\)/);
  assert.match(fact(describe(catalogue, "planarian", "machine:axonemal-dynein", { scene }), "A structure elsewhere"), /^Protein Data Bank entry 8J07, “96nm repeat of human respiratory doublet microtubule and associated axonemal complexes” \(4\.1 Å\), a structure of Homo sapiens; none of Planarian's own is in hand$/);
  // The species' own records keep their place above the dossier's.
  const ribosome = words("planarian", "machine:ribosome");
  assert.match(fact(ribosome, "Named by"), /CELL_STRUCTURES/);
  assert.equal(fact(ribosome, "Also named by"), undefined);
  assert.match(fact(ribosome, "Looked for, by family"), /^105 of Planarian's proteins are candidates, by their InterPro family, for 68 of the 95 parts of Human's machine \(59 of the 80 its entry holds\)\./);
  // Syn3A's own file names its ribosome ("Named by"); the family route beside it is what was looked for.
  const syn3a = words("syn3a", "machine:ribosome");
  assert.match(fact(syn3a, "Named by"), /^Syn3A's file: “/);
  assert.match(fact(syn3a, "Looked for, by family"), /of E\. coli's machine/);
  assert.ok(section(syn3a, "What was looked for, part by part of E. coli's machine"));
  // On every bench by family, the line's counts are the dossier's own: its sentence gives the same numbers.
  const LINE = /^(\d+) of .+'s proteins (?:is a candidate, by its|are candidates, by their) InterPro family, for (\d+) of the (\d+) parts? of .+'s machine(?: \((\d+) of the (\d+) its entry holds\))?\. For (\d+) parts? no line of .+'s table carries the family, which says what the table holds, not that .+ lacks the protein; for (\d+) the table cannot tell, its scan being older than the family; (\d+) (?:has|have) no family to look for\.$/;
  let routes = 0;
  for (const entry of raw.entries) {
    if (entry.gathered?.route?.by !== "family") continue;
    routes += 1;
    const panel = words(entry.species, `machine:${entry.id}`);
    const line = LINE.exec(fact(panel, "Looked for, by family") || "");
    assert.ok(line, `${entry.species} ${entry.id}: ${fact(panel, "Looked for, by family")}`);
    const [proteins, found, parts, heldFound = found, held = parts, absent, unknown, none] = line.slice(1).map((value) => value);
    const own = entry.gathered.route.text.match(/\b\d+\b/g);
    assert.deepEqual([proteins, parts, found, heldFound, held, absent, unknown, none], own, `${entry.species} ${entry.id}: ${entry.gathered.route.text}`);
    assert.ok(!panel.facts.some(([label, text]) => /^(Also )?Named by$/.test(label) && text === entry.gathered.route.text), `${entry.species} ${entry.id}: the family route is not said to name it`);
  }
  assert.equal(routes, 61, "the planarian's, Syn3A's and M. pneumoniae's machines by family, with candidates or named by their own records (50 until 29 December 2026: nine more of the planarian's, and DNA gyrase of the two small bacteria)");
  // One "part", many "parts".
  assert.match(fact(words("syn3a", "machine:ftsh"), "Looked for, by family"), /^1 of Syn3A's proteins is a candidate, by its InterPro family, for 1 of the 3 parts of E\. coli's machine\. For 2 parts /);
  assert.match(fact(words("syn3a", "machine:lon"), "Looked for, by family"), /for 1 of the 1 part of E\. coli's machine\. For 0 parts /);
  // PaxDb's abundance, UniProt's sentences and the Gene Ontology's sub-assemblies, each said as what it is.
  const human = words("human", "machine:proteasome");
  assert.match(section(human, "PaxDb's abundance").note, /no count of copies in a cell/);
  assert.match(section(human, "Copies, in UniProt's words").note, /not a count of copies in a cell/);
  assert.ok(section(human, "Sub-assemblies its records name").items.some((value) => /proteasome core complex \(GO:0005839\)/.test(value.label)));
  // A count with its whole chain of citation: as the paper writes it, and whom it cites; several conditions, none picked.
  assert.match(fact(words("human", "machine:ribosome"), "How many"), /^1064 × 10\^4 per cell: cytosolic ribosomes, in a HeLa cell, .*; it cites Merrick and Pavitt, 2018\)$/);
  const mouse = words("mouse", "machine:ribosome");
  assert.match(fact(mouse, "How many"), /^3 numbers, each in its own condition \(below\); none is picked$/);
  assert.equal(section(mouse, "Counts per cell").items.length, 3);
  // A pick that holds other complexes says so beside its title.
  // The human's signal recognition particle is measured from that pick since 13 December 2026: its size says what the measure leaves out; a machine still a card keeps the pick's own line.
  assert.match(fact(words("human", "machine:signal-recognition-particle"), "How big"), /a piece cut from a larger entry.*\(48 kinds of chain\) are left out of the measure/);
  assert.match(fact(words("human", "machine:axonemal-dynein"), "The gathering's pick"), /“[^”]+”.*it holds the machine among other complexes, and a measure would leave \d+ of its entities out/);
  // Nothing on any panel of any bench claims a model.
  for (const species of SPECIES) for (const item of catalogue.of(species)) if (!item.unit) {
    const panel = words(species, item.id);
    assert.doesNotMatch(apart(JSON.stringify({ ...panel, sections: panel.sections.filter((value) => !value.title.startsWith("Copies, in UniProt's words")) }), item), CLAIMED, `${species} ${item.id}`);
  }
  // UniProt's sentences stand in quotation marks, as UniProt's.
  assert.ok(section(words("ecoli", "machine:ftsh"), "Copies, in UniProt's words").items[0].lines.every((line) => /^“.*”$/.test(line)));
});

test("no panel of any bench says a file's or a field's name: the dossiers' sentences reach it in plain words", () => {
  // The tools that measured and shaped a structure are named, by rule, where its size and its shape are said.
  const NAMED = /tools\/(?:measure|shape)_particle\.py/g;
  // The engine's words on how a law or a machine stands are quoted whole, and set apart here as in the rows above: since D550 the
  // flagellar motor's scope names a setting of the compiler's. The same setting in the page's own words is still a fault (planted).
  const TOOL = /gather\.json|\.py\b|\((?:data|tools|schema|src)\/|listed under dropped|\b(?:left_out|holds_more|structure_elsewhere|not_looked_for|no_structure|looked_for|by_protein|per_cell|in_atlas|own_mark|sub_assemblies|left_out_entities|proteins_wanted|also_named)\b|(?:^|[\s(])--[a-z]/;
  const said = (panel) => JSON.stringify([panel.label, panel.note, panel.plain, panel.facts, (panel.sections || []).map((section) => [section.title, section.note, (section.items || []).map((item) => [item.label, item.detail, item.lines])]), (panel.doors || []).map((door) => door.label)]).replace(NAMED, "");
  let panels = 0;
  for (const species of SPECIES) for (const item of catalogue.of(species)) {
    // The text view (the List with no 3D) gives the same panel (textDescribe is describe).
    for (const panel of [describe(catalogue, species, item.id, { scene }), ...[...(item.size?.parts || []), ...(item.size?.chains || [])].map((part) => describePart(catalogue, species, item.id, part.id, { scene }))].filter(Boolean)) {
      assert.doesNotMatch(apart(said(panel), item), TOOL, `${species} ${panel.id || item.id}: ${apart(said(panel), item).match(TOOL)?.[0]}`);
      panels += 1;
    }
  }
  // And what was looked for by family and not found, listed apart.
  for (const species of SPECIES) for (const row of catalogue.noneFound(species)) {
    const panel = describe(catalogue, species, `machine:${row.id}`, { scene });
    assert.doesNotMatch(said(panel), TOOL, `${species} ${row.id}`);
    assert.doesNotMatch(said(panel), CLAIMED, `${species} ${row.id}`);
    panels += 1;
  }
  assert.ok(panels > 800, `${panels} panels: every machine, unit, part and chain of the eight benches, and what is listed apart`);
  const flagellar = catalogue.item("ecoli", "machine:flagellar-motor"), quoted = describe(catalogue, "ecoli", "machine:flagellar-motor", { scene });
  assert.match(said(quoted), /--xla_gpu_deterministic_ops=true/, "the engine's words that are set apart");
  assert.match(apart(said({ ...quoted, plain: `${quoted.plain} Set --xla_gpu_deterministic_ops=true.` }), flagellar), TOOL);
  // A source that is a file of the tree: named in words in the list, the file itself in the panel's list of files.
  const proteasome = describe(catalogue, "planarian", "machine:proteasome", { scene });
  assert.ok(proteasome.sections.find((section) => section.title === "Sources and licences").items.some((item) => item.label.startsWith("The planarian atlas's own table of the species' proteins:")));
  assert.ok(proteasome.sources.some((source) => source.path === "visualizer/data/proteins/planarian/predicted_proteins.tsv"));
  // A machine of a species whose bench is not in hand is not "not in" it: its bench is being read, or could not be.
  const shown = new Catalogue(core, { ...scene, catalogue: core });
  assert.match(describe(shown, "human", "machine:ribosome", { scene }).note, /^The machines of Human are being read\.$/);
  shown.benches.set("human", { status: "failed", words: "The machines of this species could not be read (a test)." });
  assert.equal(describe(shown, "human", "machine:ribosome", { scene }).note, "The machines of this species could not be read (a test).");
  assert.match(describe(shown, "syn3a", "machine:nuclear-pore", { scene })?.note || "", /^The catalogue lists it for /, "a machine the species lacks still says which species have it");
});

test("what an address or a door names waits on its species' bench: chosen once it is read, at its level, and flown to, as on a bench in hand", async () => {
  // The core alone in the page, its bench read when the test lets it.
  const cold = (species) => {
    let open = null;
    const gate = new Promise((resolve) => (open = resolve));
    const shown = lensFor(species, { raw: { ...scene, catalogue: core }, load: async (where) => (await gate, readJSON(where)) });
    return { ...shown, open };
  };
  const inHand = (species, id) => {
    const shown = lensFor(species);
    shown.lens.setSelection(id);
    shown.lens.focus(id);
    return shown;
  };
  const same = (a, b, what) => {
    for (const key of ["selected", "selectedPart"]) assert.equal(a.lens[key], b.lens[key], `${what}: ${key}`);
    assert.equal(a.lens.built.get(a.lens.selected)?.level, b.lens.built.get(b.lens.selected)?.level, `${what}: its level`);
    assert.deepEqual(a.flights.at(-1), b.flights.at(-1), `${what}: the same flight`);
  };
  // An address or a door: the viewer waits on `ready`, then chooses (a machine, a chain, a part, a unit, a card).
  for (const [species, id] of [["human", "machine:ribosome"], ["human", "machine:proteasome:chain-U"], ["mouse", "machine:ribosome:small"], ["mouse", "unit.U39"], ["planarian", "machine:proteasome"]]) {
    const shown = cold(species);
    const ready = shown.lens.ready;
    assert.ok(ready?.then, `${species}: not ready while its bench is read`);
    assert.ok(!shown.lens.has(id) || !id.split(":")[2], `${species} ${id}: a part is not known before its bench`);
    // The viewer's select waits on the bench for what the view does not hold yet (a part, a chain), and only for that.
    assert.equal(shown.lens.waitsFor(id), shown.lens.has(id) ? null : ready, `${species} ${id}`);
    shown.open();
    await ready;
    assert.equal(shown.lens.ready, null, "ready once it is laid out");
    shown.lens.setSelection(id);
    shown.lens.focus(id);
    same(shown, inHand(species, id), `${species} ${id}`);
  }
  // A choice made while the bench is read (a unit pressed meanwhile, a machine from the List): chosen again on the bench
  // laid out, at its own levels, and flown to where it stands now, once.
  for (const [species, id] of [["mouse", "unit.U39"], ["human", "machine:ribosome"], ["thalecress", "machine:rna-polymerase"]]) {
    const shown = cold(species);
    shown.lens.setSelection(id);
    shown.lens.focus(id);
    const before = shown.flights.length, ready = shown.lens.ready;
    shown.open();
    await ready;
    assert.equal(shown.flights.length, before + 1, `${species} ${id}: one flight, though both the species and the activation asked for the bench`);
    same(shown, inHand(species, id), `${species} ${id}, chosen while its bench was read`);
  }
});

test("a bench by family holds only the machines its species' records name or that have candidates; the others are listed apart, and told as looked for", () => {
  // No bench holds a machine its family route alone names with no candidate; each such machine is listed apart, with its reference.
  for (const species of Object.keys(core.benches)) {
    const bench = benchOf(species);
    for (const entry of bench.entries) assert.ok(!(entry.named?.by === "family signature" && !entry.gathered?.proteins?.length && !entry.named.families?.length), `${species} ${entry.id}: on the bench with no candidate`);
    for (const row of bench.none_found || []) {
      assert.ok(!bench.entries.some((entry) => entry.id === row.id) && !raw.kinds.find((kind) => kind.id === row.id).species.includes(species), `${species} ${row.id}: listed apart, and in no kind's species`);
      assert.ok(row.looked_for.length && row.looked_for.every(([, , outcome, count]) => outcome !== "candidates" && count === 0), `${species} ${row.id}: no candidate`);
      // The dossier's own sentence gives the same counts as its rows.
      const many = (outcome) => String(row.looked_for.filter((value) => value[2] === outcome).length);
      assert.deepEqual(row.text.match(/\b\d+\b/g), ["0", String(row.looked_for.length), "0", "0", String(row.looked_for.filter((value) => value[1] === "part").length), many("not in the table"), many("cannot tell"), many("no family signature")], `${species} ${row.id}`);
    }
    assert.equal(core.benches[species].machines, bench.entries.length, `${species}: the core's count is the bench's`);
  }
  // The three benches by family: what stands on each, and what is listed apart.
  const shown = (species) => ({ machines: benchOf(species).entries.length, named: benchOf(species).entries.filter((entry) => entry.named?.by !== "family signature").length, family: benchOf(species).entries.filter((entry) => entry.named?.by === "family signature").length, none: (benchOf(species).none_found || []).map((row) => row.id) });
  // Since the planarian's own scan (19 November 2026) every machine looked for has a candidate: myosin II stands on the bench; but Dicer, looked for since 29 December 2026, for which InterPro has no family of its own.
  assert.deepEqual(shown("planarian"), { machines: 43, named: 1, family: 42, none: ["dicer"] }); // and the vault, a candidate by family (19 November 2026); the two filaments, candidates by family too (16 December 2026)
  assert.deepEqual(shown("syn3a"), { machines: 10, named: 6, family: 4, none: ["tat-translocase", "bam-complex", "chaperonin", "clpxp", "hslv", "complex-i", "complex-ii", "cytochrome-bo3", "recbcd", "chemoreceptor-array", "cascade", "drug-efflux-pump"] });
  assert.deepEqual(shown("mpneumoniae"), { machines: 12, named: 7, family: 5, none: ["tat-translocase", "bam-complex", "clpxp", "hslv", "complex-i", "complex-ii", "cytochrome-bo3", "recbcd", "chemoreceptor-array", "cascade", "drug-efflux-pump"] });
  // What the species' own file names stays, whatever the family route found.
  for (const id of ["ribosome", "rna-polymerase", "atp-synthase", "protein-translocon", "ftsh", "lon"]) assert.ok(catalogue.item("syn3a", `machine:${id}`), id);
  assert.ok(catalogue.item("mpneumoniae", "machine:attachment-organelle"));
  // The card's counts are the bench's: the machines its own records name, the candidates by family, the units.
  for (const species of ["planarian", "syn3a", "mpneumoniae"]) {
    const { lens } = lensFor(species);
    const items = catalogue.of(species), stats = Object.fromEntries(lens.chrome().card.stats.map(([value, label]) => [label, value]));
    assert.deepEqual(stats, { "named by its own records": shown(species).named, "candidates by family": shown(species).family, "in the law inventory": items.filter((item) => item.unit).length }, species);
    assert.equal(lens.layout.items.filter((item) => !item.item.unit).length, shown(species).machines, `${species}: the bench lays out its machines, and no other`);
    // A candidate by family says so on its card's face, in words; a machine its records name has its name alone.
    const faces = lens.plaques.map((plaque) => plaque.text);
    for (const item of items.filter((value) => value.entry && !value.sized)) {
      const rows = item.entry.gathered?.looked_for || [];
      const said = `candidates for ${rows.filter((row) => row[2] === "candidates").length} of ${rows.length} ${rows.length === 1 ? "part" : "parts"},`;
      assert.equal(faces.includes(said) && faces.includes("by family"), item.entry.named?.by === "family signature" ? true : faces.includes(said), `${species} ${item.id}`);
    }
  }
  // (The planarian's axonemal dynein was its last card by family, "candidates for 13 of 14 parts,", until it was drawn on 16 December 2026.)
  // (Syn3A's DNA polymerase III, "candidates for 4 of 6 parts,", was drawn on 22 December 2026: the degradosome is its one card.)
  assert.ok(lensFor("syn3a").lens.plaques.some((plaque) => plaque.text === "candidates for 1 of 2 parts," && plaque.tone === "soft"));
  // Listed apart: in the List under its own heading with the caveat, each with its reference; the search finds it there.
  const list = sections(catalogue, "syn3a");
  const apart = list.find((section) => section.label === "Looked for by family, no candidate found");
  assert.equal(apart.entities.length, 12); // 10 until 29 December 2026: Cascade and the efflux pump
  assert.match(apart.note, /This says what Syn3A's table holds, not that Syn3A lacks the machine/);
  assert.ok(apart.entities.some((entity) => entity.id === "machine:bam-complex" && entity.label === "BAM complex (E. coli's)" && entity.swatch === "mach-none"));
  assert.ok(!list.filter((section) => section !== apart).some((section) => section.entities.some((entity) => entity.id === "machine:bam-complex")), "never as a machine of the species");
  assert.ok(sections(catalogue, "planarian").flatMap((section) => section.entities).some((entity) => entity.id === "machine:proteasome" && entity.label === "Proteasome · candidates by family"), "a candidate by family is said so in the List");
  assert.ok(sections(catalogue, "syn3a").flatMap((section) => section.entities).some((entity) => entity.id === "machine:ribosome" && entity.label === "Ribosome"), "a machine its own file names, as it was");
  // Its panel: what was looked for, and that it is not on the bench.
  const bam = describe(catalogue, "syn3a", "machine:bam-complex", { scene });
  assert.equal(bam.chips[0].label, "No candidate found");
  assert.match(bam.note, /^Looked for by family, no candidate found: .*not that Syn3A lacks the machine; none of them is on Syn3A's bench\.$/);
  assert.equal(bam.facts[0][1], "No protein of Syn3A's table is a candidate, by its InterPro family, for any of the 5 parts of E. coli's machine. For 5 parts no line of Syn3A's table carries the family, which says what the table holds, not that Syn3A lacks the protein; for 0 the table cannot tell, its scan being older than the family; 0 have no family to look for.");
  // The card lists them, and its search finds them there, not as machines of the species.
  const { lens } = lensFor("syn3a");
  lens.setQuery("bamA");
  assert.equal(lens.chrome().legend.items.find((item) => item.id === "mach-found")?.count ?? 0, 0, "no machine of the species is found by it");
  assert.ok(lens.catalogue.noneFound("syn3a").some((row) => row.looked_for.some(([gene]) => gene === "bamA")));
});

test("a protein's door into Machines says what its dossier makes it: a part, a part by keyword, or a candidate by family; an unknown tier has none", () => {
  const WORDS = {
    part: /^It is a part of the [^:]+: show it in Machines$/,
    "deposited chain": /^A chain of this protein is resolved in [^:]+: show it in Machines$/,
    "part by keyword": /^It is a part, by UniProt's keyword, of the [^:]+: show it in Machines$/,
    named: /^It is named with the [^:]+: show it in Machines$/,
    "candidate by family": /^It is a candidate, by its family, for a part of (?:(?:Human|E\. coli)'s [^:]+|the vault): show it in Machines$/,
    // The vault's footings, each in its own words (19 November 2026); the record alone says part.
    "part by record": /^It is a part, by the Complex Portal's record, of the vault: show it in Machines$/,
    "named by a reviewed entry, by similarity": /^It is named with the vault in UniProt's reviewed entry, by similarity to another species' protein: show it in Machines$/,
    "named by a reviewed entry, citing publications": /^It is named with the vault in UniProt's reviewed entry, which cites publications for some of its lines: show it in Machines$/,
  };
  let doors = 0;
  for (const species of Object.keys(core.benches)) {
    for (const [accession, rows] of Object.entries(benchOf(species).by_protein)) {
      const shown = doorsFor({ id: `own:${species}:p:${accession}` }, scene, { species });
      for (const [kind, tier] of rows) {
        const door = shown.find((value) => value.value === `machine:${kind}`);
        if (!catalogue.item(species, `machine:${kind}`)) continue;
        assert.ok(door && WORDS[tier]?.test(door.label), `${species} ${accession} ${kind} (${tier}): ${door?.label}`);
        doors += 1;
      }
    }
  }
  assert.ok(doors > 2000, `${doors} doors`);
  const item = catalogue.item("planarian", "machine:proteasome");
  assert.equal(doorWords("candidate by family", item, scene), "It is a candidate, by its family, for a part of Human's proteasome");
  assert.equal(doorWords("a tier no dossier gives", item, scene), null, "an unknown tier has no door");
});

test("a unit whose shape file cannot be read says why in its panel, as a machine does", async () => {
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  const { lens } = lensFor("planarian");
  lens.surfaces = new Map([["shapes/animals.sodium-pump.json", { status: "failed", data: null, words: "The shape file shapes/animals.sodium-pump.json could not be read (a test)." }]]);
  lens.setSelection("unit.U39");
  lens.setMode("4");
  await settle();
  assert.ok(!lens.built.get("unit.U39").surface && lens.built.get("unit.U39").bodies.visible);
  // The page builds a unit's panel through `present`: it says why all the same.
  const panel = present(scene.entities.find((entity) => entity.id === "unit.U39"), scene, "planarian");
  assert.equal(panel.facts.find(([label]) => label === "Its shape")[1], "The shape file shapes/animals.sodium-pump.json could not be read (a test).");
  // Read at the next try (23 December 2026, a review's finding), by the page's own loader, from the pack the shape is published in:
  // the server refuses it once, then gives it. The surface is drawn, what was said of the failed try is gone from the panel, and
  // the open panel is told once to be made again.
  const FILE = "shapes/animals.sodium-pump.json", PACK = "shapes/pack-of-the-test.json", own = { fetch: globalThis.fetch, packs: raw.shape_packs };
  const shapeSaid = () => present(scene.entities.find((entity) => entity.id === "unit.U39"), scene, "planarian").facts.find(([label]) => label === "Its shape")[1];
  const answers = [{ ok: false, status: 503 }, { ok: true, status: 200, json: async () => ({ format: SHAPE_PACK_FORMAT, shapes: { [FILE]: read("data/catalogue/shapes/animals.sodium-pump.json") } }) }];
  let opened = 0, asked = 0;
  const again = async (ended) => {
    lens.setMode("2");
    lens.setMode("4");
    opened = 0;
    for (let k = 0; k < 200 && !ended(); k += 1) await settle();
    assert.ok(ended(), "the try ends");
  };
  try {
    globalThis.fetch = async () => answers[Math.min(asked++, answers.length - 1)];
    raw.shape_packs = { [FILE]: PACK };
    lens.surfaces = undefined;
    lens.catalogue.shapeWords.clear();
    lens.onOpen = () => (opened += 1);
    await again(() => lens.catalogue.shapeWords.has(FILE));
    assert.match(shapeSaid(), /^The shape file shapes\/animals\.sodium-pump\.json could not be read \(in shapes\/pack-of-the-test\.json: .* answered 503\)\.$/);
    assert.ok(!lens.built.get("unit.U39").surface);
    await again(() => Boolean(lens.built.get("unit.U39").surface));
    assert.ok(!lens.catalogue.shapeWords.has(FILE), "a failed try's words outlive the try that read the file");
    assert.match(shapeSaid(), /^The viewer's own smooth surface of Protein Data Bank entry /);
    assert.deepEqual([asked, opened, lens.built.get("unit.U39").bodies.visible], [2, 1, false], "asked for twice, and the open panel made again once");
    await again(() => Boolean(lens.built.get("unit.U39").surface));
    assert.deepEqual([asked, opened], [2, 0], "read once and kept: no words went, and the panel is left alone");
  } finally {
    globalThis.fetch = own.fetch;
    if (own.packs) raw.shape_packs = own.packs; else delete raw.shape_packs;
    lens.catalogue.shapeWords.clear();
  }
});

test("each bench is published beside the page at catalogue/<species>.json, and the local server answers it", async () => {
  const { benchFiles, buildPage } = await import("../tools/lib/build_page.mjs");
  const { files, problems } = await benchFiles();
  assert.deepEqual(problems, []);
  assert.deepEqual(files.map((file) => file.path), Object.values(core.benches).map((bench) => bench.file).sort());
  const { createServer } = await import("../tools/serve.mjs");
  const server = createServer({ offline: true, log: () => {} });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    const answer = await fetch(`http://127.0.0.1:${server.address().port}/catalogue/human.json`);
    assert.equal(answer.status, 200);
    assert.equal((await answer.json()).species, "human");
    assert.equal((await fetch(`http://127.0.0.1:${server.address().port}/catalogue/none-such.json`)).status, 404);
  } finally {
    server.close();
  }
  // A page for the disk carries every bench inside it, as it carries its shapes.
  const page = await buildPage({ inlineRuns: true, runsDir: path.join(ROOT, "data", "no-such-folder") });
  for (const file of files) assert.ok(page.includes(`data-file="${file.path}"`), file.path);
});

test("every measured machine and unit, at every level it has, stays within the ceiling on its species' bench", async () => {
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  let heaviest = { triangles: 0 };
  for (const species of SPECIES) {
    const { lens } = lensFor(species, { width: 390, height: 844 });
    lens.surfaces = new Map();
    for (const item of catalogue.of(species)) {
      if (item.size?.shape !== "measured") continue;
      const file = item.size.surface?.file;
      if (file && !lens.surfaces.has(file)) lens.surfaces.set(file, { status: "found", data: read(`data/catalogue/${file}`) });
      lens.setSelection(item.id);
      for (const level of levelsOf(item) || [{ id: 1 }]) {
        lens.setMode(String(level.id));
        await settle();
        const cost = lens.cost();
        assert.ok(cost.draws <= CEILING.draws && cost.triangles <= CEILING.triangles, `${species} ${item.id} at level ${level.id}: ${JSON.stringify(cost)}`);
        if (cost.triangles > heaviest.triangles) heaviest = { species, id: item.id, level: level.id, ...cost };
      }
      lens.setSelection(null);
    }
  }
  console.log(`# the heaviest chosen machine at any level: ${JSON.stringify(heaviest)}`);
});

test("a chain named by an address while a shape of parts is shown: the machine goes to its Subunits, and the Detail says so", async () => {
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  const { lens } = lensFor("human");
  let told = 0;
  lens.onChrome = () => told++;
  lens.surfaces = new Map([["shapes/human.mitochondrial-ribosome.json", { status: "found", data: read("data/catalogue/shapes/human.mitochondrial-ribosome.json") }]]);
  lens.setSelection("machine:mitochondrial-ribosome");
  lens.setMode("4");
  await settle();
  assert.equal(lens.built.get("machine:mitochondrial-ribosome").level, 4);
  const chain = catalogue.item("human", "machine:mitochondrial-ribosome").size.chains[3].id;
  told = 0;
  lens.setSelection(`machine:mitochondrial-ribosome:${chain}`);
  assert.equal(lens.built.get("machine:mitochondrial-ribosome").level, 3, "its shape is of its two parts: the chain is drawn at Subunits");
  assert.equal(lens.chrome().card.modes.active, "3");
  assert.ok(told > 0, "the card is drawn again");
  assert.ok(lens.cost().triangles <= CEILING.triangles, JSON.stringify(lens.cost()));
});

// Since 19 November 2026: the Complex Portal's forms in a kind's panel, and the vault with its three footings. About 0.1 s
// (panels only, nothing compiled or drawn). The reason: these are the words the page says, and a footing said in the wrong words,
// or a form counted as a machine, is a claim the record does not make.
test("a kind's forms stand in its panel and are no machines; the vault says each footing in its own words and puts no prokaryotic vault on a bench", () => {
  const words = (species, id) => describe(catalogue, species, id, { scene });
  const fact = (panel, label) => panel.facts.find(([name]) => name === label)?.[1];
  const forms = (panel) => panel.sections.find((section) => section.title === "Forms the Complex Portal curates");
  // Forms: lines of a kind's panel, in no count and on no bench of their own.
  const proteasome = forms(words("human", "machine:proteasome"));
  assert.equal(proteasome.items.length, 13);
  assert.equal(proteasome.shown, 4, "the first few stand and the rest open by a press");
  assert.ok(proteasome.items.every((item) => /^CPX-\d+ · \d+ proteins? · holds \d+ of this machine's \d+ parts$/.test(item.detail) && /^https:\/\/www\.ebi\.ac\.uk\/complexportal\/complex\/CPX-\d+$/.test(item.links[0].url)));
  const evidence = new Set(proteasome.items.map((item) => item.lines.at(-1).replace(/^Evidence ECO:\d+\. /, "")));
  assert.ok([...evidence].every((line) => ["Seen in this species' own proteins (a physical interaction).", "Put together by the Complex Portal's curators from the literature.", "Inferred: not observed in this species. The Complex Portal takes it from the same complex in another species, which its record does not name."].includes(line) || /^Taken from a paralogous complex of this species\.$|^Inferred: not observed in this species\. The Complex Portal takes it from the same complex in /.test(line)), [...evidence].join(" | "));
  const mouse = Object.values(Object.fromEntries(catalogue.of("mouse").filter((item) => item.entry?.gathered?.forms).map((item) => [item.id, item.entry.gathered.forms.items.length])));
  assert.ok(mouse.length > 0 && catalogue.of("mouse").every((item) => !item.id.startsWith("machine:CPX")), "forms are no machine");
  assert.ok(!forms(words("human", "machine:myosin-ii")) && !forms(words("human", "machine:axonemal-dynein")), "an entry that is not a form of the kind is kept out (the nexin-dynein regulatory complex holds 2 of the 14 parts)");
  assert.ok(!forms(words("human", "machine:nuclear-pore")).items.some((item) => item.detail.startsWith("CPX-2477")), "TREX-2 is an exception, with its reason in gather.json");
  // The vault: three footings, each in its own words.
  const human = words("human", "machine:vault"), mouseVault = words("mouse", "machine:vault"), planarian = words("planarian", "machine:vault");
  assert.match(fact(human, "Named by"), /^By the record: the Complex Portal's entry CPX-10181, “Vault ribonucleoprotein complex”, lists MVP \(78 copies\), TEP1 \(no number of copies given\) and PARP4 \(no number of copies given\) and 4 vault RNAs, named by their RNAcentral identifiers/);
  assert.match(fact(mouseVault, "Named by"), /^Named by a reviewed entry, by similarity or with citations: UniProt's reviewed entries E9PYK3, P97499 and Q9EQK5 name the vault particle .* the proteins are not called parts\./);
  assert.match(fact(planarian, "Named by"), /^By family alone: h1SMcG0002250 \(IPR039059\) carries the signature of the major vault protein family \(IPR039059\) or PARP4's marker domain \(IPR058904\), as marked\. A candidate is a candidate\. A signature not found is not an absence/);
  const footing = (panel, gene) => panel.sections.find((section) => section.title === "Its proteins, each on its own footing").items.find((item) => item.label === gene).lines.join("\n");
  assert.match(footing(mouseVault, "Parp4"), /every one marked “by similarity” to the human protein Q9UKK3\. This is a footing of its own, firmer than a family alone and weaker than a record; it does not make the protein a part of the vault\./);
  assert.match(footing(mouseVault, "Mvp"), /1 cites publications and 5 are marked “by similarity” to the human protein Q14764/);
  assert.match(footing(human, "PARP4"), /Copies of PARP4 in a vault, two curated sources: the Complex Portal's entry says “There are about 9 copies of PARP4 per vault which may act to ADP-ribosylate itself and MVP”; UniProt's entry says “Interacts with MVP \(via MVP repeats 3 and 4\); each MVP subunit binds a single PARP4 molecule, allowing each vault to house up to 78 PARP4 molecules \(PubMed:40691181\)”\. Both stand, each in its source's words; the page reconciles nothing\./);
  assert.match(footing(human, "TEP1"), /Its entry also names it a component of another complex, FUNCTION: “Component of the telomerase ribonucleoprotein complex that is essential for the replication of chromosome termini \(PubMed:19179534\)” \(cites PubMed:19179534\)/);
  assert.match(footing(human, "TEP1"), /\(by similarity to the mouse protein P97499\)/, "the human TEP1's vault lines are by similarity to the mouse's TEP1, not to a human protein");
  assert.match(footing(planarian, "h1SMcG0002250"), /A candidate is a candidate: it is not called a part of the vault/);
  for (const panel of [human, mouseVault, planarian]) {
    assert.match(fact(panel, "How big"), /^The Complex Portal's entry CPX-10181 \(the human vault\): 72\.5 by 41 by 41 nm, about 13 MDa\. The preprint, for mammalian vaults: “about 67 nm long and 40 nm wide” \(Introduction, .*The viewer's measure of a structure: /);
    // The human's own at once by its size; on another bench whose it is stands before the size (23 December 2026).
    assert.match(fact(panel, "How big"), panel === human ? /The viewer's measure of a structure: 74\.5 by 50\.4 by 50\.4 nm/ : /The viewer's measure of a structure: Drawn from Protein Data Bank entry 9MXV-assembly1, a structure of Homo sapiens\. An approximation for this species: .* 74\.5 by 50\.4 by 50\.4 nm/);
    const preprint = fact(panel, "A preprint on prokaryotic vaults");
    assert.match(preprint, /^A bioRxiv preprint, not peer reviewed, posted 5 November 2026: Athukoralage and others, doi:10\.64898\/2026\.11\.04\.764334, version 1 \(CC BY 4\.0\), reports that relatives of the major vault protein from phages and some bacteria form vault-like particles when they are made in a host bacterium: it says “homologs assemble into vaults when expressed in Escherichia coli” \(Introduction, the paragraph that begins “Here, we survey”\), “found MVP homologs in 29 bacterial and 4 archaeal phyla” \(Abstract\)/);
    assert.match(preprint, /Whether such particles form in the organisms themselves, and what they do, is not known: .* No prokaryotic vault stands on any bench as a species' machine/);
    assert.match(fact(panel, "What it does"), /^Not known\./);
  }
  assert.match(fact(human, "How many"), /predicted to hold about 10,000 vaults.*not a measured count/);
  assert.equal(fact(mouseVault, "How many"), "No count in hand for this species");
  assert.match(fact(mouseVault, "A structure of its own"), /3GF5, 3GNF and 3GNG, which are fragments or parts of the particle, none taken for it\. The size and shape are those of a vault of the human, measured from Protein Data Bank entry 9MXV/);
  assert.doesNotMatch(fact(mouseVault, "How big"), /none in hand/, "the mouse's own fragments exist: the page does not say none is in hand");
  // A species in which no signature was found: no vault on its bench, and the panel that names it says what was looked for, not an absence.
  for (const species of ["ecoli", "fruitfly", "thalecress", "syn3a", "mpneumoniae"]) {
    assert.ok(!catalogue.item(species, "machine:vault"), `${species}: no vault on its bench`);
    const panel = words(species, "machine:vault");
    assert.match(panel.eyebrow, /^Machines · not shown for /);
    assert.match(fact(panel, "What was looked for"), /^(UniProt's list of the entries of the reference proteome|No protein of .* table carries) .*the vault particle\.$/);
    assert.match(panel.note, /A signature not found in a species is not an absence/);
  }
  // A species the catalogue holds no bench for (the frog): its panel says that no bench was gathered, never that the species lacks the
  // machine, and nothing of a signature looked for, since none was.
  const frog = words("xenopus", "machine:vault");
  assert.match(frog.eyebrow, /^Machines · no bench for /);
  assert.match(frog.note, /^No bench of machines has been gathered for .* yet: nothing here says whether it has this one\. The catalogue lists it for /);
  assert.ok(!/signature|absence/.test(frog.note) && frog.facts.length === 0, frog.note);
  // Its way to and from the Protein atlas, per protein.
  assert.ok(["Q14764", "Q99973", "Q9UKK3"].every((id) => human.doors.some((door) => door.find === id)) && ["Q9EQK5", "E9PYK3"].every((id) => mouseVault.doors.some((door) => door.find === id)) && planarian.doors.some((door) => door.find === "h1SMcG0002250"));
  assert.ok(catalogue.machinesOf("mouse", "Q9EQK5").some(([kind, tier]) => kind === "vault" && tier === "named by a reviewed entry, citing publications"));
  assert.equal(catalogue.item("human", "machine:vault").size.entry, "9MXV-assembly1");
  assert.equal(catalogue.kinds.get("vault").group, "unknown");
  assert.ok(catalogue.groupById.get("unknown") && catalogue.kinds.get("vault").identified_by === "vault");
});

// About 0.2 s: it builds the human's organelles once with the Cell view's own builders (no WebGL), to hold their sizes.
test("the organelles on the shelf: no machines, sized by their species' file's facts, drawn by the Cell view's models, and said with the map's status", () => {
  const shelf = catalogue.organellesOf("human");
  assert.deepEqual(shelf.map((item) => item.id), ["nucleus", "endoplasmic-reticulum", "golgi-apparatus", "lipid-droplet", "mitochondrion", "autophagosome", "lysosome", "peroxisome", "centriole", "endocytic-vesicle", "copi-vesicle"].map((kind) => `organelle:${kind}`));
  assert.ok(catalogue.of("human").every((item) => !item.organelle) && catalogue.counts("human").machines === catalogue.of("human").length, "no organelle is a machine or in a count of machines");
  const human = read("data/species/human.json");
  for (const item of shelf.filter((value) => value.size && !(value.size.held && !value.size.text))) {
    const fact = human.cell.facts.find((value) => value.label === item.size.label);
    if (item.size.relative) {
      assert.equal(fact, undefined, `${item.id}: a relative's size, and no fact of the human's file`);
      continue;
    }
    assert.equal(item.size.text, fact.value, `${item.id}: its size is its species' file's fact, whole`);
    for (const key of fact.sources) assert.equal(human.sources[key].class, "permissive", `${item.id}: ${key}`);
  }
  assert.ok(shelf.filter((value) => !value.size).every((item) => /^Looked for on \d+ [A-Z][a-z]+ \d{4}: /.test(item.entry.no_size)), "one with no size says what was looked for");
  for (const item of shelf) {
    const panel = describe(catalogue, "human", item.id, { scene });
    const map = scene.entities.find((entity) => entity.id === item.kind.map_part), status = map && scene.statuses.find((value) => value.id === map.status);
    if (map) assert.equal(panel.sections[0].items[0].detail, status.label, `${item.id}: the map's own status of its part, read from the scene`);
    else assert.match(panel.note, /^No part of the map stands at it/, `${item.id}: nothing said of what Cells models of it`);
    // The map's own words are quoted as the map's; the files it rests on are named as they are, headings and all.
    const words = JSON.stringify({ ...panel, sources: [] }).replace(/In the map's own words: “[^”]*”/g, "");
    assert.ok(!CLAIMED.test(words), `${item.id}: ${words.match(CLAIMED)?.[0]}`);
  }
  const { lens } = lensFor("human");
  const drawn = lens.ensureShelf().layout.items;
  const at = (id) => drawn.find((entry) => entry.id === id);
  assert.ok(Math.abs(at("organelle:nucleus").w - 1000) < 2, `the nucleus drawn 10 µm across, by its held size: ${at("organelle:nucleus").w}`);
  // An organelle the Cell view has no model of: a plain shape at its size (the lysosome's single example, 0.56 µm; the peroxisome at
  // the middle of an encyclopedia's range); listed in the species' file's `cell.parts.shelf`, which the Cell view does not read.
  assert.ok(at("organelle:lysosome").type === "shape" && Math.abs(at("organelle:lysosome").w - 56) < 0.5 && Math.abs(at("organelle:peroxisome").w - 55) < 0.5);
  assert.deepEqual(organellesOfCell(human.cell.parts), ["er", "golgi", "mitochondria"], "the Cell view's own list of what it draws is as it was");
  // The page says the nucleus's drawn size and its basis in words; no number of the held paper, its name or its licence's class.
  const nucleusPanel = JSON.stringify(describe(catalogue, "human", "organelle:nucleus", { scene }));
  const held = read("data/catalogue/held_sizes.json").species.human.nucleus;
  assert.ok(/Drawn about 10 µm across, near the size of a HeLa nucleus inside the cell, on a published measurement that the project's files cite and this page does not show/.test(nucleusPanel) && /visualizer\/data\/catalogue\/held_sizes.json/.test(nucleusPanel));
  for (const word of [held.source.doi, "Iida", "510 ± 121", "non-commercial"]) assert.ok(!nucleusPanel.includes(word), word);
  assert.ok(Math.abs(at("organelle:mitochondrion").w - 118) < 1 && Math.abs(at("organelle:mitochondrion").h - 55) < 1, "the mitochondrion 1.18 µm long and 0.55 µm wide");
  assert.deepEqual(drawn.filter((entry) => entry.type === "card").map((entry) => entry.id), [], "every organelle of the human's shelf is drawn (20 November 2026, step D)");
  assert.ok(lens.shelf.root.visible === false && lens.cost().triangles < CEILING.triangles, "at the bench's stop the shelf is not drawn, and the bench costs what it did");
  assert.deepEqual(lens.railOf().map((stop) => stop.id).filter((id) => !id.startsWith("nm")), ["shelf", "small", "bench"]);
  // Step D (20 November 2026): the rest as 3D models. The reticulum and the Golgi by the Cell view's models, at a measured
  // sheet and a general figure's cisterna; a centriole as one barrel of the Cell view's centrosome; the others simple models of their own; the small
  // ones on a plank of their own, with a stop of their own between the bench's and the shelf's.
  const model = (id) => lens.shelf.holders.get(id);
  const scaled = (id, key) => model(id).model.measure[key] * model(id).holder.scale.x;
  assert.ok(Math.abs(scaled("organelle:endoplasmic-reticulum", "thick") - 6) < 0.01, "the reticulum's sheets 60 nm thick, as U2OS cells' are inside with a membrane on each side (23 December 2026; 40 nm until then, a general figure's middle)");
  assert.ok(Math.abs(scaled("organelle:golgi-apparatus", "cisterna") - 75) < 0.01, "the Golgi's widest cisterna 0.75 µm, the middle of 0.5 to 1 µm");
  assert.ok(Math.abs(at("organelle:centriole").w - 40) < 0.5 && Math.abs(Math.max(at("organelle:centriole").h, at("organelle:centriole").d) - 20) < 0.5, "a centriole about 0.4 µm long and 0.2 µm across, held (one figure each)");
  assert.ok(Math.abs(at("organelle:endocytic-vesicle").h - 15) < 0.5 && Math.abs(at("organelle:copi-vesicle").w - 12.6) < 0.2 && Math.abs(at("organelle:autophagosome").w - 38.9) < 0.1 && Math.abs(at("organelle:autophagosome").h - 27.9) < 0.1 && Math.abs(at("organelle:lipid-droplet").w - 255) < 0.5);
  for (const id of ["organelle:lysosome", "organelle:peroxisome", "organelle:autophagosome", "organelle:copi-vesicle", "organelle:endocytic-vesicle", "organelle:lipid-droplet"]) {
    assert.ok(model(id).model.simple && model(id).model.materials.every((material) => material.userData.look?.hue), `${id}: a simple model, every material painted from the page's palette`);
    assert.match(lens.drawnWords(id), /a simple model of its own, since the Cell view has none; .*the picture's choice\. An illustration/, id);
  }
  assert.deepEqual(drawn.filter((entry) => entry.plank === "small").map((entry) => entry.id), ["mitochondrion", "autophagosome", "lysosome", "peroxisome", "centriole", "endocytic-vesicle", "copi-vesicle"].map((kind) => `organelle:${kind}`));
  const views = lens.stopViews();
  assert.ok(views.bench.distance < views.small.distance && views.small.distance < views.shelf.distance, "the small organelles' stop between the bench's and the shelf's");
  // Every organelle named at each stop, each name a way to it (on a wide window), and the frame's cost at the planks' stops.
  const { shown } = lensFor("human");
  const named = (stop) => {
    lens.labels = { add: (spec) => (shown.push(spec), spec), clear: () => shown.splice(0), remove() {} };
    lens.goToScale(stop, true);
    lens.stage.rig.distance = lens.homeView().distance;
    lens.stage.rig.target = lens.homeView().target;
    lens.band = null;
    lens.afterMove();
    return new Set(shown.map((spec) => spec.id).filter((id) => String(id).startsWith("organelle:")));
  };
  for (const stop of ["bench", "small", "shelf"]) {
    assert.deepEqual([...named(stop)].sort(), shelf.map((item) => item.id).sort(), `at the ${stop}'s stop every organelle is named`);
    assert.equal(lens.band, stop);
  }
  // On a phone, the one name for the small organelles at the shelf's stop lies over no organelle's body, so that a press reaches each
  // (23 December 2026: at 390 px it lay over the Golgi). Planted: the row told of no body lies over one again.
  const covered = (species, width, height, told = true) => {
    const { lens: phone, shown: names } = lensFor(species, { width, height });
    if (!told) phone.bodyBoxes = () => [];
    phone.ensureShelf();
    phone.goToScale("shelf", true);
    Object.assign(phone.stage.rig, { distance: phone.homeView().distance, target: phone.homeView().target });
    phone.band = null;
    phone.afterMove();
    const name = names.find((spec) => /^↓ Small organelles: /.test(spec.text)), view = phone.viewFor(phone.shelfView());
    assert.ok(name, `${species}, ${width} px: the small organelles' name`);
    const at = phone.screenAt(view, name.anchor), w = name.text.length * 7 + 14, box = { left: at.x - w / 2, right: at.x + w / 2, top: at.y - name.lift - 18, bottom: at.y - name.lift };
    return MachinesLens.prototype.bodyBoxes.call(phone, "shelf", view).filter((body) => MachinesLens.meets(box, body)).length;
  };
  const PHONES = [[360, 780], [375, 812], [390, 844], [412, 915], [430, 932]];
  for (const species of ["human", "mouse"]) for (const [width, height] of PHONES) assert.equal(covered(species, width, height), 0, `${species} at ${width} by ${height}: bodies under the small organelles' name`);
  assert.ok(PHONES.some(([width, height]) => covered("human", width, height, false) > 0), "planted: the row told of no body");
  // A bench with its shelf in view keeps the bench's own ceiling (23 December 2026); the three shelves that stood before
  // then keep the human's of 20 November, 64 draws and 240,000 triangles, and their models whole: made lighter, a chosen nucleus's
  // strands broke into dots.
  const heavy = Object.fromEntries(SPECIES.filter((species) => catalogue.organellesOf(species).length).map((species) => {
    const { lens: full } = lensFor(species);
    full.ensureShelf().root.visible = true;
    return [species, full.cost()];
  }));
  console.log(`# each bench with its shelf in view: ${Object.entries(heavy).map(([species, { draws, triangles }]) => `${species} ${draws}/${triangles}`).join(", ")}`);
  for (const [species, cost] of Object.entries(heavy)) assert.ok(cost.draws <= shelfCeiling(raw.benches[species].shelf_whole).draws && cost.triangles <= shelfCeiling(raw.benches[species].shelf_whole).triangles, `${species} at its shelf's stop: ${JSON.stringify(cost)}`);
  assert.deepEqual(Object.keys(heavy).filter((species) => raw.benches[species].shelf_whole).sort(), ["human", "mouse", "planarian"]);
  assert.ok(shelfCeiling(false) === CEILING);
  // The faces of a nucleus on a shelf of each sort, against the Cell view's own: all of them, and no strand with a side gone.
  const facesOf = (species) => {
    const { lens: one } = lensFor(species);
    return costOf(one.ensureShelf() && one.shelf.holders.get("organelle:nucleus").holder).triangles;
  };
  assert.equal(facesOf("human"), 91784, "the human's nucleus as it stood before 23 December 2026");
  assert.ok(facesOf("fruitfly") < 91784 / 1.7 && facesOf("fruitfly") > 91784 / 3, `${facesOf("fruitfly")}`);
  // The held sizes say only the size drawn and its basis in words.
  for (const id of ["organelle:centriole", "organelle:endocytic-vesicle"]) {
    const text = JSON.stringify(describe(catalogue, "human", id, { scene }));
    assert.match(text, /on a published measurement that the project's files cite and this page does not show/, id);
    const entry = read("data/catalogue/held_sizes.json").species.human[id.slice("organelle:".length)];
    for (const word of [entry.source.doi, entry.source.text.split(" and others")[0], "non-commercial", ...(entry.read.results.match(/\d+(?:[–-]\d+)? nm/g) || [])]) assert.ok(!text.includes(word), `${id}: ${word}`);
  }
  // A general figure says it is one.
  for (const label of ["Golgi apparatus", "Lipid droplet", "Peroxisome"]) assert.match(human.cell.facts.find((fact) => fact.label === label).value, /general (figure|range)/, label);
  const mouse = read("data/species/mouse.json");
  assert.deepEqual(mouse.cell.facts.filter((fact) => /general (figure|range)/.test(fact.value)).map((fact) => fact.label), [], "a general figure in a species' own file is for mammalian cells; any wider one is the overlay's (the mouse's own file held two until 23 December 2026, now each a measurement in its cells)");
  assert.ok(Math.abs(lensFor("mouse").lens.ensureShelf().layout.items.find((entry) => entry.id === "organelle:nucleus").w - 620) < 2, "the mouse's nucleus 6.2 µm across, a sphere of 126 µm³ (ours)");
  // The planarian's shelf (22 December 2026): three at a general figure, which each says it is and no measurement of a planarian; the
  // rhabdite at another planarian's length, its width said to be the picture's choice wherever its size is given, never as a size.
  const worm = lensFor("planarian").lens, wormShelf = worm.ensureShelf().layout.items, wormAt = (kind) => wormShelf.find((entry) => entry.id === `organelle:${kind}`);
  assert.deepEqual(wormShelf.filter((entry) => entry.type === "card"), []);
  const wormBig = (kind, from = catalogue) => describe(from, "planarian", `organelle:${kind}`, { scene }).facts.find(([label]) => label === "How big")[1];
  for (const kind of ["endoplasmic-reticulum", "golgi-apparatus", "mitochondrion"]) assert.match(wormBig(kind), /^A review's general figure.*, not a measurement of a planarian.*“.*”/, kind);
  assert.match(wormBig("rhabdite"), /^In another planarian, Polycelis tenuis, .* Drawn 8\.5 µm long\. How wide it is drawn is the picture's choice, about a sixth of its length: the paper gives none\.$/);
  assert.ok(Math.abs(wormAt("rhabdite").w - 850) < 1 && Math.abs(wormAt("rhabdite").h - 140) < 1 && Math.abs(wormAt("mitochondrion").w - 300) < 1, "8.5 µm long; 3 µm, the middle of 1 to 5 µm");
  const rhabdite = catalogue.organellesOf("planarian").find((item) => item.id === "organelle:rhabdite");
  for (const said of [worm.barsWords(rhabdite), worm.sizeShort(rhabdite)]) assert.ok(/8\.5 µm long/.test(said) && !/1\.4/.test(said), said);
  assert.ok(/Rhabdite/.test(JSON.stringify(textSections(scene, "planarian"))) && !/1\.4 µm/.test(JSON.stringify(textSections(scene, "planarian"))));
  // Planted, in the builder: a width no source gives and no word of choice; a "general figure" that does not say it is one; a figure not held; a relative that the fact does not name.
  const shelfOf = JSON.parse(execFileSync("python3", ["-I", "-c", `import copy, json, sys; sys.path.insert(0, sys.argv[1]); import build_catalogue as b
overlay = b.read(b.ROOT / "data" / "catalogue" / "overlay.json"); path = b.ROOT / "data" / "species" / "planarian.json"; worm = b.read(path)
row = {item["kind"]: item for item in overlay["species"]["planarian"]}
def tried(kind, change, figures=overlay["general_figures"]):
    item = copy.deepcopy(row[kind]); change(item["size"])
    try:
        return b.organelle_entry(item, {}, "planarian", worm, path, "planted", lambda *a: [], {**overlay, "general_figures": figures}, lambda key: key)["size"]["shape"]
    except b.Breach as error:
        return str(error)
bare = {"mitochondrion": {**overlay["general_figures"]["mitochondrion"], "for": {"planarian": "mitochondria of a planarian"}}}
print(json.dumps([tried("rhabdite", lambda s: None), tried("mitochondrion", lambda s: None), tried("rhabdite", lambda s: s.pop("width_choice")), tried("rhabdite", lambda s: s.update(width_choice="1.4 µm")), tried("mitochondrion", lambda s: None, bare), tried("mitochondrion", lambda s: s.update(figure="none")), tried("rhabdite", lambda s: s.update(of="Dugesia"))]))`, path.join(ROOT, "tools")], { encoding: "utf8" }));
  assert.deepEqual(shelfOf.slice(0, 2), ["capsule", "capsule"]);
  for (const [index, said] of [/do not give 1\.4/, /said to be the picture's choice, in words/, /holds no general figure/, /holds no general figure/, /do not say whose size it is/].entries()) assert.match(shelfOf[index + 2], said);
  // Every bench, a row each (20 November 2026, round 2): the organelles its species' cell holds, sized where a permissive number was read,
  // else a card that says what was looked for; a species whose cell holds none has no shelf, no rail and no page scale bar.
  const ROWS = {
    human: ["nucleus", "endoplasmic-reticulum", "golgi-apparatus", "lipid-droplet", "mitochondrion", "autophagosome", "lysosome", "peroxisome", "centriole", "endocytic-vesicle", "copi-vesicle"],
    mouse: ["nucleus", "endoplasmic-reticulum", "golgi-apparatus", "mitochondrion", "autophagosome", "lysosome", "centriole", "clathrin-coated-vesicle"],
    fruitfly: ["nucleus", "endoplasmic-reticulum", "golgi-apparatus", "mitochondrion", "centriole"],
    planarian: ["nucleus", "endoplasmic-reticulum", "golgi-apparatus", "mitochondrion", "rhabdite"],
    thalecress: ["nucleus", "endoplasmic-reticulum", "golgi-apparatus", "mitochondrion", "chloroplast", "vacuole", "lipid-droplet", "peroxisome"],
    ecoli: ["nucleoid", "flagellum", "cell-envelope"], syn3a: ["cell-membrane"], mpneumoniae: ["cell-membrane"], xenopus: [],
    physarum: ["nucleus","mitochondrion","slime-vesicle","endoplasmic-reticulum","golgi-apparatus","plasmodial-vacuole","lysosome"],
    haloferax: ["cell-bridge","envelope-section","extracellular-vesicle","archaellum","putative-storage-granule"],
  };
  assert.deepEqual(Object.keys(ROWS).sort(), [...SPECIES].sort());
  for (const [species, kinds] of Object.entries(ROWS)) {
    const items = catalogue.organellesOf(species);
    assert.deepEqual(items.map((item) => item.id), kinds.map((kind) => `organelle:${kind}`), species);
    for (const item of items) assert.ok(item.size || (item.entry.named.where === "shelf" ? item.entry.no_size && item.entry.named.sources.length : /^Looked for on /.test(item.entry.no_size)), `${species} ${item.id}: a size, or what was looked for`);
    const shown = lensFor(species).lens;
    for (const item of items.filter(item => item.entry.named.where === "shelf")) {
      const entry = shown.ensureShelf().layout.items.find(row=>row.id===item.id);
      assert.equal(entry.type, item.sized ? "shape" : "card", item.label);
      assert.ok(item.entry.named.sources.every(key=>catalogue.source(key)?.url));
      assert.equal(shown.describe(item.id).sections.some(section=>section.title==="What Cells models of it"),false);
      if (item.sized) assert.ok(SIMPLE[item.entry.illustration], item.entry.illustration);
    }
    assert.equal(Boolean(shown.chrome().rail), kinds.length > 0, `${species}: a rail only with a shelf`);
    assert.equal(shown.scaleInfo() === null, kinds.length === 0, `${species}: the page's scale bar only with a shelf`);
    if (!kinds.length) continue;
    // The List's note names as small those the view lays on the small ones' plank, and no other (23 December 2026).
    const { items: laid, close } = shown.ensureShelf().layout, note = sections(catalogue, species).find((section) => section.label === shown.shelfLabel).note;
    const onSmall = laid.filter((entry) => entry.plank === "small").map((entry) => entry.item.label), toldSmall = (words) => / The small ones \((.+?)\) stand on a plank/.exec(words)?.[1].split(", ") || [];
    assert.deepEqual(toldSmall(note), onSmall, `${species}: the small ones, in the note and on the plank`);
    if (onSmall.length) assert.notDeepEqual(toldSmall(note.replace(`(${onSmall.join(", ")})`, "(Nucleus)")), onSmall, "planted: another name in the note");
    if (!raw.benches[species].structures) assert.equal(/ the small ones on a plank of their own/.test(shown.chrome().card.text), onSmall.length > 0, `${species}: the card speaks of the small ones' plank only where there is one`);
    // Where every one is small there is one plank, the shelf's, close behind the bench and named as such: never an empty one behind it.
    const views = shown.stopViews(), { bounds } = shown.shelf.layout;
    assert.equal(Boolean(close), laid.every((entry) => entry.plank === "shelf" && entry.type === "shape" && Math.max(entry.w, entry.h, entry.d) * UNIT_NM <= 1500), `${species}: one plank for small things alone`);
    assert.ok(laid.length > 0 && laid.some((entry) => entry.plank === "shelf"), `${species}: something stands on the shelf's plank`);
    assert.ok(views.shelf.distance > 1.1 * views.bench.distance && bounds.maxZ < shown.layout.bounds.minZ, `${species}: the shelf's stop is farther out than the bench's, and the shelf behind the bench`);
    if (close) assert.match(note, /The shelf stands close behind the bench/);
  }
  // The three bacteria's shelves (23 December 2026, asked for by the owner): called cell structures in every place, never organelles; each
  // layer of an envelope at its own thickness; the flagellum its species' file's own form, wound its way; the attachment organelle, the motor
  // and the pilus on the bench alone. Planted: a wall in M. pneumoniae's one membrane, and a flagellum wound the other way.
  for (const species of ["ecoli", "mpneumoniae", "syn3a"]) {
    const { lens: cell } = lensFor(species), text = JSON.stringify([sections(catalogue, species)[0], textSections(scene, species)[0], cell.organelles.map((item) => cell.describe(item.id)), cell.railOf()]);
    assert.match(textSections(scene, species)[0].note, /[Ss]tructure.* on a shelf behind the bench/i, `${species}: its text page is read`);
    assert.equal(cell.shelfLabel, "Cell structures");
    assert.doesNotMatch(text.replace(/attachment organelle|mach-organelle/gi, ""), /.{40}organelle(?!:).{30}/i, `${species}: nothing on its shelf is called an organelle`);
    for (const kind of ["flagellar-motor", "type-1-pilus", "chemoreceptor-array", "attachment-organelle"]) assert.ok(!cell.organelles.some((item) => item.id === `organelle:${kind}`), kind);
  }
  const layersOf = (species, kind, from = raw) => from.organelles.find((entry) => entry.species === species && entry.id === kind).size.layers.map((layer) => `${layer.kind} ${layer.thick_nm.join("-")}`);
  const parts = Object.fromEntries(["ecoli", "mpneumoniae", "syn3a"].map((species) => [species, read(`data/species/${species}.json`).cell.parts]));
  assert.deepEqual(layersOf("ecoli", "cell-envelope"), [`membrane ${parts.ecoli.envelope.membrane_nm}`, "gap 9.3", `wall ${parts.ecoli.envelope.wall_nm}`, `gap ${parts.ecoli.envelope.wall_to_outer_nm}`, `membrane ${parts.ecoli.envelope.outer_nm}`]);
  const asItsFile = (species, layers) => layers.filter((words) => words.startsWith("membrane")).length === parts[species].membranes && layers.some((words) => words.startsWith("wall")) === parts[species].wall;
  for (const [species, kind] of [["ecoli", "cell-envelope"], ["mpneumoniae", "cell-membrane"], ["syn3a", "cell-membrane"]]) assert.ok(asItsFile(species, layersOf(species, kind)), `${species}: its file's membranes, and a wall only where it has one`);
  assert.equal(asItsFile("mpneumoniae", layersOf("ecoli", "cell-envelope")), false, "planted: E. coli's envelope on M. pneumoniae's shelf");
  const thread = catalogue.organellesOf("ecoli").find((item) => item.id === "organelle:flagellum").size, normal = parts.ecoli.appendages[0].forms.find((form) => form.id === "normal");
  assert.deepEqual([thread.long_um, thread.thick_nm, thread.radius_um, thread.pitch_um, thread.hand], [parts.ecoli.appendages[0].length_um, parts.ecoli.appendages[0].width_nm, [normal.radius_um], [normal.pitch_um], normal.hand]);
  // Along a left-handed thread the turn runs clockwise as it goes away: the sign of the signed area its centre line sweeps, times its way along.
  const winds = (hand) => {
    const { root } = simpleModel("filament", { drawn: drawnSize({ ...thread, hand }) }), at = root.children[0].geometry.getAttribute("position"), rings = [];
    for (let index = 0; index + 9 <= at.count; index += 9) rings.push(new THREE.Vector3().fromBufferAttribute(at, index).add(new THREE.Vector3().fromBufferAttribute(at, index + 4)).divideScalar(2));
    const middle = rings.reduce((sum, { y }) => sum + y, 0) / rings.length;
    return rings.slice(1).reduce((sum, point, index) => sum + Math.sign((point.x - rings[index].x) * ((rings[index].y - middle) * point.z - (point.y - middle) * rings[index].z)), 0) > 0 ? "right" : "left";
  };
  assert.equal(winds(thread.hand), "left");
  assert.equal(winds("right"), "right", "planted: a thread wound the other way");
  // A size in hand is drawn, and drawn at it, on every bench (23 December 2026): never a card, whatever the shape of the size, and
  // the shape's own box is as large as its size says. Planted: a size its model cannot be drawn at (it would stand as a card), and
  // one drawn at another number than its panel gives.
  const middle = (values) => (values[0] + values.at(-1)) / 2, um = (values) => middle(values) * 100, nm = (values) => middle(values) / UNIT_NM;
  const drawnFaults = (species, from = scene, told = (size) => size) => {
    const { lens: view } = lensFor(species, { raw: from }), { layout, holders } = view.ensureShelf();
    return view.organelles.filter((item) => item.size).flatMap((item) => {
      const entry = layout.items.find((row) => row.id === item.id), size = told(item.size), own = holders.get(item.id);
      if (entry.type !== "shape") return [`${item.id}: a card, with a size in hand`];
      const { model, holder } = own, at = (key) => model.measure[key] * holder.scale.x;
      // The non-instanced meshes of a shape made at its size: a stack's cisternae without the vesicles by their rims.
      const body = new THREE.Box3();
      model.root.traverse((mesh) => { if (mesh.isMesh && !mesh.isInstancedMesh && mesh.material.visible) body.union(new THREE.Box3().setFromBufferAttribute(mesh.geometry.getAttribute("position"))); });
      // An envelope's patch is bent: how thick it is, on the line up through its middle.
      const through = () => {
        const ys = [];
        model.root.traverse((mesh) => { const at = mesh.isMesh && mesh.geometry.getAttribute("position"); for (let index = 0; at && index < at.count; index++) if (Math.abs(at.getX(index)) < 1e-6) ys.push(at.getY(index)); });
        return Math.max(...ys) - Math.min(...ys);
      };
      // A coated vesicle's coat: how deep its cage's ribs are, outward from the vesicle.
      const ribs = () => {
        const cage = model.root.children.find((mesh) => mesh.isInstancedMesh), one = new THREE.Matrix4();
        cage.getMatrixAt(0, one);
        return new THREE.Vector3().setFromMatrixColumn(one, 1).length();
      };
      const wide = body.getSize(new THREE.Vector3()), pairs = {
        sphere: () => [[entry.h, um(size.across_um)], ...(size.coat_nm ? [[wide.y, nm(size.inside_nm)], [ribs(), nm(size.coat_nm)]] : [])],
        lens: () => [[entry.w, um(size.across_um)]],
        capsule: () => [[entry.w, um(size.long_um)], [entry.h, um(size.across_um)]],
        stack: () => (model.atSize ? [[wide.z, um(size.across_um)], ...(size.tall_um ? [[wide.y, um(size.tall_um)]] : [])] : [[at("cisterna"), um(size.across_um)]]),
        sheet: () => [[at(model.measure.thick ? "thick" : "across"), nm(size.thick_nm)]],
        tubule: () => [[model.measure.tube, nm(size.thick_nm)]],
        helix: () => [[wide.x, um(size.long_um)], [model.measure.tube, nm(size.thick_nm)], ...(size.pitch_um ? [[wide.y, 2 * um(size.radius_um) + nm(size.thick_nm)]] : [])],
        layers: () => [[through(), size.layers.reduce((sum, layer) => sum + nm(layer.thick_nm), 0)]],
      }[size.shape]();
      return pairs.filter(([is, says]) => !(Math.abs(is - says) <= Math.max(0.02 * says, 0.05))).map(([is, says]) => `${item.id}: drawn ${is}, its size says ${says}`);
    });
  };
  for (const species of SPECIES.filter((name) => catalogue.organellesOf(name).length)) assert.deepEqual(drawnFaults(species), [], species);
  const changed = (species, kind, change) => ({ ...scene, catalogue: { ...raw, organelles: raw.organelles.map((entry) => (entry.species === species && entry.id === kind ? { ...entry, ...change(entry) } : entry)) } });
  assert.deepEqual(drawnFaults("fruitfly", changed("fruitfly", "endoplasmic-reticulum", () => ({ illustration: "lysosome" }))), ["organelle:endoplasmic-reticulum: a card, with a size in hand"], "planted: a tubule's width given to a sphere's model");
  assert.equal(drawnFaults("thalecress", scene, (size) => (size.tall_um ? { ...size, tall_um: [0.5] } : size)).length, 1, "planted: a stack told at another height");
  assert.equal(drawnFaults("ecoli", scene, (size) => (size.layers ? { ...size, layers: size.layers.filter((layer) => layer.kind !== "wall") } : size)).length, 1, "planted: an envelope told without its wall");
  assert.equal(drawnFaults("mouse", scene, (size) => (size.coat_nm ? { ...size, coat_nm: [5] } : size)).length, 1, "planted: a vesicle told with a thinner coat");
  // A size that is not of the species' own cells says so before anything else, in the panel's words and beside its title, and names whose
  // it is before the first number, in the panel and in the text page's line (23 December 2026). Every sized organelle of every shelf is
  // read, and one whose words are another's must be marked as another's. The same day, from a review: so too in the few words beside its
  // name (its tooltip, and the one name a phone's bench has) and on the rail's mark for what is chosen.
  const whoseIs = (species) => overlay.shelves[species].whose, shelved = [...new Set(raw.organelles.map((entry) => entry.species))];
  // Which sizes are another's, by the overlay and the two structure files themselves, not by the marks the bench carries.
  const anothers = Object.fromEntries(shelved.map((species) => [species, (overlay.species[species]?.some((item) => item.size) ? overlay.species[species] : read(`data/catalogue/structures/${species}.json`).shelf.entries).filter(({ size }) => size?.relative || size?.figure || size?.of).map((item) => `organelle:${item.kind || item.id}`).sort()]));
  assert.deepEqual(Object.entries(anothers).filter(([, ids]) => ids.length).map(([species, ids]) => `${species} ${ids.length}`).sort(), ["haloferax 1", "human 4", "physarum 4", "planarian 4", "syn3a 1", "thalecress 1"]);
  const benches = Object.fromEntries(shelved.map((species) => [species, lensFor(species).lens]));
  for (const view of Object.values(benches)) view.ensureShelf();
  const markOf = (view, item, key) => {
    view.selected = item.id;
    const stop = view.railOf().find(({ id }) => id === "chosen")[key];
    view.selected = null;
    return stop;
  };
  // Every place a shelf's size is read, by the words there.
  const PLACES = {
    "the panel": ({ made, species, item }) => describe(made, species, item.id, { scene }).facts.find(([label]) => label === "How big")[1],
    "the text page": ({ lines, index }) => lines[index] || "",
    "a name's tooltip": ({ view, item }) => view.sizeShort(item),
    "a phone's bench": ({ view, item }) => view.barsWords(item, true),
    "the rail": ({ view, item }) => markOf(view, item, "label"),
    "the rail's tooltip": ({ view, item }) => markOf(view, item, "title"),
  };
  // `spoil` changes one place's words, to plant a fault there.
  const unsaid = (from, { only = shelved, spoil = {} } = {}) => only.flatMap((species) => {
    const made = new Catalogue(from, scene), items = made.organellesOf(species), out = [], checked = Object.fromEntries(Object.keys(PLACES).map((place) => [place, []]));
    const line = sections(made, species).find((section) => /ten nanometres\): /.test(section.note || ""))?.note || "";
    const lines = (line.split("(one unit, ten nanometres): ")[1] || "").split(". Each panel says")[0].split("; "); // each in the shelf's own order, the cards among them
    if (!items.some((item) => item.size)) out.push("no size read");
    items.forEach((item, index) => {
      const { size } = item, of = size?.relative || size?.general, before = (words) => words.split(/\d/)[0];
      if (!size) return;
      const said = Object.fromEntries(Object.entries(PLACES).map(([place, words]) => [place, (spoil[place] || String)(words({ made, species, item, index, lines, view: benches[species] }))]));
      for (const [place, words] of Object.entries(said)) {
        if (!/\d/.test(words)) out.push(`${item.id}: no size read in ${place}`);
        else if (of) checked[place].push(item.id);
      }
      if (!of) return void (/\banother (?:planarian|animal|insect|plant|bacterium|archaeon|slime mould)|general (?:figure|range)|not a measurement/i.test(before(said["the panel"])) && out.push(`${item.id}: another's size, not marked as one`));
      for (const [place, words] of Object.entries(said)) {
        // Whole in the panel and on the text page; in few words elsewhere, or, of a patch's width that no source gives, "as drawn".
        const names = ["the panel", "the text page"].includes(place) ? [of] : [size.relative ? of.split(" ").at(-1) : "a general figure", ...(place.startsWith("the rail") ? ["as drawn", "as it is drawn"] : [])];
        if (!names.some((name) => before(words).includes(name))) out.push(`${item.id}: ${place} gives a number before whose it is`);
      }
      const first = said["the panel"].split(/[.:] /)[0], chips = describe(made, species, item.id, { scene }).chips.map(({ label }) => label);
      if (!chips.includes(size.general ? "A general figure" : "A relative's size") || (size.general && !/general (?:figure|range)/.test(first))) out.push(`${item.id}: not said to be one`);
      if (size.sources[0].startsWith("catalogue:") ? !first.includes(`not a measurement of ${whoseIs(species)}`) : size.general && !first.includes("not a measurement in one cell type")) out.push(`${item.id}: not said to be no measurement of its own`);
    });
    for (const [place, ids] of Object.entries(checked)) if (ids.sort().join() !== anothers[species].join()) out.push(`${ids.length} of ${anothers[species].length} borrowed sizes checked in ${place}`);
    return out.map((words) => `${species}: ${words}`);
  });
  assert.deepEqual(unsaid(raw), []);
  // Planted, in each place in turn: the number first, on the bench that borrows most.
  for (const place of Object.keys(PLACES)) {
    const found = unsaid(raw, { only: ["physarum"], spoil: { [place]: (words) => words.slice(words.search(/\d/)) } }).filter((words) => words.endsWith(`${place} gives a number before whose it is`));
    assert.deepEqual(found.length, 4, `${place}: ${found.join("; ")}`);
  }
  // Planted, in the bench: a general figure whose panel does not say it is one; a relative's size with its number first; one not marked as
  // another's; a figure whose group its panel does not name; a bench that has lost its marks; and a shelf with nothing on it to read.
  const sized = (species, id, change) => ({ ...raw, organelles: raw.organelles.map((entry) => (entry.species === species && (!id || entry.id === id) && entry.size ? { ...entry, size: { ...entry.size, ...change(entry.size) } } : entry)) });
  assert.deepEqual(unsaid(sized("thalecress", "endoplasmic-reticulum", ({ text }) => ({ text: text.slice(text.indexOf(". ") + 2) })), { only: ["thalecress"] }), ["the panel gives a number before whose it is", "not said to be one", "not said to be no measurement of its own"].map((words) => `thalecress: organelle:endoplasmic-reticulum: ${words}`));
  assert.equal(unsaid(sized("syn3a", "cell-membrane", ({ text }) => ({ text: `5 nm. ${text}` })), { only: ["syn3a"] })[0], "syn3a: organelle:cell-membrane: the panel gives a number before whose it is");
  assert.equal(unsaid(sized("planarian", "rhabdite", () => ({ relative: undefined })), { only: ["planarian"] })[0], "planarian: organelle:rhabdite: another's size, not marked as one");
  assert.deepEqual(unsaid(sized("human", "peroxisome", () => ({ general: "cells of a sort" })), { only: ["human"] }), ["human: organelle:peroxisome: the panel gives a number before whose it is"]);
  assert.ok(unsaid(sized("physarum", null, () => ({ relative: undefined, general: undefined })), { only: ["physarum"] }).includes("physarum: 0 of 4 borrowed sizes checked in the panel"));
  assert.ok(unsaid({ ...raw, organelles: raw.organelles.filter((entry) => entry.species !== "mouse") }, { only: ["mouse"] }).includes("mouse: no size read"));
  // What a number is, in the line on what is drawn, where it is a limit, a smallest or a largest, or two papers' numbers joined (23 December
  // 2026). Planted: the fruit fly's mitochondrion without it, whose length its paper gives as "1 μm or longer".
  const kindOf = /That is a limit|or longer|at the longest|last and largest|maximum area|gives a greater length|no wider than|the paper kept|second paper|sources disagree|by another paper|The two papers/;
  const bare = (from) => from.organelles.filter(({ size }) => size?.text && kindOf.test(size.text) && !(size.what && organelleSizeWords(catalogue, size).includes(size.what))).map((entry) => `${entry.species} ${entry.id}`);
  assert.ok(raw.organelles.filter(({ size }) => kindOf.test(size?.text || "")).length >= 9);
  assert.deepEqual(bare(raw), []);
  assert.deepEqual(bare(sized("fruitfly", "mitochondrion", () => ({ what: undefined }))), ["fruitfly mitochondrion"]);
  // A held size has no words of its paper's on the page: that it is a middle of several is read from the held file's working.
  const heldOnes = Object.entries(read("data/catalogue/held_sizes.json").species).flatMap(([species, kinds]) => Object.entries(kinds).map(([kind, { working }]) => ({ species, kind, working }))).filter(({ working }) => /averages run from|with a membrane/.test(working));
  const heldBare = (from) => heldOnes.filter(({ species, kind }) => {
    const { size } = from.organelles.find((entry) => entry.species === species && entry.id === kind);
    return !size.what || !organelleSizeWords(catalogue, size).includes(size.what.slice(1));
  }).map(({ species, kind }) => `${species} ${kind}`);
  assert.equal(heldOnes.length, 2);
  assert.deepEqual(heldBare(raw), []);
  assert.deepEqual(heldBare(sized("thalecress", "peroxisome", () => ({ what: undefined }))), ["thalecress peroxisome"], "planted");
  // E. coli's flagellum: two papers' widths that disagree are no range, and its line does not call them one.
  const drawnThread = organelleSizeWords(catalogue, raw.organelles.find((entry) => entry.species === "ecoli" && entry.id === "flagellum").size);
  assert.match(drawnThread, /Drawn 30 nm thick, half-way between two papers' widths, which disagree, and 7\.5 µm long, the middle of the range/);
  // What a shelf says of what is not drawn has its source in the species' file (M. pneumoniae's DNA).
  assert.match(sections(catalogue, "mpneumoniae")[0].note, /its DNA is not drawn: it takes up most of the room in the cell, with no defined nucleoid in the middle \(Trussart and others 2017\)/);
  const reach = read("data/species/mpneumoniae.json");
  assert.ok(reach.cell.facts.some((fact) => fact.sources.includes("trussart2017") && /most of the room in the cell/.test(fact.value)) && /^Trussart and others \(2017\)/.test(reach.sources.trussart2017.text));
  const plant = lensFor("thalecress").lens.ensureShelf().layout.items.find((entry) => entry.id === "organelle:chloroplast");
  assert.ok(plant.type === "shape" && Math.abs(plant.w - 560) < 2, `the chloroplast as its file states it, 5.6 µm across: ${plant.w}`);
});

// The quality levels (src/core/quality.js) on this view: about five seconds on a busy machine, for it builds each of ten species' bench and shelf once more, at both levels.
test("above Standard the same bench and shelf wear richer surfaces and one-sided light, within the level's ceiling, and take them off whole", () => {
  /** All that is drawn, with its place, its geometry, its surface's own numbers and its flags. */
  const drawn = (lens) => {
    const rows = [];
    lens.root.updateMatrixWorld(true);
    lens.root.traverse((object) => rows.push([object, object.geometry, object.material, object.matrixWorld.elements.join(), object.castShadow, object.receiveShadow, object.material?.opacity, object.material?.color?.getHexString()]));
    return rows;
  };
  const raise = (lens, level) => {
    Object.assign(lens.stage, { level, sun: lens.stage.sun || new THREE.DirectionalLight(0xffffff, 1.8), sky: lens.stage.sky || new THREE.HemisphereLight(0xffffff, 0x9fb0c0, 1.3) });
    lens.restyle();
  };
  for (const species of SPECIES.filter((name) => catalogue.organellesOf(name).length)) {
    const { lens, stage } = lensFor(species);
    lens.ensureShelf().root.visible = true;
    const before = drawn(lens), thinned = !lens.shelf.whole;
    // What is drawn goes to the card list by list; three.js listens from then on, and frees a shape's lists with that shape.
    const listsOf = (geometry) => [geometry.index, ...Object.values(geometry.attributes)].filter(Boolean), sent = new Set(), freed = new Set(), frees = ({ target }) => listsOf(target).forEach((list) => freed.add(list));
    const send = (rows) => rows.forEach(([, geometry]) => geometry && (geometry.addEventListener("dispose", frees), listsOf(geometry).forEach((list) => (sent.add(list), freed.delete(list)))));
    send(before);
    for (const [level, row] of Object.entries(MACHINES_LEVELS)) {
      raise(lens, level);
      lens.ensureShelf().root.visible = true;
      const cost = lens.cost();
      console.log(`# ${species} at ${level}: ${JSON.stringify(cost)}`);
      // With room for a chosen machine's finer copy besides, the largest there may be.
      assert.ok(cost.draws + 1 <= row.ceiling.draws && cost.triangles + FINE_BUDGET.triangles <= row.ceiling.triangles, `${species} at ${level}: ${JSON.stringify(cost)}`);
      const now = drawn(lens);
      send(now);
      if (!thinned) {
        assert.equal(now.length, before.length);
        // A round shape may be drawn smoother: made of the same numbers, more segments apart.
        const made = ({ parameters = {} }) => JSON.stringify(Object.entries(parameters).filter(([key]) => !/segments/i.test(key)));
        const smoother = (is, was) => Boolean(is.parameters) && is.type === was.type && made(is) === made(was) && is.attributes.position.count > was.attributes.position.count;
        // An organelle's surface may be uneven: the very same points, faces and colours, each point facing a little aside of where it did.
        const flat = new Map([...lens.finery.wavy].filter(([, wavy]) => wavy).map(([from, wavy]) => [wavy, from]));
        const leans = (is, was) => {
          const [a, b] = [is.attributes.normal, was.attributes.normal];
          let least = 1;
          for (let at = 0; at < a.count; at++) least = Math.min(least, a.getX(at) * b.getX(at) + a.getY(at) * b.getY(at) + a.getZ(at) * b.getZ(at));
          return is.index === was.index && Object.keys(was.attributes).every((name) => name === "normal" || is.attributes[name] === was.attributes[name]) && least > Math.cos(0.6) && least < 1;
        };
        // Several parts joined into one: the first one's own points where they were, more between them, and the thing no larger.
        const rounder = (is, was) => {
          const [a, b] = [is, was].map((geometry) => new THREE.Box3().setFromBufferAttribute(geometry.attributes.position)), points = was.attributes.position.array;
          const size = b.getSize(new THREE.Vector3()).length(), apart = Math.max(a.min.distanceTo(b.min), a.max.distanceTo(b.max));
          return Boolean(is.userData.ends) && points.every((value, at) => is.attributes.position.array[at] === value) && apart < 0.01 * size && is.index.count === 4 * was.index.count;
        };
        // (Point by point on two species of the ten: every species' bench and shelf is dressed by the same lines.)
        const known = new Map(), closely = ["human", "planarian"].includes(species);
        const same = (is, was) => {
          if (!closely && flat.has(is)) return is.index === flat.get(is).index && is.attributes.position === flat.get(is).attributes.position;
          if (known.get(is) !== was && holds(is, was)) known.set(is, was);
          return known.get(is) === was;
        };
        const holds = (is, was) => is === was || smoother(is, was) || rounder(is, was) || (flat.has(is) && leans(is, flat.get(is)) && same(flat.get(is), was));
        // The planks and the bench's floor are the room's: a tone of their own, and no thing's colour.
        const { room } = lens.finery, tone = new THREE.Color(row.room.light).getHexString();
        assert.ok(now.filter(([, , material]) => material === room).every(([, , , , , , , colour], at) => colour === tone) && now.every(([, , material], at) => (material === room) === (before[at][2] === lens.materials.bench)), "the room's tone, on the room and nowhere else");
        now.forEach(([object, geometry, material, place, , , opacity, colour], at) => assert.deepEqual([object === before[at][0], !geometry || same(geometry, before[at][1]), place, opacity, material === room ? before[at][7] : colour], [true, true, before[at][3], before[at][6], before[at][7]], `${species} at ${level}: only the surface and the light differ`));
        assert.ok(flat.size > 0 && now.some(([, geometry]) => flat.has(geometry)), `${species} at ${level}: some surface is uneven`);
        if (closely) assert.ok(now.some(([, geometry], at) => geometry && rounder(flat.get(geometry) || geometry, before[at][1])), `${species} at ${level}: some joined part is rounder`);
      }
      const rich = now.filter(([, , material]) => material?.isMeshPhysicalMaterial);
      assert.ok(rich.length > 0 && rich.every(([object, , material]) => !material.transmission && material.clipShadows && (!material.transparent || material.opacity >= 0.5 || !object.castShadow)), `${species} at ${level}`);
      // The room takes shadows and throws none; a card and the scale's line do neither; the blue of a choice takes none.
      for (const mesh of lens.trayMeshes) assert.deepEqual([mesh.castShadow, mesh.receiveShadow], [false, true]);
      for (const mesh of [lens.cardBody, lens.cardTab, lens.scaleBar].filter(Boolean)) assert.deepEqual([mesh.castShadow, mesh.receiveShadow], [false, false]);
      assert.ok(row.shadow.strength <= 0.5, "a shadow falls on the trays, whose colours are the legend's");
      assert.match(JSON.stringify(lens.chrome().legend.note), /Light, shadow and gloss stand for nothing either, nor does the tone of the planks or the slight unevenness of a surface/);
      // The scale's figure, written on the darker bench, takes the full ink.
      if (lens.layout.scale) assert.deepEqual(lens.plaques.filter(({ text }) => / nm$/.test(text)).map(({ tone }) => tone), ["strong"]);
      // The light from behind meets neither what faces up nor what faces the visitor.
      lens.finery.light({ sun: 1.8, sky: 1.3, dark: false });
      const { back } = lens.finery;
      assert.ok(back.parent === stage.scene && back.position.y === 0 && back.position.z < 0 && back.intensity > 0);
    }
    raise(lens, "standard");
    lens.ensureShelf().root.visible = true;
    const kept = new Set(drawn(lens).flatMap(([, geometry]) => (geometry ? listsOf(geometry) : [])));
    assert.ok([...sent].every((list) => freed.has(list) !== kept.has(list)), `${species}: of all that the levels sent to the card what Standard draws is there, and nothing else`);
    if (species === "human") {
      // The feeling of being in a liquid is off on the shelves; asked for by the address it lies on the organelles alone.
      const hazed = () => drawn(lens).flatMap(([, , material]) => [material].flat()).filter((material) => material?.fog === true);
      const many = hazed().length;
      assert.ok(!stage.scene.fog && stage.beforeDraw.size === 0 && many > 0);
      Object.assign(stage, { liquidAsked: "on", level: "high" });
      raise(lens, "standard");
      raise(lens, "high");
      assert.ok(stage.scene.fog && stage.beforeDraw.size === 1 && hazed().length > 0 && hazed().every((material) => material.isMeshPhysicalMaterial), "a tray's colour, a card and a machine take none");
      Object.assign(stage, { liquidAsked: null });
      raise(lens, "standard");
      assert.ok(!stage.scene.fog && stage.beforeDraw.size === 0 && hazed().length === many);
    }
    const back = drawn(lens);
    assert.equal(back.length, before.length);
    back.forEach((row, at) => assert.deepEqual(row.slice(thinned ? 3 : 0).map((value, index) => (!thinned && index < 3 ? value === before[at][index] : value)), before[at].slice(thinned ? 3 : 0).map((value, index) => (!thinned && index < 3 ? true : value)), `${species}: back at Standard as it was`));
    assert.doesNotMatch(JSON.stringify(lens.chrome().legend.note), /gloss/);
    if (lens.layout.scale) assert.equal(lens.plaques.at(-1).tone, "soft");
    assert.ok(stage.sun.castShadow === false && !stage.scene.children.some((object) => object.isDirectionalLight && object !== stage.sun), "and no lamp is left behind");
    // A bench laid out anew lets go of the places and colours that the copies on the old one had on the card.
    const copies = [], gone = new Set(), stays = new Set();
    lens.root.traverse((object) => object.isInstancedMesh && (copies.push(object), object.addEventListener("dispose", ({ target }) => gone.add(target))));
    lens.build();
    lens.root.traverse((object) => stays.add(object));
    assert.ok(gone.size > 0 && copies.every((object) => gone.has(object) !== stays.has(object)), `${species}: ${copies.length} groups of copies, ${gone.size} let go`);
  }
  // What faces up, and what faces the visitor, takes from sun and sky together what it takes at Standard, in both themes.
  const from = new THREE.Vector3(33, 120, 131), up = new THREE.Vector3(0, 1, 0), front = new THREE.Vector3(0, 0, 1), ground = 0.42;
  const falls = (normal, way, sun, sky) => sun * Math.max(0, normal.dot(way.clone().normalize())) + sky * (0.5 + 0.5 * normal.y + (0.5 - 0.5 * normal.y) * ground);
  for (const { light, shadow } of Object.values(MACHINES_LEVELS)) for (const [theme, sun, sky] of [["light", 1.8, 1.3], ["dark", 2, 0.9]]) {
    const lit = oneSided({ sun, sky, from, ground }, light[theme]);
    for (const normal of [up, front]) assert.ok(Math.abs(falls(normal, lit.direction, lit.sun, lit.sky) - falls(normal, from, sun, sky)) < 1e-9, theme);
    assert.ok(lit.direction.x < 0 && lit.sky < sky, "the light falls from the left, and less of it from the sky");
    // Made of several lamps it is the same light: every one of them reaches both, and together they fall as the one does.
    const lamps = lampsOf(lit.direction, shadow.lamps, shadow.apart);
    assert.ok(lamps.length === shadow.lamps && lamps.every((lamp) => lamp.y > 0 && lamp.z > 0));
    assert.ok(lamps.reduce((sum, lamp) => sum.add(lamp), new THREE.Vector3()).distanceTo(lit.direction) < 1e-9, "the lamps add up to the sun");
  }
  assert.ok(MACHINES_LOOK.reach === 0.5 && Object.values(SURFACES).every((surface) => !("transmission" in surface)));
});
