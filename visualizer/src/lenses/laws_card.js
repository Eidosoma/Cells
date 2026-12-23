// What the page's panel and list say of the Laws library's parts (schema/LAWS_LIBRARY.md,
// "What the view may say"): what the engine's declarations manifest states of a piece or a
// model, in plain words, and no more. The shapes are the ones every view hands to <cells-panel>
// and <cells-index>; nothing here is new to the page.

import { Library, PREFIX, WHERE, FAMILY, pageId, engineId, namespaced, interfaceWords, isId } from "./laws_data.js";
import { portLines, portTable } from "./law_port.js";
import { LIST_ID, claimOf, claimsSeen, claimsState, describeClaim, describeList, listEntries, proofsPart } from "./laws_claims.js";
import { signWords, standingFacts, standingOf, standingSections } from "./laws_standing.js";

/**
 * A piece's or a model's page in the engine's library, as tools/extract_laws.py found it by git at the manifest's revision
 * (the format page's rule): the Page row in short words, the page linked at that revision, and its one sentence, said to be
 * the engine's. Where there is none: no page yet (the engine writes its pages in batches), or why there is none.
 */
function pageOf(item, d, at, library, none) {
  const page = item.page;
  if (page?.path) {
    const file = page.path.split("/").pop();
    return {
      fact: ["Page", `${file}, in the engine's library at main ${library.manifest.short}`],
      source: { path: page.path, where: `its page in the engine's library${at.words}`, revision: library.manifest.revision },
      note: page.sentence ? `In one sentence, from its page in the engine's library: ${page.sentence}` : null,
    };
  }
  if (d.doc) return { fact: ["Page", d.doc], source: { path: d.doc, where: `its page${at.words}`, revision: at.revision }, note: null };
  return { fact: ["Page", none], source: null, note: null };
}

/** The List's sign beside a piece whose standing the engine's files state: a mark of the library's own, never a status's colour. */
export const STANDING_SWATCH = "laws-standing";
/** What the sign means, said under a section that has one: the List shows no level word, only that one is stated, with its source and scope on the card. */
export const STANDING_NOTE = "A square: the engine states a level for it; its card gives it with its scope and record.";

/** A model on a piece's line of its models: its ID, and, where the engine's files state its standing, that its card gives it (never a bare level). */
function modelWords(library, id) {
  const standing = standingOf(id, library);
  return standing?.stated ? `${id} (its standing is on its card)` : id;
}

/** A List row's sign and words of standing, by the one resolver: a sign where a level is stated, its words the card's whole sentence. */
function standingRow(library, id) {
  const standing = id ? standingOf(id, library) : null;
  return standing?.stated ? { words: `${standing.word} ${standing.summary.scope || ""}`, sign: { swatch: STANDING_SWATCH, title: signWords(standing) } } : { words: null, sign: null };
}

/** A piece's swatch in the list and the panel: the mark it is drawn with on the wall (laws.js MARKS, laws_styles.js). */
export function swatchOf(piece) {
  return piece?.where === "design" ? "laws-design" : "laws-declared";
}

const whereWords = (piece) => WHERE.find((item) => item.id === piece.where)?.label || piece.where;
const list = (value) => (Array.isArray(value) ? value.join(", ") : String(value));

/** The words for each meaning of null (the format page, "The three meanings of null"); not applicable says nothing. */
export const NULL_WORDS = { "not extracted": "not yet extracted in the engine's declarations", "not stated": "not stated" };
/** An empty list or object: the declaration lists none. */
export const NONE_WORDS = "the declaration lists none";

/** The words of a provenance tag (the format page, "Provenance keys"). */
export const TAGS = { parity: "moved from an older family (moving is not calibrating)", cited: "cited", calibrated: "calibrated" };

/** The piece keys a panel says, in the format page's order, with the words it says them in. */
const KEY_WORDS = {
  kernels: "Kernels",
  provenance: "Provenance",
  test: "Test",
  reads: "Reads",
  changes: "Changes",
  owns: "Owns",
  writes: "Writes",
  provides: "Provides",
  controls: "Controls",
  ledgers: "Ledgers",
  energy: "Energy",
  units: "Units",
  signs: "Signs",
  requires: "Requires",
  laws: "Laws it hosts",
};

/** What a nested field's null means, where the format page gives it a meaning of its own. */
const FIELD_NULLS = {
  rk4_step_s: "none: a law with no gate",
  loop_term: "none",
  stage_term: "none",
  step_method: "none",
  cycle: "none",
  // A cycle or route law's step terms: "Each names the kernel that supplies it, or is null where the law has none".
  material_term: "none",
  charge_bound: "none",
  material_bound: "none",
  // `forms`: the format page says a value's meaning and of null only "or null", so a null says no more than none.
  forms: "none",
};

/** The values of `forms` the format page names, in its words ("Cycle laws", "Binding laws"). */
const FORMS_WORDS = {
  base: "base: its moves written in base forms with every ligand out",
  registry: "registry: its binders' forms are the species registry's",
};

// ------------------------------------------------------------ a cycle law's general form

/** The row's name: the format page's for the field ("Cycle laws": "`cycle`: its general form (seam A's cycle form)"). */
export const FORM_TITLE = "Its general form";

/**
 * Each kinetic form in the engine's own words (the cycle forms' module, laws/cycles/forms.py, "What a cycle form is"; the fifth,
 * serial_loaded, from that module's SerialLoadedForm, FR-78), and the key of the form that holds that kinetics' own data. A kinetics
 * not named here is shown under its own name, its data counted.
 */
export const KINETICS = {
  factored: { words: "factored: per mode, a product of Hill saturations", data: "saturation" },
  diagram: { words: "diagram: a mass-action kinetic diagram, whose modes are its Hill cycles", data: "diagram" },
  net_flow: { words: "net flow: per mode, a weighted sum of terms, each dissipative alone, exposing no one-way flux", data: "flux_terms" },
  monomial: { words: "monomial: per mode, a rate written in log space from monomials of the activities", data: "monomial" },
  serial_loaded: { words: "serial loaded: a reversible loaded motor of two steps in series, whose one-way rates keep detailed balance at every drive and load", data: "serial_loaded" },
};

/** The form's keys the card words (forms.py's CycleForm and its docstring); any other key is shown under its own name. */
const FORM_KEYS = new Set(["kinetics", "roles", "rows", "modes", "parameters", "saturation", "diagram", "flux_terms", "monomial", "serial_loaded", "ph_bands", "temperature_K"]);
/** Of those, the ones said whatever the kinetics: the rest are a kinetics' own data. */
const WORDED = new Set(["kinetics", "roles", "rows", "modes", "parameters", "ph_bands", "temperature_K"]);

const plural = (count, one, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;
const rowWords = (row) => (Array.isArray(row) ? `${row[0]} at ${row[1]}` : String(row));
/**
 * An exact integer affine count, scale × parameter + offset, as the manifest writes it ({parameter, scale, offset}: the
 * format page, "Cycle laws", since FR-82), and its value in words as the engine's library pages write it ("n_H - 1"),
 * with a true minus sign: "n_H − 1", "−n_H + 3", "2×n_H".
 */
const isAffine = (count) => Boolean(count) && typeof count === "object" && !Array.isArray(count) && typeof count.parameter === "string" && Number.isInteger(count.scale) && count.scale !== 0 && Number.isInteger(count.offset);
const affineWords = ({ parameter, scale, offset }) => {
  const term = scale === 1 ? parameter : scale === -1 ? `−${parameter}` : `${scale < 0 ? "−" : ""}${Math.abs(scale)}×${parameter}`;
  return offset === 0 ? term : `${term} ${offset > 0 ? "+" : "−"} ${Math.abs(offset)}`;
};
/**
 * An exact integer linear count of several parameters, the sum of scale × parameter over its terms plus an offset, as the
 * manifest writes it ({terms: [[parameter, scale], ...], offset}: forms.py's Linear, FR-86, at main d7788d4c4), in words as
 * the engine's library pages write it ("n_H - n_ATP"), with a true minus sign: "n_H − n_ATP", "2×n_H − n_ATP + 1".
 */
const isLinear = (count) =>
  Boolean(count) && typeof count === "object" && !Array.isArray(count) && Array.isArray(count.terms) && count.terms.length > 0 && Number.isInteger(count.offset)
  && count.terms.every((term) => Array.isArray(term) && typeof term[0] === "string" && Number.isInteger(term[1]) && term[1] !== 0);
const linearWords = ({ terms, offset }) => {
  const said = terms.map(([parameter, scale], index) => {
    const size = Math.abs(scale) === 1 ? parameter : `${Math.abs(scale)}×${parameter}`;
    return index === 0 ? `${scale < 0 ? "−" : ""}${size}` : ` ${scale < 0 ? "−" : "+"} ${size}`;
  });
  return `${said.join("")}${offset === 0 ? "" : ` ${offset > 0 ? "+" : "−"} ${Math.abs(offset)}`}`;
};
/** A change's count, unsigned: as the engine writes it, an affine or a linear count in words. */
const changeWords = (count) => (isAffine(count) ? affineWords(count) : isLinear(count) ? linearWords(count) : count);
/** A mode's count: an integer, a parameter's name, a leading "-" negating it, or an integer affine or linear expression, signed as a whole. */
const countWords = (count) => {
  if (isAffine(count)) {
    const outward = count.scale > 0 ? count : { parameter: count.parameter, scale: -count.scale, offset: -count.offset };
    return `${count.scale > 0 ? "+" : "−"}${outward.offset === 0 ? affineWords(outward) : `(${affineWords(outward)})`}`;
  }
  if (isLinear(count)) {
    // Signed as a whole by its first term, as an affine count is by its scale.
    const up = count.terms[0][1] > 0;
    const outward = up ? count : { terms: count.terms.map(([parameter, scale]) => [parameter, -scale]), offset: -count.offset };
    return `${up ? "+" : "−"}${outward.terms.length === 1 && outward.offset === 0 ? linearWords(outward) : `(${linearWords(outward)})`}`;
  }
  return typeof count === "number" ? (count > 0 ? `+${count}` : `−${-count}`) : String(count).startsWith("-") ? `−${String(count).slice(1)}` : `+${count}`;
};
const valenceWords = (valence) => (valence === null || valence === undefined ? "any valence" : `valence ${valence > 0 ? "+" : valence < 0 ? "−" : ""}${Math.abs(valence)}`);

/** A value the card has no words for, said plainly and never poured: a scalar as it is, a list or an object by its size. */
export function plainValue(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (Array.isArray(value)) return value.length ? plural(value.length, "entry", "entries") : NONE_WORDS;
  if (typeof value === "object") return Object.keys(value).length ? plural(Object.keys(value).length, "key") : NONE_WORDS;
  return String(value);
}

/** What a kinetics' own data is, in a sentence: how many states, steps, terms or rates, never the data. */
function dataWords(kinetics, data) {
  if (kinetics === "diagram" && data && typeof data === "object" && Array.isArray(data.states)) {
    return `${plural(data.states.length, "state")} joined by ${plural((data.edges || []).length, "step")}, with ${plural((data.cycles || []).length, "Hill cycle")}`;
  }
  if (kinetics === "factored" && Array.isArray(data)) {
    const factors = data.map((mode) => (Array.isArray(mode) ? mode : []));
    const on = [...new Set(factors.flat().map((factor) => rowWords(factor?.row)))];
    return `per mode, ${factors.map((mode) => plural(mode.length, "Hill factor")).join("; ")}${on.length ? `, on ${on.join(" and ")}` : ""}`;
  }
  if (kinetics === "net_flow" && Array.isArray(data)) return `${plural(data.flat().length, "term")} over ${plural(data.length, "mode")}`;
  if (kinetics === "monomial" && data && typeof data === "object" && Array.isArray(data.rates)) {
    return `${plural(data.rates.length, "rate")}, one per mode, and ${plural((data.read_roles || []).length, "read role")}: roles its kinetics read and never move`;
  }
  // SerialLoadedForm's fields (forms.py; the engine's design note for FR-78, "SerialLoadedForm"): which parameter holds the
  // intermediate state's energy, how the drive is split across the chemical step, and the row that inhibits the attempt rate.
  if (kinetics === "serial_loaded" && data && typeof data === "object" && !Array.isArray(data) && typeof data.intermediate_energy_kT === "string") {
    const parts = [`the intermediate state's energy is the parameter ${data.intermediate_energy_kT}`];
    if (typeof data.drive_split === "number") parts.push(`the drive is split ${data.drive_split} across the chemical step`);
    else if (typeof data.drive_split === "string") parts.push(`the parameter ${data.drive_split} splits the drive across the chemical step`);
    if (Array.isArray(data.inhibition_role)) {
      parts.push(`${rowWords(data.inhibition_role)} inhibits the attempt rate${typeof data.inhibition_k_mM === "string" ? `, by the parameter ${data.inhibition_k_mM}` : ""}`);
    }
    return parts.join("; ");
  }
  return plainValue(data) ?? "";
}

/** A parameter of the form, as forms.py's Parameter declares it: its unit and its declared range (inclusive bounds). */
function parameterWords(parameter) {
  const parts = [];
  if (parameter.integer) parts.push("a whole number");
  if (parameter.low !== null && parameter.low !== undefined && parameter.high !== null && parameter.high !== undefined) parts.push(`from ${parameter.low} to ${parameter.high}`);
  else if (parameter.low !== null && parameter.low !== undefined) parts.push(`at least ${parameter.low}`);
  else if (parameter.high !== null && parameter.high !== undefined) parts.push(`at most ${parameter.high}`);
  if (parameter.positive) parts.push("above zero");
  parts.push(parameter.unit === "1" ? "no unit" : `in ${parameter.unit}`);
  return parts.join(", ");
}

/**
 * A cycle law's general form in words (the format page, "Cycle laws"; forms.py): its kinetics, each mode and what it
 * moves, its roles, rows and fuel roles, a short statement of its kinetics' own data, its pH bands and temperature
 * domain, and its parameters with their bounds and units. A key that is null says nothing; a key the card does not
 * know is shown under its own name, plainly. Returns the row's summary and the two lists.
 */
export function formWords(form) {
  const known = KINETICS[form.kinetics];
  const modes = Array.isArray(form.modes) ? form.modes : [];
  const roles = Array.isArray(form.roles) ? form.roles : [];
  const rows = Array.isArray(form.rows) ? form.rows : [];
  const parameters = Array.isArray(form.parameters) ? form.parameters : [];
  const items = [];
  if (form.kinetics !== null && form.kinetics !== undefined) items.push({ label: "Kinetics", detail: known ? known.words : `${form.kinetics}: a kinetic form these words do not know yet` });
  for (const mode of modes) {
    const [id, counts] = Array.isArray(mode) ? mode : [String(mode), []];
    const moved = (counts || []).map((count, index) => (count === 0 ? null : `${rowWords(rows[index])} ${countWords(count)}`)).filter(Boolean);
    items.push({ label: `Mode ${id}`, detail: `per forward cycle: ${moved.join(", ") || "no row changed"}` });
  }
  if (roles.length) items.push({ label: "Roles", detail: roles.map((role) => (Array.isArray(role) ? `${role[0]} (${valenceWords(role[1])})` : String(role))).join(", ") });
  if (rows.length) items.push({ label: "Rows", detail: `${rows.map(rowWords).join(", ")}: each a role at the N or P end of its host` });
  // The fuel roles: a key the engine's documents do not explain, shown under its own name.
  if (Array.isArray(form.fuel_roles)) items.push({ label: "fuel_roles", code: true, detail: form.fuel_roles.length ? form.fuel_roles.join(", ") : NONE_WORDS });
  // The kinetics' own data: a sentence of what it is. Another kinetics' empty data key says nothing.
  const dataKey = known ? known.data : form.kinetics;
  const data = form[dataKey];
  if (data !== null && data !== undefined && !(Array.isArray(data) && !data.length)) items.push({ label: `Its ${String(dataKey).replace(/_/g, " ")}`, detail: dataWords(form.kinetics, data) });
  for (const band of Array.isArray(form.ph_bands) ? form.ph_bands : []) items.push({ label: "pH band", detail: `the pH of ${rowWords(band.row)} within ${band.width} of ${band.center}` });
  if (Array.isArray(form.temperature_K)) items.push({ label: "Temperature domain", detail: `${form.temperature_K[0]} to ${form.temperature_K[1]} K` });
  // Any other key under its own name, plainly: one the card does not know, or another kinetics' data where it is not empty.
  for (const [key, value] of Object.entries(form)) {
    if (key === "fuel_roles" || key === dataKey || value === null || value === undefined) continue;
    if (WORDED.has(key) || (FORM_KEYS.has(key) && Array.isArray(value) && !value.length)) continue;
    items.push({ label: key, code: true, detail: plainValue(value) });
  }
  const summary = `${known ? form.kinetics.replace("_", " ") : form.kinetics} kinetics, ${plural(modes.length, "mode")}, ${plural(roles.length, "role")} and ${plural(parameters.length, "parameter")}`;
  return { summary, items, parameters: parameters.map((parameter) => ({ label: parameter.name, code: true, detail: parameterWords(parameter) })) };
}

/** Each interface's own fields as the format page names them ("Each interface's own fields"). */
const FIELD_WORDS = {
  code: "Code",
  gates: "Gates",
  permeant: "Permeant ions",
  voltage_domain_V: "Voltage domain",
  rk4_step_s: "Reference RK4 step bound",
  stage_term: "Stage term",
  loop_term: "Loop term",
  material_term: "Material term",
  charge_bound: "Bound on a charged row",
  material_bound: "Bound on a neutral row",
  forms: "Forms",
  moves: "Moves per forward cycle",
  fuel_kinds: "Fuel kinds",
  hosts: "Hosts",
  basis: "Basis",
  ligands: "Ligands",
  gated: "Gated",
  max_abs_voltage_V: "Largest voltage across a junction",
  model_key: "Definition key",
  layout_fields: "Layout fields",
  experiment_keys: "Experiment keys",
  hooks: "Hooks",
  record_kinds: "Record kinds",
  record_layers: "Record layers",
  parts: "Parts of the step",
  declaration_only: "Declaration only",
  step_method: "Step method",
  closes: "Closes",
  retires: "Retires slots",
  class_name: "Class",
};

/** A value as plain words: a list joined, a pair of numbers as a range, true and false as yes and no. */
function words(key, value, units = {}) {
  if (value === null || value === undefined) return FIELD_NULLS[key] || "not given";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (key === "voltage_domain_V" && Array.isArray(value)) return `${value[0]} to ${value[1]} V`;
  if (key === "permeant" && Array.isArray(value)) return value.map(([species, valence, relative]) => `${species} (valence ${valence}, relative permeability ${relative})`).join(", ");
  if (key === "moves" && Array.isArray(value)) return value.map(([role, count]) => `${role} ${count}`).join(", ");
  if (key === "forms" && typeof value === "string" && FORMS_WORDS[value]) return FORMS_WORDS[value];
  if (Array.isArray(value)) return value.length ? value.map((item) => (typeof item === "object" ? JSON.stringify(item) : String(item))).join(", ") : NONE_WORDS;
  if (typeof value === "object") {
    const entries = Object.entries(value);
    return entries.length ? entries.map(([name, item]) => `${name}: ${typeof item === "object" ? JSON.stringify(item) : item}`).join("; ") : NONE_WORDS;
  }
  const unit = units[key];
  return unit && typeof value === "number" ? `${value} ${unit}` : String(value);
}

/**
 * The manifest's revision for a link, and the words beside it where the map's is another: a file
 * the manifest names is there by construction at the revision it was written from.
 */
function linkAt(library, map) {
  const revision = library.manifest.revision;
  const same = map && ((map.source_base_url || "").includes(`/blob/${revision}/`) || (map.revision && revision.startsWith(map.revision)));
  return { revision, words: same ? "" : `, as declared at main ${library.manifest.short}` };
}

/**
 * The panel's entity for a piece, a model, a row with no piece, a legacy model ID or any other
 * ID, by its page id; null for anything else. `drawn(boxId)`: whether the page draws that Engine
 * view box; where the page has no Engine view (the view standing alone) it is not given, and no
 * box is linked. `map`: the page's scene meta, whose revision the words beside a link compare with.
 * `claims`: the Lean project's claims as the page has read them (laws_claims.js, claimsState): with
 * it a declared piece's card has its proofs, and the list of every claim and each claim answer.
 */
export function describe(library, id, { drawn = null, map = null, claims = null } = {}) {
  if (claims && id === LIST_ID) return describeList(library, claims, map);
  if (claims && claimOf(id)) return describeClaim(library, claims, claimOf(id), map);
  const name = engineId(id);
  if (!name) return null;
  const piece = library.piece(name);
  if (piece) return piece.where === "design" ? describeDesigned(library, piece, map) : describePiece(library, piece, drawn, map, claims);
  const frame = library.frame(name);
  if (frame) return describeModel(library, frame, drawn, map);
  const row = library.rowOf(name);
  if (row) return describeRow(library, row);
  const legacy = library.legacyOf(name);
  if (legacy) return notice(name, `${legacy.id} was listed as a legacy model in the v58 catalogue at ${legacy.revision.slice(0,8)}. The current registry has no active entry for this bookmark.`, "Historical model");
  return isId(name) ? notice(name, `The engine's declarations do not list ${name}: no active registry declares it, so the map does not show it.`, "Not declared") : null;
}

function notice(id, plain, chip) {
  return { id: pageId(id), label: id, kind: "not shown", eyebrow: "Laws library · not shown", status: null, chips: [{ label: chip }], plain, facts: [], sources: [] };
}

/** A key of a piece, said as the manifest states it: its value, an empty list, or the meaning of its null. Null where nothing is said. */
function stated(library, piece, key) {
  const value = piece.declared[key];
  if (value === null || value === undefined) {
    const meaning = library.nullMeaning(piece, key);
    return meaning === "not applicable" ? null : { meaning, words: NULL_WORDS[meaning] };
  }
  if (Array.isArray(value) ? !value.length : typeof value === "object" && !Object.keys(value).length) return { meaning: "none", words: NONE_WORDS };
  return { value };
}

function describePiece(library, piece, drawn, map, claims = null) {
  const d = piece.declared;
  const family = library.familyById.get(piece.family);
  const at = linkAt(library, map);
  const facts = [];
  const sections = [];
  const sources = [];
  const host = library.frame(d.host) || library.piece(d.host) ? d.host : `${d.host} (host outside this catalogue)`;
  facts.push(["ID", d.declared_id === d.id ? d.id : `${d.id}, declared as ${d.declared_id}`]);
  facts.push(["Interface", d.interface]);
  facts.push(["Host", host]);
  facts.push(["Family", d.family]);
  facts.push(["Models", Array.isArray(d.models) ? d.models.map((model) => modelWords(library, model)).join(", ") : list(d.models)]);
  facts.push(["Declared in", d.module_path ? `${d.module_path}, line ${d.line}` : `${d.module}, outside the cells package`]);
  if (d.module_path) sources.push({ path: d.module_path, line: d.line, where: `line ${d.line}${at.words}`, revision: at.revision });
  // The keys a piece of its kind may state, each as the manifest states it.
  for (const key of Object.keys(KEY_WORDS)) {
    const said = stated(library, piece, key);
    if (!said) continue;
    if (!("value" in said)) {
      facts.push([KEY_WORDS[key], said.words]);
      continue;
    }
    const value = said.value;
    switch (key) {
      case "kernels":
        sections.push({ title: "Kernels", items: Object.entries(value).map(([field, kernel]) => ({ label: kernel.function, code: true, detail: `${field}${kernel.module_path ? ` · ${kernel.module_path}` : " · no file of its own"}` })) });
        for (const kernel of Object.values(value)) if (kernel.module_path) sources.push({ path: kernel.module_path, where: `${kernel.function.split(".").at(-1)}${at.words}`, revision: at.revision });
        break;
      case "provenance": {
        facts.push(["Provenance", TAGS[value.tag] || value.tag]);
        if (value.source) facts.push(["Rests on", value.source]);
        const citation = value.citation;
        if (citation) {
          facts.push(["Cited", citation.source]);
          facts.push(["Where in it", citation.place]);
          facts.push(["Licence", citation.licence]);
          facts.push(["Departs from it", citation.departures?.length ? citation.departures.join("; ") : NONE_WORDS]);
          if (citation.works?.length)
            sections.push({
              title: "Works",
              items: citation.works.map((work) => ({
                label: work.title,
                lines: [`${list(work.authors)}, ${work.year}`],
                links: [work.doi ? { text: `doi:${work.doi}`, url: `https://doi.org/${work.doi}` } : null, work.url ? { text: work.url.replace(/^https:\/\//, ""), url: work.url } : null].filter(Boolean),
              })),
            });
          else facts.push(["Works", "the citation names its works in words only, or Cells' own documents"]);
        }
        break;
      }
      case "test":
        facts.push(["Test", value]);
        break;
      case "reads":
        sections.push({ title: "Reads", items: value.map((read) => ({ label: read.name, code: true, detail: `${read.mode}, at the ${read.stage} stage${read.scoped ? ", only the slots it names" : ""}` })) });
        break;
      case "changes":
        sections.push({ title: "Changes", items: value.map((row) => ("species" in row ? { label: row.species, detail: `valence ${row.valence}, relative permeability ${row.relative_permeability}` } : { label: row.role, detail: `${changeWords(row.per_cycle)} per forward cycle` })) });
        break;
      case "owns":
        sections.push({ title: "Owns", items: Object.entries(value).map(([field, axes]) => ({ label: field, code: true, detail: `by ${list(axes)}` })) });
        break;
      case "writes":
        sections.push({ title: "Writes", items: Object.entries(value).map(([field, books]) => ({ label: field, code: true, detail: `booked in ${list(books)}` })) });
        break;
      case "provides":
      case "controls":
      case "ledgers":
        sections.push({ title: KEY_WORDS[key], items: value.map((field) => ({ label: field, code: true })) });
        break;
      case "energy":
        facts.push(["Energy", `heat ${value.heat?.length ? list(value.heat) : "none"}; work ${value.work?.length ? list(value.work) : "none"}`]);
        break;
      case "units":
        sections.push({ title: "Units", items: Object.entries(value).map(([field, unit]) => ({ label: field, code: true, detail: unit === null ? "not stated" : unit })) });
        break;
      case "signs":
        sections.push({ title: "Signs", items: Object.entries(value).map(([field, sign]) => ({ label: field, code: true, detail: typeof sign === "string" ? sign : [sign.from && sign.to ? `from ${sign.from} to ${sign.to}` : null, sign.says].filter(Boolean).join(": ") || JSON.stringify(sign) })) });
        break;
      case "requires":
        facts.push(["Requires before it", value.laws?.length ? list(value.laws) : NONE_WORDS]);
        facts.push(["Requires the kinds", value.kinds?.length ? list(value.kinds) : NONE_WORDS]);
        break;
      default:
        break;
    }
  }
  // The rest of its declaration, by its interface's own fields. A cycle law's general form is said in words, and where
  // it is set it carries the law (the format page): its own moves may be empty and its kernels are null, so say so.
  const form = d.fields?.cycle && typeof d.fields.cycle === "object" ? d.fields.cycle : null;
  for (const [key, value] of Object.entries(d.fields || {})) {
    if (form && (key === "kinetics" || key === "domain_valid") && value === null) continue;
    if (key === "cycle" && form) {
      const said = formWords(form);
      facts.push([FORM_TITLE, `${said.summary}; below`]);
      sections.push({ title: FORM_TITLE, items: said.items });
      if (said.parameters.length) sections.push({ title: `${FORM_TITLE}: its parameters`, items: said.parameters });
      continue;
    }
    if (key === "moves" && form && Array.isArray(value) && !value.length) {
      facts.push([FIELD_WORDS.moves, "none of its own: its general form carries them"]);
      continue;
    }
    facts.push([key === "cycle" ? FORM_TITLE : FIELD_WORDS[key] || key, words(key, value, d.units || {})]);
  }
  // How it stands, from the one resolver (laws_standing.js): the engine's word with its source and its scope, or why its
  // scope is not given; its word's meaning in the standing file's own words; each record apart, never one verdict of them.
  const standing = standingOf(d.id, library);
  facts.push(...standingFacts(standing));
  const records = standingSections(standing, map);
  const page = pageOf(piece, d, at, library, d.module_path ? "no page yet: the engine's pages are written in batches" : "none: a piece outside the cells package has no page");
  facts.push(page.fact);
  if (page.source) sources.push(page.source);
  const declared = (piece.declared_by || []).map((entry) => ({ id: pageId(entry.frame), label: entry.how === "direct" ? entry.frame : `${entry.frame} (through ${entry.via})`, swatch: "laws-rack" }));
  const opens = [{ title: "Declared by", items: declared, count: declared.length }];
  if (d.laws?.length) opens.push({ title: "Laws it hosts", items: d.laws.map((law) => ({ id: pageId(library.piece(law)?.id || law), label: library.piece(law)?.id || law, swatch: "laws-declared" })), count: d.laws.length });
  // The way back to the Engine view: the box that holds its file, or the operator's own part, where the page draws it.
  const boxes = [piece.box?.id, d.piece === "operator" ? `op.${piece.id}` : null].filter((box) => box && drawn && drawn(box));
  // Its proofs in the Lean project: a part of their own, first after its facts and apart from its status (laws_claims.js).
  const proofs = claims ? proofsPart(claims, piece, map, library.manifest) : null;
  if (proofs) sections.unshift(proofs.section);
  // How it stands goes first after its facts, beside the Status row it belongs to; then its proofs, apart.
  if (records.length) sections.unshift(...records);
  return {
    id: pageId(piece.id),
    label: piece.id,
    kind: piece.kind,
    eyebrow: `${family?.label || piece.family} · ${interfaceWords(d)}`,
    status: null,
    chips: [{ label: whereWords(piece) }, ...(d.provenance?.tag ? [{ label: capitalise(TAGS[d.provenance.tag] || d.provenance.tag).replace(/ \(.*\)$/, "") }] : [])],
    plain: `${/^[aeiou]/i.test(interfaceWords(d)) ? "An" : "A"} ${interfaceWords(d)}, hosted by ${host}${d.family !== d.host ? `, in the registries of ${d.family}` : ""}. The engine declares it in ${d.module_path || d.module}${d.line ? `, at line ${d.line}` : ""}. Being declared is not a level: its status is said apart, where the declarations give one.`,
    ...(page.note ? { note: page.note } : {}),
    facts,
    sections,
    opens,
    related: boxes.length ? [{ title: "On the Engine view", ids: boxes }] : [],
    sources,
    ...(proofs?.pending ? { pending: proofs.pending } : {}),
  };
}

const capitalise = (text) => text.charAt(0).toUpperCase() + text.slice(1);

function describeDesigned(library, piece, map) {
  const at = linkAt(library, map);
  return {
    id: pageId(piece.id),
    label: piece.id,
    kind: piece.kind,
    eyebrow: `Named in a design note · ${piece.kind}`,
    status: null,
    chips: [{ label: whereWords(piece) }],
    plain: "A design note names this law, and the engine's declarations do not list it: there is no declared piece of it.",
    facts: [],
    sections: [{ title: "Named in", note: `Each note names it at main ${library.manifest.short}, the revision of the declarations.`, items: piece.named_in.map((note) => ({ label: note.path, code: true, detail: `${note.section}, line ${note.line}` })) }],
    sources: piece.named_in.map((note) => ({ path: note.path, where: `line ${note.line}${at.words}`, revision: at.revision })),
  };
}

const MODEL_WORDS = {
  "inner model": "The inner model: it hosts its own laws and its kinds.",
  composite: "The composite: an inner model and any ordered list of operators. Any ordered list of them is a definition's composition.",
  composition: "A composition: the composite with a fixed operator list, an inner model and each operator by position.",
  [FAMILY]: "The registry lists this active model with no declared rows.",
  "family with rows": "A model family of its own: its laws and its operators are its rows, each a declared piece of its own interface.",
};

function describeModel(library, frame, drawn, map) {
  const d = frame.declared;
  // A model's standing, from the standing file's `models` by the one resolver (the declarations give a model none).
  const standing = standingOf(d.id, library);
  const at = linkAt(library, map);
  const slotWords = (row, index) => {
    const tag = row.tags?.[index];
    return tag === null || tag === undefined ? "" : row.role === "channel law" ? ` (code ${tag})` : row.role === "kind" ? ` (key ${tag})` : ` (position ${tag})`;
  };
  const opens = (frame.rows || []).map((row) => ({
    title: row.label,
    items: [
      ...row.pieces.map((id, index) => ({ id: pageId(id), label: `${id}${slotWords(row, index)}`, swatch: swatchOf(library.piece(id)) })),
      ...(row.none || []).map((entry) => ({ id: pageId(entry.id), label: `${entry.id} (no piece of its own)`, swatch: "laws-none" })),
    ],
    count: row.pieces.length + (row.none || []).length,
  }));
  const facts = [["ID", d.declared_id === d.id ? d.id : `${d.id}, declared as ${d.declared_id}`], ["Type", d.type]];
  if (frame.inner) facts.push(["Holds", `the inner model ${frame.inner}`]);
  facts.push(["Its definitions are read by", `${d.module_path} (${d.module})`]);
  if (d.next_code !== null && d.next_code !== undefined) facts.push(["Next free channel code", `${d.next_code}: a new channel law takes it`]);
  facts.push(["Rows", d.rows.length ? String(d.rows.length) : NONE_WORDS]);
  facts.push(...standingFacts(standing));
  const page = pageOf(frame, d, at, library, d.type === "family" && !d.rows.length ? "none: a family with no rows gets no page" : "no page yet: the engine's pages are written in batches");
  facts.push(page.fact);
  const sources = [{ path: d.module_path, line: d.line, where: `its parse${at.words}`, revision: at.revision }];
  if (page.source) sources.push(page.source);
  const records = standingSections(standing, map);
  const boxes = (frame.boxes || []).filter((box) => drawn && drawn(box.id)).map((box) => box.id);
  return {
    id: pageId(frame.id),
    label: frame.id,
    kind: "frame",
    eyebrow: frame.kind === FAMILY && !frame.rows.length ? "A model family with no rows" : `A model · ${frame.kind}`,
    status: null,
    chips: [{ label: "An active model of the engine's declarations" }],
    plain: (frame.kind === FAMILY && frame.rows.length ? MODEL_WORDS["family with rows"] : MODEL_WORDS[frame.kind]) || null,
    ...(page.note ? { note: page.note } : {}),
    facts,
    ...(records.length ? { sections: records } : {}),
    opens,
    related: boxes.length ? [{ title: "On the Engine view", ids: boxes }] : [],
    sources,
  };
}

/** A row of a model that has no entry of its own (a fuel kind): what the model's rows and its pieces say of it. */
function describeRow(library, row) {
  const users = library.pieces.filter((piece) => (piece.declared?.fields?.fuel_kinds || []).some((id) => namespaced(id) === namespaced(row.id)));
  return {
    id: pageId(row.id),
    label: row.id,
    kind: row.role,
    eyebrow: `A row of ${row.frame} · ${row.role}`,
    status: null,
    chips: [{ label: "No piece of its own" }],
    plain: `A ${row.role} of the model ${row.frame}: a row with no entry of its own in the engine's declarations, so they say nothing more of it.`,
    facts: [["Model", row.frame], ["Role", row.role]],
    opens: [{ title: "Runs the cycle laws", items: users.map((piece) => ({ id: pageId(piece.id), label: piece.id, swatch: "laws-declared" })), count: users.length }],
    sources: [],
  };
}

/**
 * The doors this view offers on another view's parts (the viewer asks every view it offers):
 * - an Engine view box that holds the files of declared pieces: one into the library with them picked out;
 * - an Engine view box that a declared model's card names: one onto that model's card;
 * - an Engine view operator (op.<id>) the manifest declares: one onto that operator;
 * - a unit of the Protein atlas: one onto each of its laws the manifest declares; and for those it
 *   does not, lines of words that open nothing (no lens): one for each mark the law-port inventory
 *   gives them (law_port.js), and one that names each law the inventory has no row for.
 */
export function doorsFor(entity, scene) {
  if (!entity?.id || !scene?.laws?.pieces) return [];
  const library = libraryOf(scene.laws);
  if (!library) return [];
  const out = [];
  // The Engine map's part that gives the Lean project's totals: the way to its every claim, piece by piece.
  if (entity.id === LEAN_PART) out.push({ label: "List every Lean claim in the Laws library", lens: "laws", select: LIST_ID });
  const mapped = mappedCellLaws(scene).get(entity.id);
  if (mapped?.size) out.push({ label: `Explore ${mapped.size} mapped ${mapped.size === 1 ? "piece" : "pieces"} in the Laws atlas`, lens: "laws", value: "cell/" + entity.id });
  const count = library.inBox(entity.id).length;
  if (count) out.push({ label: `Show its ${count} declared piece${count === 1 ? "" : "s"} in the Laws library`, lens: "laws", value: entity.id });
  // The models this box stands for, by the links their own cards give ("On the Engine view"): the way back to each card. A part
  // that is exactly one model (its `engine_id`) has that door beside the model's standing already (map_standing.js).
  for (const frame of library.frames) if (frame.id !== entity.engine_id && (frame.boxes || []).some((box) => box.id === entity.id)) out.push({ label: `Explore ${frame.id} in the Laws atlas`, lens: "laws", value: pageId(frame.id) });
  const operator = entity.id.startsWith("op.") ? library.piece(entity.id.slice(3)) : null;
  if (operator?.declared?.piece === "operator") out.push({ label: `Explore ${operator.id} in the Laws atlas`, lens: "laws", value: pageId(operator.id) });
  const undeclared = [];
  for (const law of unitLaws(entity)) {
    const piece = library.piece(law);
    if (piece?.where === "declared") out.push({ label: `Explore ${piece.id} in the Laws atlas`, lens: "laws", value: pageId(piece.id) });
    else undeclared.push(law);
  }
  // The laws no active model declares, named as the unit's panel names them: a line for each mark's
  // words in the law-port inventory, the laws of one mark gathered; and one line for the laws it has no row for.
  const { lines, uncovered } = portLines(portTable(scene), entity.id.replace(/^unit\./, ""), undeclared, unitLaws(entity));
  for (const line of lines) out.push({ says: true, label: line.label });
  if (uncovered.length === 1) out.push({ says: true, label: `No active model declares this unit's law ${uncovered[0]}. The engine's declarations do not list it, and the Laws library does not show it.` });
  else if (uncovered.length) out.push({ says: true, label: `No active model declares these laws of this unit: ${uncovered.join(", ")}. The engine's declarations do not list them, and the Laws library does not show them.` });
  return out;
}

/** The laws a unit of the Protein atlas names (its "Laws in the inventory" list), as its panel names them: an ID, or the inventory's words where it has none. */
export function unitLaws(entity) {
  if (entity?.kind !== "unit") return [];
  return (entity.sections || []).filter((section) => section.key === "laws").flatMap((section) => (section.items || []).map((item) => item.label)).filter(Boolean);
}

/** The Engine map's part whose facts are the Lean project's totals (tools/extract_architecture.py, lean_claims). */
export const LEAN_PART = "val.lean_proofs";

const cellMappings = new WeakMap();
/** The map explicitly depicts a unit at a capability, and its inventory names a declared piece. */
export function mappedCellLaws(scene) {
  if (!scene?.laws) return new Map();
  if (cellMappings.has(scene)) return cellMappings.get(scene);
  const result = new Map(),
    units = new Map((scene.entities || []).map((e) => [e.id, e]));
  const library = libraryOf(scene.laws);
  for (const { kind, from, to } of scene.relations || []) {
    if (kind !== "shown_as" || !units.get(to) || !library) continue;
    for (const law of unitLaws(units.get(from))) {
      const piece = library.piece(law);
      if (!piece?.declared) continue;
      if (!result.has(to)) result.set(to, new Map());
      const pieces = result.get(to);
      if (!pieces.has(piece.id)) pieces.set(piece.id, new Set());
      pieces.get(piece.id).add(from);
    }
  }
  cellMappings.set(scene, result);
  return result;
}

/**
 * The list that stands in where 3D cannot be drawn, and the keyboard's way in: every piece by family, the models, what
 * is not shown, and the Lean project's claims (the list of every claim, and each claim once the page has read them).
 */
export function sections(library, claims = null) {
  const out = library.families.map((family) => ({
    label: family.label,
    ...(library.inFamily.get(family.id).some((piece) => standingRow(library, piece.declared?.id).sign) ? { note: STANDING_NOTE } : {}),
    entities: library.inFamily.get(family.id).map((piece) => {
      // How it stands, by the one resolver: a sign with its words where a level is stated, and those words to find it by.
      const standing = standingRow(library, piece.declared?.id);
      return {
        id: pageId(piece.id),
        label: piece.id,
        swatch: swatchOf(piece),
        keywords: [piece.declared?.id, piece.declared?.interface, piece.kind, piece.declared?.module_path, family.label, whereWords(piece), standing.words].filter(Boolean).join(" "),
        ...(standing.sign ? { sign: standing.sign } : {}),
      };
    }),
  }));
  // The models, each with its standing as the pieces have theirs (the standing file's `models`, by the same resolver).
  const modelRow = (frame, swatch, words) => {
    const standing = standingRow(library, frame.declared.id);
    return { id: pageId(frame.id), label: frame.id, swatch, keywords: [words, standing.words].filter(Boolean).join(" "), ...(standing.sign ? { sign: standing.sign } : {}) };
  };
  const noted = (frames) => (frames.some((frame) => standingRow(library, frame.declared.id).sign) ? { note: STANDING_NOTE } : {});
  out.push({ label: "Models", ...noted(library.racks), entities: library.racks.map((frame) => modelRow(frame, "laws-rack", [frame.kind, frame.declared.id, frame.declared.module_path].join(" "))) });
  out.push({ label: "Model families with no rows", ...noted(library.cases), entities: library.cases.map((frame) => modelRow(frame, "laws-case", `model family ${frame.declared.id} ${frame.declared.module_path}`)) });
  out.push({ label: "Rows with no piece of their own", entities: [...library.rowOnly.values()].map((row) => ({ id: pageId(row.id), label: row.id, swatch: "laws-none", keywords: `${row.role} ${row.frame}` })) });
  // What the wall does not show, by ID as the manifest gives it, in the manifest's own words.
  out.push({ label: "Historical model bookmarks · v58", limit: 12, entities: [...library.legacy.values()].map((item) => ({ id: pageId(item.id), label: item.id, keywords: "legacy older model family not shown" })) });
  // The claims, once read (a List that asked for them is drawn again when they are: `pending`, src/ui/viewer.js).
  if (claims) out.push({ label: "The Lean project's claims", limit: 12, entities: listEntries(claims), ...(claims.status === "loading" && claims.ready ? { pending: claims.ready } : {}) });
  return out.filter((section) => section.entities.length);
}

/** The list and the panel where no 3D can be drawn (the viewer's text fallback): from the scene's `laws`. */
const libraries = new WeakMap();
const libraryOf = (raw) => {
  if (!raw?.pieces) return null;
  if (!libraries.has(raw)) libraries.set(raw, new Library(raw));
  return libraries.get(raw);
};
export const textSections = (scene) => (libraryOf(scene?.laws) ? sections(libraryOf(scene.laws), claimsSeen(scene)) : []);
export const textDescribe = (scene, id) => (libraryOf(scene?.laws) ? describe(libraryOf(scene.laws), id, { drawn: drawnIn(scene), map: scene.meta, claims: claimsState(scene) }) : null);

/** Whether the page draws an Engine view box, read from the scene: null where the page has no Engine view. */
export function drawnIn(scene, lensOf = null) {
  const entities = scene?.entities || [];
  if (!entities.length) return null;
  const groups = new Map((scene.groups || []).map((group) => [group.id, group.lens || "engine"]));
  const byId = new Map(entities.map((entity) => [entity.id, entity]));
  return (id) => {
    const entity = byId.get(id);
    return Boolean(entity) && (lensOf ? lensOf(entity) : groups.get(entity.group) || "engine") === "engine";
  };
}

export { PREFIX };
