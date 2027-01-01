// The protein atlas lens: the units of Cells' law inventory, each across the membrane where its
// law acts. The picture is a few long pieces of membrane, cut along their front, with a unit in
// the cut (protein_units.js says where each stands and which published structure it wears); the
// neighbouring cell's membrane over the junction channels, the ER's and the mitochondrion's are
// pieces of their own.
//
// The picture keeps the inventory's own distinction, and form carries it:
//   assigned in source   a published structure, of the protein itself or of its nearest relative;
//                        a solid schematic from the stated subunit counts until it is in;
//   candidate            the candidate's schematic, drawn clear;
//   generic              a plain grey stand-in with no subunits: no protein is assigned.
// These are the inventory's words, not engine statuses.
//
// A unit has no species; which gene products would make it does. The inventory's candidates
// are human. Another species' atlas (schema/SPECIES_ATLAS.md) changes what the panel lists
// and puts a flat ring beside each unit where that species differs. The units, their forms
// and the engine's laws are the same in every atlas.
//
// The lens shows one of two things. "units" is that board: the units of Cells' law inventory.
// "own" is the species' own proteins on shelves (schema/SPECIES_PROTEINS.md), whether or not
// they are listed with a unit of the inventory: protein_shelves.js reads them and shelves_view.js draws them.
// Their file is published beside the page and fetched when the species is first shown.

import * as THREE from "../three.js";
import { disposeTree } from "../core/stage.js";
import { SHEET, UPPER, findingMark, membrane, schematic } from "./protein_parts.js";
import { BASES, LICENCE_NOTE, LICENCE_TAG, NAMES_FILE, NO_SHELF, SIDES, Shelves, keyOf, licenceClass, loadBeside, parseKey, plural } from "./protein_shelves.js";
import { NM, ProteinFinery, matter, painted, stands } from "./proteins_levels.js";
import { UnitShapes, layoutUnits } from "./protein_units.js";
import { fitView } from "./laws_marks.js";
import { ORDERED_MARKS, ShelvesView, columnsFor, freeOf, opensFor, shapeFor } from "./shelves_view.js";
import { isPhone } from "../core/border.js";
import { ProteinStage } from "./protein_stage.js"; // the close-up

// The legend's row for the whole stack of a species with several shelves, beside its shelves' rows.
const WHOLE = "stack";

const HALF = SHEET / 2;
const WHITE = new THREE.Color(0xffffff), BLACK = new THREE.Color(0x000000);

// How each tone is drawn: its matter (proteins_levels.js), and its colour. "named" is the colour of a protein the law names;
// "generic" is grey. `wears` marks the published structures: their subunits' colours are their own points'.
const TONES = {
  main: { kind: "body", hue: "named", shade: 0 },
  alt: { kind: "body", hue: "named", shade: -0.24 },
  aux: { kind: "body", hue: "named", shade: 0.36 },
  second: { kind: "body", hue: "named", shade: 0.44 },
  secondAlt: { kind: "body", hue: "named", shade: 0.27 },
  ghost: { kind: "clear", hue: "named", shade: 0.3, opacity: 0.26 },
  glass: { kind: "clear", hue: "named", shade: 0.08, opacity: 0.4 },
  glassAlt: { kind: "clear", hue: "named", shade: -0.06, opacity: 0.4 },
  glassAux: { kind: "clear", hue: "named", shade: 0.32, opacity: 0.32 },
  plain: { kind: "standin", hue: "generic", shade: 0, side: THREE.DoubleSide },
  plainSoft: { kind: "standin", hue: "generic", shade: 0.12, opacity: 0.55 },
  structure: { kind: "structure", wears: true },
};
const CLEAR = { main: "glass", alt: "glassAlt", aux: "glassAux", second: "glassAux", secondAlt: "glassAux", ghost: "ghost" };
const SHEET_HUE = { plasma: "bioMembrane", neighbour: "bioMembrane", er: "bioEr", mitochondria: "bioMito" };
const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const day = (iso) => (iso ? `${Number(iso.slice(8, 10))} ${months[Number(iso.slice(5, 7)) - 1]} ${iso.slice(0, 4)}` : "");

/** What is known about the identifiers the engine gained since the inventory: a dated review, or nothing. */
function gainedNote(gained) {
  const review = gained.review;
  if (!review) return "The inventory has not reviewed them, so a law added since would be missing here.";
  if (review.covers_all) return review.text;
  return `${review.count} of them were reviewed on ${day(review.date)}; the rest are unreviewed, so a law added since would be missing here.`;
}

const lower = (text) => text.charAt(0).toLowerCase() + text.slice(1);
const LAWS_NOTE = "The same laws for every species.";
const number = (value) => Number(value).toLocaleString("en-US");

/** What the scene says of one species' own proteins (the file beside the page), or null. */
export function shelvesOf(proteins, id) {
  return (proteins?.shelves || []).find((item) => item.id === id) || null;
}

/**
 * Which of the two the atlas opens on for a species: the units of Cells' law inventory, or the
 * species' own proteins. A species in which the atlas found almost none of those units,
 * or which has no side of the atlas at all, says most with its own proteins.
 */
export function firstMode(proteins, id) {
  if (!shelvesOf(proteins, id)) return "units";
  const atlas = atlasOf(proteins, id);
  return !atlas || quietAtlas(proteins, atlas) ? "own" : "units";
}

/** One species' atlas in the scene's protein block, or null. */
export function atlasOf(proteins, id) {
  return (proteins?.atlases || []).find((atlas) => atlas.id === id) || null;
}

/** The atlas the view opens on: the inventory's own, else the first; null in a scene without atlases. */
export function defaultAtlas(proteins) {
  const atlases = proteins?.atlases || [];
  return (atlases.find((atlas) => atlas.reference) || atlases[0])?.id ?? null;
}

/**
 * Whether a species' atlas differs from the inventory's for so many units that a ring
 * beside each would bury the picture (a bacterium has almost none of the units the
 * laws name). Such an atlas is shown quietly: no rings, and the units it found no product
 * for, or another family for, are drawn faint.
 */
export function quietAtlas(proteins, atlas) {
  if (!atlas || atlas.reference) return false;
  const marked = new Set((proteins.findings || []).filter((word) => word.mark).map((word) => word.id));
  const differing = (atlas.findings || []).filter((item) => marked.has(item.id)).reduce((sum, item) => sum + item.count, 0);
  return differing > (atlas.counts?.units || 0) / 4;
}

/**
 * A unit as one species' atlas shows it: the same unit, form and engine laws, with that
 * species' finding and its gene products where the inventory's candidates stood.
 * In the inventory's own atlas (human) a unit is the scene's part, untouched.
 */
export function inSpecies(entity, proteins, id) {
  const atlas = atlasOf(proteins, id);
  if (!entity || entity.kind !== "unit" || !atlas || atlas.reference) return entity;
  const own = entity.species?.[atlas.id] || {};
  const evidence = proteins.unitEvidence?.get(atlas.id)?.units?.[entity.id] || own;
  const word = (proteins.findings || []).find((item) => item.id === own.finding) || null;
  // In a quiet atlas a unit that differs is drawn faint, and the same faint mark says so in words.
  const quiet = quietAtlas(proteins, atlas);
  const swatch = word?.mark ? (quiet ? "find-faint" : `find-${word.mark}`) : null;
  const said = `${atlas.label}: ${word ? lower(word.label) : "no entry"}`;
  const sections = (entity.sections || [])
    .filter((section) => section.key !== "products")
    .map((section) => (section.key === "laws" ? { ...section, note: LAWS_NOTE } : section));
  sections.splice(sections.findIndex((section) => section.key === "laws") + 1, 0, { key: "products", title: `${atlas.label} gene products`, items: evidence.items || [] });
  return {
    ...entity,
    chips: [...(entity.chips || []), { label: said, title: word?.description || proteins.no_entry, swatch }],
    finding: { title: atlas.label, organism: atlas.organism, swatch, text: word?.sentence || proteins.no_entry, note: evidence.note || null, more: word?.more || null },
    sections,
    sign: swatch && !quiet ? { swatch, title: said } : null,
    faint: Boolean(swatch) && quiet,
    keywords: [entity.keywords, own.keywords].filter(Boolean).join(" "),
  };
}

/** A list of clauses as a sentence's parts: "a", "a and b", "a, b and c". */
const listed = (items) => (items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`);

/**
 * How a species' products were found, and what their records are: two sentences from the two
 * counts the scene gives (schema/SPECIES_ATLAS.md), kept apart. How a product was found decides
 * what it is a candidate for; how its entry was written never does. A scene made before the
 * two facts were kept apart has neither count, and then nothing is said of either.
 */
export function productWords(counts, foundBy, entries) {
  const total = counts.products;
  if (!total || !foundBy || !entries) return "";
  const n = (list, id) => list.find((item) => item.id === id)?.count || 0;
  const one = (count, single, many) => (count === 1 ? single : many);
  const found = [
    [n(foundBy, "family signature"), (c) => `by the signature of a family that makes the machine, ${one(c, "a candidate", "candidates")} by family, not ${one(c, "an established counterpart", "established counterparts")}`],
    [n(foundBy, "similarity search"), (c) => `by sequence similarity, ${one(c, "a candidate", "candidates")}, not ${one(c, "an established counterpart", "established counterparts")}`],
    [n(foundBy, "accessory signature"), (c) => `only by that of a family that goes with one (a regulator, or a subunit that makes none by itself), no ${one(c, "candidate", "candidates")} for its own work`],
    [n(foundBy, "named in a publication"), () => "named in a publication"],
    [n(foundBy, "not stated"), () => "in a way the file does not state"],
  ].filter(([count]) => count);
  // The records: UniProtKB entries are named once, then counted by how they were written.
  let entryNamed = false;
  const uniprot = (c, how) => {
    const noun = entryNamed ? "" : `UniProtKB ${one(c, "entry", "entries")} `;
    entryNamed = true;
    return `${noun}${how}`;
  };
  const records = [
    [n(entries, "reviewed"), (c) => uniprot(c, "reviewed by a curator")],
    [n(entries, "unreviewed"), (c) => uniprot(c, "annotated automatically")],
    [n(entries, "genome annotation"), (c) => `${one(c, "a gene model or genome-record protein", "gene models or genome-record proteins")} with no UniProtKB entry`],
    [n(entries, "not stated"), () => "not stated in the file"],
  ].filter(([count]) => count);
  // A kind that covers every product is said with "all"; several are counted one by one.
  const counted = (parts) => (parts.length === 1 && parts[0][0] === total ? [`${total === 1 ? "the one" : `all ${number(total)}`} ${parts[0][1](total)}`] : parts.map(([count, said]) => `${number(count)} ${said(count)}`));
  const reviewed = n(entries, "reviewed");
  return [
    `How they were found: ${counted(found).join("; ")}.`,
    records.length ? `Their records: ${counted(records).join(", ")}${reviewed ? "; a reviewed entry says how the entry was written, not that the protein does a unit's work" : ""}.` : "",
  ].filter(Boolean).join(" ");
}

/** What the units' shapes were worked out from, beside what else the inventory's sources gave (tools/shape_units.py). */
const SHAPES_FROM = { "RCSB Protein Data Bank": "the coordinates that the shapes drawn are worked out from", UniProt: "which residues lie on which side of the membrane, by which the shapes stand in it" };
/** Said in their place where the file of published structures could not be read. */
const NO_SHAPES = "The published structures could not be fetched: the shapes are schematic, drawn from subunit counts, and not to scale.";
/** What the shapes are, on a species other than the inventory's own. */
const SHAPES_SAID = "Shapes show what the engine's law names, the same for every species; a unit's panel says whose structure is drawn.";

/**
 * What the view says on a species other than the inventory's own: the species' counts, sources
 * and findings. The units and laws are named as the engine's, the same for every species, and
 * nothing here says the engine models the species' proteins. It reads the data only.
 */
export function speciesWords(proteins, species) {
  // A species named by a plain word is written small in a sentence ("the planarian atlas"); a name such as Syn3A keeps its letters.
  const name = /^[A-Z][a-z]+$/.test(species.label) ? lower(species.label) : species.label;
  const counts = species.counts;
  const words = new Map((proteins.findings || []).map((word) => [word.id, word]));
  // The two facts of the products, apart. A scene made before they were has neither, and the card then says nothing of them.
  const kept = Array.isArray(species.found_by) && Array.isArray(species.entries);
  const said = kept ? productWords(counts, species.found_by, species.entries) : "";
  const quiet = quietAtlas(proteins, species);
  const more = (species.extra || []).length;
  return {
    caveat: quiet
      ? `${SHAPES_SAID} A unit drawn faint is one the ${name} atlas found no gene product for.`
      : `${SHAPES_SAID} A ring marks a unit where the ${name} atlas differs.`,
    stamp: `${species.label} atlas${species.made ? ` of ${day(species.made)}` : ""} · inventory of ${day(proteins.stamp.created)}`,
    findings: {
      title: "In this species",
      unit: "units",
      items: (species.findings || []).map((item) => {
        const word = words.get(item.id);
        return { id: item.id, label: word?.label || item.id, title: word?.description, count: item.count, swatch: word?.mark ? (quiet ? "find-faint" : `find-${word.mark}`) : null };
      }),
    },
    card: {
      heading: `${species.label} atlas`,
      organism: species.organism,
      stats: [[counts.with_products, `of ${counts.units} units have products`], [counts.products, "gene products"], ...(kept ? [[counts.candidates, "of them candidates for a unit"]] : [])],
      text: species.plain,
      check:
        `The ${counts.units} units of Cells' law inventory and their laws are the same for every species. Listed here are the ${name} gene products that would make each unit, not anything the engine models.` +
        (said ? ` ${said}` : "") +
        // Where the species has almost none of these units, the card points at the proteins it does have.
        (quiet && more ? ` Most of these units were not found in it. The ${more} of its own proteins that bear on the picture are listed below.` : ""),
      method: species.method,
      extra: species.extra,
      extraOpen: quiet && more > 0,
      sources: species.sources || [],
      notCopied: species.not_copied,
    },
  };
}

export class ProteinLens {
  constructor(stage, model, labels) {
    this.id = "proteins";
    this.stage = stage;
    this.model = model;
    this.labels = labels;
    this.atlas = model.raw.proteins;
    this.root = new THREE.Group();
    this.nodes = new Map(); // unit id -> { entity, group, meshes, reach, top, ... }
    this.tones = new Map();
    this.sheets = [];
    this.districts = [];
    this.selected = null;
    this.hovered = null;
    this.isolate = null; // a mapping id
    this.evidence = null; // a kind of evidence
    this.shown = defaultAtlas(this.atlas); // the id of the atlas shown
    this.species = null; // that atlas, when it is another species than the inventory's own
    this.list = model.raw.species || []; // the species the page can show (schema/SPECIES.md)
    this.page = this.shown; // the species the page shows; it may have no atlas yet
    this.finding = null; // one thing the species' atlas found, shown alone
    this.waitingFinding = null; // a finding asked for while the species' own proteins were still being fetched
    this.marks = []; // the rings beside the units where the species differs
    this.markMaterial = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
    this.active = false;
    this.finery = new ProteinFinery(this); // the tab's light at every level, and its shadows above Standard (proteins_levels.js)
    // The species' own proteins: which of the two is shown, what the visitor asked for, and
    // each species' shelves once its file is in.
    this.mode = "units"; // "units": the units of Cells' law inventory; "own": the species' own proteins
    this.wanted = null; // the one of the two the visitor asked for, kept from species to species
    this.own = new Map(); // species id -> { status: "loading" | "ready" | "failed", shelves, views, error, promise }
    this.mounted = null; // the shelves that are drawn, in place of the board of units; null while the board is
    this.markName = null; // the mark the legend's last block shows
    this.ready = null; // settles when what the lens is about to show has loaded
    this.build();
    this.applyPalette(stage.palette);
  }

  // ------------------------------------------------------------ the units' picture

  build() {
    const units = this.model.inGroup("proteins");
    this.districts = this.atlas.districts
      .map((district) => ({ ...district, units: units.filter((unit) => unit.district === district.id) }))
      .filter((district) => district.units.length);
    this.shapes = new UnitShapes(this.model.raw);
    this.dashes = new THREE.LineDashedMaterial({ transparent: true, opacity: 0.9, dashSize: 0.7, gapSize: 0.5 });
    for (const entity of units) {
      const node = this.makeUnit(entity);
      node.group.userData.pick = entity.id;
      this.root.add(node.group);
      this.nodes.set(entity.id, node);
    }
    // One ring marks the unit in focus, a lighter one the unit under the pointer.
    const ring = new THREE.TorusGeometry(1, 0.02, 8, 72);
    this.ring = new THREE.Mesh(ring, new THREE.MeshBasicMaterial());
    this.hoverRing = new THREE.Mesh(ring, new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.6 }));
    for (const mark of [this.ring, this.hoverRing]) {
      mark.rotation.x = Math.PI / 2;
      mark.visible = false;
      mark.renderOrder = 6;
      mark.userData.unpickable = true;
      this.root.add(mark);
    }
    this.lay();
  }

  /** Whether the window is a wide one: the units stand in few long rows there, in more and shorter ones on a tall one. */
  get wide() {
    return !(this.stage.width < this.stage.height * 0.9);
  }

  /** Every unit put in its place, and the pieces of membrane they stand in, for the window as it is (layoutUnits). */
  lay() {
    this.laidWide = this.wide;
    const laid = layoutUnits(this.districts.map(({ id, units }) => ({ id, units: units.map((unit) => unit.id) })), { wide: this.laidWide });
    for (const { group, body, faces } of this.sheets) {
      group.removeFromParent();
      for (const mesh of group.children) mesh.geometry.dispose();
      body.dispose();
      faces.dispose();
    }
    this.sheets = laid.sheets.map(({ name, width, depth, x, y, z }) => {
      const sheet = membrane(width, depth, 4);
      // Cut through where the units stand, a piece hides what lies in it behind the cut: it is drawn as the solid thing it is.
      for (const material of [sheet.body, sheet.faces]) Object.assign(material, { transparent: false, depthWrite: true });
      sheet.group.position.set(x, y, z);
      this.root.add(sheet.group);
      return { ...sheet, hue: SHEET_HUE[name] };
    });
    this.tags = laid.tags.map(({ district, x, y, z }) => ({ text: this.districts.find((item) => item.id === district).label, anchor: new THREE.Vector3(x, y, z) }));
    this.board = laid.bounds;
    this.corners = laid.corners.map((corner) => new THREE.Vector3(...corner));
    const { minX } = laid.bounds;
    this.sides = [{ text: "Outside the cell", anchor: new THREE.Vector3(minX + 7, HALF + 6.5, -18) }, { text: "Inside the cell", anchor: new THREE.Vector3(minX + 7, -HALF - 5.5, 0) }];
    for (const [id, node] of this.nodes) {
      const { x, y, z } = laid.places.get(id);
      node.group.position.set(x, y, z);
      this.reached(node);
    }
  }

  /** What follows from how far a unit goes: where its name stands, and where its ring lies: on the membrane it stands in; a junction channel's, on the neighbouring cell's. */
  reached(node) {
    const { position } = node.group, over = node.entity.form.shape === "junction" ? UPPER : 0;
    node.top = position.clone().setY(position.y + node.reach.top + 0.6);
    node.ringAt = position.clone().setY(position.y + over + HALF + 0.2);
  }

  /** The published structures fetched, the first time the units' picture is what is shown, and put on the units that wear one. Settles once that is done. */
  wearShapes() {
    // The units stand in for the species' own proteins until those are in, and put up: not dressed for that moment, only where they could not be read.
    const own = !this.mounted && (this.wanted || firstMode(this.atlas, this.page)) === "own" && ["loading", "ready"].includes(this.own.get(this.page)?.status);
    if (this.dressed || !this.active || this.mounted || own) return Promise.resolve();
    return (this.shaping ??= this.shapes.load().then((got) => {
      this.shaping = null;
      if (this.disposed || this.dressed) return;
      if (!got) return this.onChrome?.();
      this.dressed = true;
      for (const node of this.nodes.values()) {
        const shape = this.shapes.shapeFor(node.entity);
        if (!shape) continue;
        node.group.clear();
        node.reach = shape.reach;
        node.meshes = [this.part(shape.geometry, "structure")];
        node.group.add(...node.meshes);
        this.reached(node);
      }
      this.finery.renew();
      if (this.active && !this.mounted) this.buildLabels();
      this.buildMarks();
      this.refresh();
    }));
  }

  /** A surface of a tone, by itself. */
  surface({ kind, opacity = 1, side = THREE.FrontSide, wears = false }) {
    return matter(kind, { side, vertexColors: wears, ...(opacity < 1 ? { transparent: true, opacity, depthWrite: false } : {}) });
  }

  /** The two surfaces of a tone: lit, and stood back while other units are shown alone. */
  tone(name) {
    if (!this.tones.has(name)) {
      const spec = TONES[name], { opacity = 1, side = THREE.FrontSide, wears = false } = spec, lit = this.surface(spec);
      const dim = new THREE.MeshStandardMaterial({ roughness: 0.9, metalness: 0, transparent: true, opacity: Math.max(0.06, opacity * 0.14), depthWrite: false, side, vertexColors: wears });
      this.tones.set(name, { spec, lit, dim });
      if (this.painted) this.paintTone(this.tones.get(name), this.painted);
    }
    return this.tones.get(name);
  }

  paintTone({ spec, lit, dim }, palette) {
    const colour = new THREE.Color(spec.wears ? 0xffffff : spec.hue === "named" ? palette.bioProtein : palette.atlasGeneric);
    if (spec.shade) colour.lerp(spec.shade > 0 ? WHITE : BLACK, Math.abs(spec.shade));
    painted(lit, colour, palette.dark);
    dim?.color.copy(colour);
    if (spec.wears) lit.userData.rim.uRimColor.value.set(palette.bioProtein).lerp(WHITE, palette.dark ? 0.35 : 0.65);
  }

  /** One surface of a unit, in a tone. */
  part(geometry, tone) {
    const mesh = stands(new THREE.Mesh(geometry, this.tone(tone).lit));
    mesh.userData.tone = tone;
    mesh.renderOrder = 4; // clear parts are drawn after the membranes they stand in
    return mesh;
  }

  /**
   * One unit as the close-up takes it, by itself and whole: its structure where it wears one (fetched now if it is not in), else its
   * schematic. `group` and its surfaces are the asker's to dispose of, its geometries the picture's too; `perNm` is its units in a nanometre; `reach` in nanometres
   * from the middle of its membrane, the lower one's where it crosses two (`other`: the height of the other one's middle, else null).
   */
  async formOfUnit(id, { fine = false } = {}) {
    const node = this.nodes.get(id);
    if (!node) return null;
    const { entity } = node;
    if (this.shapes.of(entity)) await this.shapes.load();
    const shape = this.shapes.shapeFor(entity), made = shape ? null : this.makeUnit(entity), group = made?.group || new THREE.Group();
    if (shape) group.add(this.part(shape.geometry, "structure"));
    for (const mesh of group.children) {
      mesh.geometry.userData.shared = true; // the picture's too: an asker that lets it go lets go of a drawing of it
      if (!mesh.userData.tone) mesh.material = mesh.material.clone();
      else this.paintTone({ spec: TONES[mesh.userData.tone], lit: (mesh.material = this.surface(TONES[mesh.userData.tone])) }, this.stage.palette);
    }
    const { mapping, form, district } = entity;
    return {
      id, name: entity.label, group, fine, perNm: NM, reach: shape?.reach || made.reach, other: form.shape === "junction" ? UPPER / NM : null,
      sits: "in", standing: mapping, basis: "Which membrane it stands in is read from the law's name and documents.", said: this.shapes.words(entity).said,
      family: this.districts.find((item) => item.id === district).units.filter((unit) => unit.id !== id).map((unit) => ({ id: unit.id, name: unit.short || unit.label })),
    };
  }

  /** The published shape of a unit for the close-up of a protein that would make it, where the protein sits; null where the unit wears none, or it cannot be had. */
  async formWorn(unit, side) {
    if (!this.shapes.of(unit) || !(await this.shapes.load())) return null;
    const { group, perNm, reach, other } = await this.formOfUnit(unit.id), { top, bottom, radius } = reach;
    // Through its membrane as the unit stands in it; else as a body stands that is on its membrane, under it, or by itself.
    const up = { in: 0, outside: HALF + 0.2 - bottom, inside: -HALF - 0.2 - top }[side] ?? -(top + bottom) / 2;
    for (const mesh of group.children) mesh.position.y += up * perNm;
    return { group, perNm, reach: { top: top + up, bottom: bottom + up, radius }, other: side === "in" ? other : null, sits: side, said: this.shapes.wornBy(unit) };
  }

  /** A unit as the shelves draw it: { entity, group, meshes, reach, room }, in its published shape where it wears one and that is in, else its schematic. `room` is what it takes either way. */
  unitOnShelf(entity) {
    const made = this.makeUnit(entity), shape = this.shapes.shapeFor(entity), room = this.shapes.roomFor(entity, made.reach);
    if (!shape) return { ...made, room };
    const group = new THREE.Group(), meshes = [this.part(shape.geometry, "structure")];
    group.add(...meshes);
    return { entity, group, meshes, reach: shape.reach, room };
  }

  /** A unit's schematic as a group of its own, not yet placed: { entity, group, meshes, reach }. */
  makeUnit(entity) {
    const { form } = entity, { surfaces, lines, reach } = schematic(form), group = new THREE.Group();
    const meshes = surfaces.map(({ tone, geometry }) => this.part(geometry, form.style === "glass" ? CLEAR[tone] || tone : tone));
    if (meshes.length) group.add(...meshes);
    for (const geometry of lines) {
      const line = new THREE.LineLoop(geometry, this.dashes).computeLineDistances();
      line.userData.unpickable = true;
      group.add(line);
    }
    return { entity, group, meshes, reach };
  }

  // ------------------------------------------------------------ lens interface

  /** The proteins of the species shown, once their file is in; null before, or if it has none. */
  ownData() {
    const state = this.own.get(this.page);
    return state?.status === "ready" ? state.shelves : null;
  }

  /**
   * The shelves of the species shown, laid out for the screen as it is now (a tall screen
   * sees a narrower, deeper stack); null if they are not in.
   */
  ownView() {
    const state = this.own.get(this.page);
    if (state?.status !== "ready") return null;
    const shape = shapeFor(this.stage);
    // Several shelves stand as two staircases side by side on a wide screen, where the page opens
    // on the whole stack as a map to pick a shelf from; and as one staircase on a narrow screen,
    // where it opens on the first shelf (settled on 15 November 2026, by looking at both).
    const columns = state.shelves.several ? columnsFor(this.stage) : 1;
    const opens = state.shelves.several ? opensFor(this.stage) : "stack";
    const key = `${shape}:${columns}:${opens}`;
    if (!state.views.has(key)) {
      const view = new ShelvesView(this, state.shelves, { shape, columns, opens });
      view.setColourBy(this.ownColour || "side", this.ownMark || null);
      view.applyPalette(this.stage.palette);
      state.views.set(key, view);
    }
    return state.views.get(key);
  }

  get bounds() {
    return this.mounted ? this.mounted.bounds : this.board;
  }

  /**
   * The shelves' own key for a key as it was given, or null: a family named without its
   * shelf (in an address, or by a page of another species, where it has the same id) is
   * the family's line with the most members.
   */
  ownKey(id) {
    return (id && this.ownData()?.resolve(id)) || null;
  }

  has(id) {
    return this.nodes.has(id) || Boolean(this.ownKey(id));
  }

  entities() {
    if (this.mounted) return this.mounted.entities();
    return [...this.nodes.values()].map((node) => node.entity);
  }

  sections() {
    if (this.mounted) return this.mounted.sections();
    return this.districts.map((district) => ({ label: district.label, entities: district.units.map((unit) => this.present(unit)) }));
  }

  /** A part the shelves make themselves: one protein, a family, or a gathering of small ones. */
  describe(id) {
    const key = this.ownKey(id);
    const said = key ? this.ownData().describe(key) : null;
    // Coloured by side, the panel's chip for a side takes the side's colour, as the markers and the legend do.
    if (said && this.mounted?.colourBy === "side") for (const chip of said.chips || []) if (/^own-(outside|in|inside)$/.test(chip.swatch || "")) chip.swatch = chip.swatch.replace(/^own-/, "own-side-");
    // While a set is picked out, a family, a part or a gathering says how many of the set it holds, and which.
    const view = this.mounted, set = view?.mark, shelves = view?.shelves;
    const held = said && set && shelves.kind === "families" && shelves.get(key).type !== "p" ? shelves.highlightOf(shelves.get(key), set.name, set.value) : [];
    if (held.length) {
      const mark = shelves.marks[set.name] || {}, total = shelves.highlight.get(set.name).get(set.value).total;
      const names = held.map((protein) => protein.gene || protein.id);
      said.facts = [...(said.facts || []), [set.value === "true" ? mark.label || set.name : `${mark.label || set.name}: ${set.value}`, `${number(held.length)} of the ${number(total)} proteins: ${names.slice(0, 12).join(", ")}${names.length > 12 ? `, and ${number(names.length - 12)} more` : ""}`]];
    }
    return said;
  }

  // ------------------------------------------------------------ the species' own proteins

  /**
   * One species' own proteins: the file is fetched once, from beside the page. Returns the
   * state, whose promise settles when the proteins are in or could not be read; null for a
   * species the scene names no file for.
   */
  ownState(id) {
    let state = this.own.get(id);
    const summary = shelvesOf(this.atlas, id);
    if (state || !summary) return state || null;
    const named = this.list.find((item) => item.id === id) || atlasOf(this.atlas, id);
    state = { status: "loading", error: null, shelves: null, views: new Map() };
    state.promise = loadBeside(summary.file)
      .then((data) => {
        if (data.species !== id) throw new Error(`${summary.file} holds the proteins of ${data.species}`);
        const units = new Map(this.model.inGroup("proteins").map((unit) => [unit.id.replace(/^unit\./, ""), unit.id]));
        state.shelves = new Shelves(data, { label: named?.label, organism: named?.organism, links: this.atlas.shelf_links, units, found: this.atlas.product_found_by });
        // Of a large catalogue, how large each of its proteins is drawn (protein_bodies.js): without it all are one size.
        if (data.bodies) state.shelves.addBodies(data.bodies);
        state.status = "ready";
      })
      .catch((error) => {
        state.status = "failed";
        state.error = error.message;
      });
    this.own.set(id, state);
    return state;
  }

  /** The member files of a large catalogue, fetched when a family is first opened. */
  async loadMembers(shelves, names) {
    const folder = shelvesOf(this.atlas, shelves.id).file.replace(/[^/]*$/, "");
    await Promise.all(names.filter((name) => !shelves.loaded.has(name)).map(async (name) => shelves.addMembers(name, await loadBeside(folder + name))));
  }

  /**
   * Show the units of Cells' law inventory ("units") or the species' own proteins ("own").
   * The own proteins are shown once their file is in; until then, and if it cannot be read,
   * the units are. Returns a promise that settles when the lens shows what it will.
   */
  setMode(mode, { user = false } = {}) {
    const wants = mode === "own" && shelvesOf(this.atlas, this.page) ? "own" : "units";
    if (user) this.wanted = wants;
    // Asked for again after they could not be read: they are fetched again.
    if (user && wants === "own" && this.own.get(this.page)?.status === "failed") this.own.delete(this.page);
    // The species' own proteins are fetched when it is shown here, whichever of the two is drawn:
    // a unit's panel then names the families that hold its products.
    const state = this.ownState(this.page);
    if (!state || state.status === "ready") {
      this.enter(wants);
      return (this.ready = Promise.resolve());
    }
    // Still being fetched, or it failed: the units are shown, and the card says which.
    const page = this.page;
    this.enter("units");
    this.onChrome?.();
    return (this.ready = state.promise.then(() => {
      if (this.page !== page) return; // another species was chosen meanwhile
      if (state.status === "ready" && wants === "own" && (this.wanted || firstMode(this.atlas, page)) === "own") {
        this.enter("own");
        const waiting = this.waitingFinding;
        this.waitingFinding = null;
        if (waiting?.page === page && this.mounted) this.setFinding(waiting.finding);
      } else {
        this.wearShapes();
        this.onChrome?.();
        this.onPanel?.();
      }
    }));
  }

  /** After the species changed: the one of the two that the visitor asked for, or that says most of it. */
  settleMode() {
    return this.setMode(shelvesOf(this.atlas, this.page) ? this.wanted || firstMode(this.atlas, this.page) : "units");
  }

  /** Put the board of units or the shelves in the scene, whichever `mode` says and is there. */
  enter(mode) {
    const next = mode === "own" ? this.ownView() : null;
    const before = this.mounted;
    this.mode = next ? "own" : "units";
    if (next === before) return;
    // What was chosen and filtered belongs to what was shown.
    this.selected = this.hovered = null;
    this.isolate = this.evidence = this.finding = null;
    before?.reset();
    next?.reset();
    this.mounted = next;
    if (this.active) {
      this.stage.scene.remove(before ? before.group : this.root);
      before?.release();
      this.stage.scene.add(next ? next.group : this.root);
      this.stage.rig.limits = this.rigLimits();
      this.stage.rig.setView(this.homeView());
      this.finery.laid();
      this.buildLabels();
      this.refresh();
      this.wearShapes();
    }
    this.onMode?.();
  }

  /** How near and how far the camera may go: far enough to see whatever is drawn whole (several shelves reach far). */
  rigLimits() {
    const bounds = this.bounds;
    const reach = this.mounted ? Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ) : 0;
    return { minDistance: 16, maxDistance: Math.max(900, reach * 4), minPolar: 0.12, maxPolar: 2.5 };
  }

  /** Close the family that is open, if one is. Returns whether one was. */
  back() {
    const view = this.mounted;
    if (view?.opened || view?.wanted) {
      view.close();
      return true;
    }
    // Of several shelves: from the shelf in focus back to the whole stack.
    return Boolean(view?.shelves.several && view.focused !== undefined && view.focusOn(undefined));
  }

  // ------------------------------------------------------------ what colour carries

  /** The choices of "Colour" for a species' own proteins: [value, words]. A mark is "mark:<its name>". */
  colourChoices(shelves) {
    const out = [["side", "Side of its membrane"], ["basis", "How the side is known"]];
    const small = shelves.kind === "proteins" ? shelves.filterable() : [];
    const ordered = small.filter((mark) => ORDERED_MARKS.has(mark.id));
    for (const mark of ordered) out.push([`mark:${mark.id}`, mark.measured ? `${mark.label}, measured` : mark.label]);
    out.push(["law", "Cells' law inventory"]);
    // The other marks of a catalogue of one marker each (what its "Show by" offered): a protein with a value is coloured.
    for (const mark of small.filter((item) => !ORDERED_MARKS.has(item.id))) out.push([`mark:${mark.id}`, mark.label]);
    return out;
  }

  /** Show the species' own proteins coloured by a choice of colourChoices(); the visitor's choice is kept for the next species where it has a meaning there. */
  setOwnColour(choice) {
    const [mode, name] = String(choice || "side").split(":");
    this.ownColour = ["side", "basis", "mark", "law"].includes(mode) ? mode : "side";
    this.ownMark = this.ownColour === "mark" ? name || null : null;
    for (const state of this.own.values()) for (const view of state.views?.values() || []) view.setColourBy(this.ownColour, this.ownMark);
    const view = this.mounted;
    if (view) {
      // What was shown alone belonged to what colour carried.
      view.isolate = view.basis = null;
      if (view.shelves.kind === "proteins") view.mark = null;
      view.paint();
      // The page lets go of what its legend showed alone, too.
      this.stage.renderer.domElement.dispatchEvent(new CustomEvent("cells-isolate", { detail: null, bubbles: true, composed: true }));
    }
    this.onChrome?.();
  }

  /** The legend's first block for what colour carries now: its title, the choice at its head, and the values with their counts. */
  colourLegend(shelves, view, near, words, basis) {
    const several = shelves.several, families = shelves.kind === "families";
    const by = view.colourBy;
    const choices = this.colourChoices(shelves);
    const active = by === "mark" ? `mark:${view.markName}` : by;
    const colour = { options: choices, active: choices.some(([id]) => id === active) ? active : "side" };
    // The sides: with one shelf, its own words; of several, those of the shelf in focus, or, for the whole stack, the
    // words that hold on every shelf (each shelf names what lies on each side of its membrane).
    const generic = { outside: ["Beyond its membrane", "Beyond the membrane of its shelf: each shelf names what lies there"], in: ["In its membrane", "Spans the membrane of its shelf"], inside: ["Enclosed by its membrane", "Enclosed by the membrane of its shelf: each shelf names what lies there"], "not known": ["Side not known", "No source states the side and nothing predicts it: set apart, hollow, not placed by guess"] };
    const sideItem = (side, count) => {
      const [label, description] = several && !near ? generic[side] : [words[side].short, words[side].long];
      return { id: side, label, description, count, swatch: by === "side" && side !== "not known" ? `own-side-${side}` : words[side].swatch };
    };
    const sideItems = () => {
      if (!several) return SIDES.map((side) => sideItem(side, shelves.counts[side]));
      const counts = near ? near.counts : shelves.counts;
      return SIDES.filter((side) => counts[side] || view.isolate === side).map((side) => sideItem(side, counts[side]));
    };
    const sideTitle = !several ? "Side of the membrane" : near ? (near.id === null ? "No place known" : `${near.label}: sides`) : "Side of its membrane";
    if (by === "basis") {
      const items = [...BASES.filter((id) => id !== "none"), "none"].filter((id) => basis[id]).map((id, index) => ({ id, label: shelves.basisWords(id).label, description: shelves.basisWords(id).sentence, count: basis[id], swatch: id === "none" ? "own-unknown" : `own-basis-${["stated", "predicted", "by function"].indexOf(id) + 1}` }));
      return { title: "How the side is known", items, colour, note: families ? { text: "A family's cluster carries no basis and stays grey: open it to see each member's." } : null };
    }
    if (by === "mark") {
      const mark = shelves.filterable().find((item) => item.id === view.markName);
      if (mark) {
        const ordered = ORDERED_MARKS.has(mark.id);
        const values = Array.isArray(shelves.marks[mark.id]?.values) ? shelves.marks[mark.id].values.map(String) : [];
        const items = mark.items.map((item) => ({ id: item.id, label: item.label, description: mark.note || "", count: item.count, swatch: ordered ? `own-mark-${Math.min(3, values.indexOf(item.id) + 1) || 1}` : item.id === "false" || item.id === "" ? "own-plain" : "own-mark-1" }));
        return { title: mark.measured ? `${mark.label}, measured` : mark.label, items, colour, note: ordered ? null : { text: "A protein that carries a value of this mark takes its colour; the others stay grey." } };
      }
    }
    return { title: sideTitle, items: sideItems(), colour, note: by === "law" ? { swatch: "map-assigned", text: "One hue for a protein or family that makes a unit of Cells' law inventory; every other is grey." } : null };
  }

  // ------------------------------------------------------------ the trail, Escape, the search and the map

  /**
   * Where the visitor is among the species' own proteins, as the trail says it: the species, the shelf in focus,
   * a side shown alone, the family open (or on its way), the protein chosen. Each { id, label, title, side }.
   */
  trailLevels() {
    const view = this.mounted;
    if (!view) return [];
    const shelves = view.shelves;
    const out = [{ id: "species", label: `${shelves.label} · ${number(shelves.total)}`, title: shelves.several ? "The whole stack" : "All its proteins" }];
    if (shelves.several && view.focused !== undefined) {
      const entry = shelves.byShelf.find((item) => item.id === view.focused);
      out.push({ id: "shelf", label: entry?.label ?? "No place known", title: "This shelf, with nothing open" });
    }
    if (view.isolate) {
      const words = shelves.sideWords(shelves.several ? (view.focused ?? null) : undefined)[view.isolate];
      out.push({ id: "side", label: words?.short || view.isolate, title: "Only this side", side: view.isolate });
    }
    const item = view.opened || view.wanted;
    if (item) {
      const label = item.type === "l" ? plural(item.count, "family of one", "families of one") : item.label;
      out.push({ id: "family", label: view.opened ? `${label} · ${number(item.count)}` : `Opening ${label}…`, title: view.opened ? "The open family" : "Its proteins are being fetched", side: item.side, opening: !view.opened });
    }
    const chosen = view.selected ? shelves.get(view.selected) : null;
    if (chosen?.type === "p") out.push({ id: "protein", label: chosen.gene && chosen.gene !== chosen.label ? `${chosen.gene} · ${chosen.label}` : chosen.label, title: "The protein chosen", side: chosen.side });
    return out;
  }

  /** Go back to a level of the trail: what is deeper is let go of. Returns whether anything changed. */
  goTo(level) {
    const view = this.mounted;
    if (!view) return false;
    const levels = this.trailLevels(), at = levels.findIndex((item) => item.id === level);
    if (at < 0 || at === levels.length - 1) return false;
    const select = (key) => this.choose(key);
    if (level === "family") {
      select(view.opened?.key || null);
      return true;
    }
    // Every level above the family: nothing chosen, and nothing open.
    if (view.selected) select(null);
    if (view.opened || view.wanted) view.close({ quiet: level === "species" });
    if (level === "side") return true;
    view.isolate = null;
    if (level === "species") {
      if (view.shelves.several && view.focused !== undefined) view.focusOn(undefined);
      else this.stage.rig.flyTo(this.homeView(), 700);
    }
    this.refresh();
    this.onChrome?.();
    return true;
  }

  /** Choose a part through the page, as a press would: the page's panel, list and address follow. */
  choose(key, options = {}) {
    this.stage.renderer.domElement.dispatchEvent(new CustomEvent("cells-select", { detail: { id: key, ...options }, bubbles: true, composed: true }));
  }

  /** Escape in the atlas: one level of the trail back. Returns whether there was one. */
  escape() {
    if (!this.active || !this.mounted) return false;
    if (this.mounted.goUp()) return true; // from a district up to its shelf, which the trail does not tell apart
    const levels = this.trailLevels();
    return levels.length > 1 && this.goTo(levels[levels.length - 2].id);
  }

  /** The names of a large catalogue's proteins, fetched once from beside its members' files (schema/SPECIES_PROTEINS.md). */
  async loadNames(shelves) {
    if (shelves.kind !== "families" || shelves.names) return true;
    shelves.namesLoading ??= loadBeside(shelvesOf(this.atlas, shelves.id).file.replace(/[^/]*$/, "") + NAMES_FILE)
      .then((file) => (shelves.addNames(file), true))
      .catch((error) => ((shelves.namesError = error.message), false));
    return shelves.namesLoading;
  }

  /** What the search in view finds for a query, with the names fetched first where a large catalogue has them. */
  async searchOwn(query) {
    const shelves = this.mounted?.shelves;
    if (!shelves) return null;
    if (String(query || "").trim().length >= 2) await this.loadNames(shelves);
    if (this.mounted?.shelves !== shelves) return null;
    return shelves.search(query);
  }

  /** A protein named by its key (an address: `select=own:human:p:P10147`) whose family is not open is known once its family's members are in: the page's choice waits for them. */
  waitsFor(id) {
    const shelves = this.ownData(), named = parseKey(id);
    if (shelves?.kind !== "families" || named?.type !== "p" || named.species !== shelves.id || shelves.resolve(id)) return null;
    return this.loadNames(shelves).then(async () => {
      const name = shelves.names?.find((one) => one.id === named.id), line = name && shelves.lineOfName(name);
      if (!line) return;
      await this.loadMembers(shelves, shelves.filesOf(line));
      shelves.membersOf(line);
    }).catch((error) => console.warn(`no protein by ${id}`, error));
  }

  /** Choose what the search found: a protein (its family's members are fetched first, then it opens with the protein chosen), a family's line, or a shelf. */
  async reveal(found) {
    const view = this.mounted, shelves = view?.shelves;
    if (!shelves) return;
    let key = found.key || null;
    if (!key && found.line) {
      // A member of a family not yet open: its line's members are fetched, and the protein is then known by its key.
      const line = found.line;
      await this.loadMembers(shelves, shelves.filesOf(line));
      shelves.membersOf(line);
      key = keyOf(shelves.id, "p", found.id);
    }
    if (key && this.mounted?.shelves === shelves) this.choose(key, { fly: true });
  }

  /** The map of the stack: every shelf with its sides, the one in focus, and the one a family is open on. */
  stackMap() {
    const view = this.mounted, shelves = view.shelves;
    const active = view.focused === undefined ? WHOLE : view.focused ?? NO_SHELF;
    const open = view.opened ? view.opened.shelf ?? NO_SHELF : null;
    return {
      active,
      rows: [
        { id: WHOLE, label: "The whole stack", count: shelves.total, counts: null },
        ...shelves.byShelf.map((entry) => ({ id: entry.id ?? NO_SHELF, label: entry.label ?? "No place known", count: entry.proteins, counts: entry.counts, open: open === (entry.id ?? NO_SHELF) })),
      ],
      most: Math.max(...shelves.byShelf.map((entry) => entry.proteins)),
      whole: shelves.counts,
    };
  }

  /** A press on the map: a shelf comes into focus, or the whole stack. */
  showShelf(id) {
    const view = this.mounted;
    if (!view?.shelves.several) return;
    this.choose(null);
    view.focusOn(id === WHOLE ? undefined : id === NO_SHELF ? null : id);
  }

  /**
   * The keys that move between the shelves of a species with several, when the picture has
   * the keyboard: Page Down to the next shelf, Page Up to the one before, Home to the whole
   * stack; and on every species' own proteins ] and [ go along the shelf, from one district to the next. (Escape closes what is open, then leaves the shelf: see back().)
   */
  onKey(event) {
    const view = this.mounted;
    if (!this.active || !view || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === "]" || event.key === "[") view.goAlong(event.key === "]" ? 1 : -1);
    else if (!view.shelves.several) return;
    else if (event.key === "PageDown") view.stepShelf(1);
    else if (event.key === "PageUp") view.stepShelf(-1);
    else if (event.key === "Home") view.focusOn(undefined);
    else return;
    event.preventDefault();
  }

  /**
   * Nothing is chosen any more. If what was let go is the open family itself, or nothing was
   * held, the family closes; letting go of one of its proteins leaves it open.
   */
  letGo(held) {
    const view = this.mounted;
    if (!view?.opened) return;
    const item = held ? view.shelves.get(view.shelves.resolve(held) || held) : null; // a key given without its shelf is the family's largest line
    if (!held || item === view.opened || item?.within === view.opened) view.close();
  }

  /** The mark whose values the legend's last block lists. */
  markShown(shelves) {
    const marks = shelves.filterable();
    // A catalogue in families picks out a set only once it is asked for ("show by"): until then the legend's last block is the shelves', or none.
    if (shelves.kind === "families") return marks.find((mark) => mark.id === this.markName) || null;
    return marks.find((mark) => mark.id === this.markName) || marks.find((mark) => mark.id === "essential") || marks[0] || null;
  }

  setMark(name) {
    // A catalogue of one marker each shows a mark by the legend's "Colour" (its "Show by" folded into it).
    // A mark let go of (a door to a shelf asks it) lets go of a value shown alone and keeps the colour chosen.
    if (this.mounted?.shelves.kind === "proteins") {
      this.markName = name;
      this.pickedIds = null;
      if (name) this.setOwnColour(`mark:${name}`);
      else if (this.mounted.mark || this.mounted.basis || this.mounted.isolate) this.stage.renderer.domElement.dispatchEvent(new CustomEvent("cells-isolate", { detail: null, bubbles: true, composed: true }));
      return;
    }
    this.markName = name;
    this.pickedIds = null;
    if (this.mounted) this.mounted.mark = null;
    // A set with one value (the proteins of chemotaxis) is picked out as soon as it is chosen.
    const chosen = this.mounted ? this.markShown(this.mounted.shelves) : null;
    if (chosen?.set && chosen.items.length === 1) this.mounted.mark = { name: chosen.id, value: chosen.items[0].id };
    this.refresh();
    this.onChrome?.();
  }

  /**
   * A part as the page shows it for the species: a unit with the species' side of the atlas,
   * what is drawn for it and, once the species' own proteins are in, where its products stand among them.
   */
  asShown(entity) {
    let shown = inSpecies(entity, this.atlas, this.page);
    if (this.nodes.has(entity?.id)) {
      const { said, lines, ...head } = this.shapes.words(entity), sections = shown.sections || [], after = sections.findIndex((section) => section.key === "laws") + 1;
      shown = { ...shown, sections: [...sections.slice(0, after), { key: "shape", title: "What is drawn", count: false, items: [{ ...head, lines: [said, ...lines] }] }, ...sections.slice(after)] };
    }
    const shelves = entity?.kind === "unit" ? this.ownData() : null;
    const holders = shelves ? shelves.holdersOf(entity.id.replace(/^unit\./, "")) : [];
    if (!holders.length) return shown;
    const items = holders.slice(0, 60).map((item) => ({ id: item.key, label: item.type === "p" ? item.label : `${item.label} · ${number(item.count)}`, swatch: "map-assigned" }));
    const title = shelves.kind === "families" ? `Among ${shelves.label}'s own proteins: the families` : `Among ${shelves.label}'s own proteins`;
    return { ...shown, opens: [{ title, items, more: holders.length - items.length, count: holders.length }] };
  }

  /** A unit as the atlas shown has it (see inSpecies). */
  present(entity) {
    return inSpecies(entity, this.atlas, this.shown);
  }

  /** The switch between species: the page's own, the same control as in the cell view. */
  speciesChoice() {
    // A scene that names no species offers its atlases, once it holds more than one.
    const offered = this.list.length ? this.list : this.atlas.atlases || [];
    return offered.length > 1 ? { options: offered.map((item) => [item.id, item.label, item.organism]), active: this.page } : null;
  }

  /**
   * What the card says of the two things the atlas can show for the species: the switch
   * between them where the species has proteins of its own, and one line where they are
   * being fetched, could not be read, or are not made yet.
   */
  ownChoice() {
    const summary = shelvesOf(this.atlas, this.page);
    const label = this.mounted?.shelves.label || (this.list.find((item) => item.id === this.page) || atlasOf(this.atlas, this.page))?.label || "This species";
    if (!summary) {
      // Said only in a scene that has such proteins for some species: an older scene knows none.
      return { modes: null, notice: this.atlas.shelves?.length ? `${label}'s own catalogue of proteins is not made yet: the atlas shows the units of Cells' law inventory.` : null };
    }
    const state = this.own.get(this.page);
    const modes = { label: "What the atlas shows", options: [["units", `Cells' ${number(this.atlas.counts.units)} units`], ["own", `Its ${number(summary.proteins)} proteins`]], active: this.mode };
    let notice = null;
    if (!this.mounted && state?.status === "loading" && (this.wanted || firstMode(this.atlas, this.page)) === "own") notice = `Fetching ${label}'s own proteins…`;
    else if (state?.status === "failed") notice = `${label}'s own proteins could not be loaded (${state.error}). The atlas shows the units of Cells' law inventory.`;
    return { modes, notice };
  }

  /** What the page says while the species' own proteins are shown: the card, the legend, the caveat. */
  ownChrome() {
    const view = this.mounted, shelves = view.shelves, data = shelves.data;
    const families = shelves.kind === "families", several = shelves.several;
    // Of several shelves the legend's first block counts the sides of the shelf in focus, in
    // that shelf's own words. Of the whole stack it lists none: a side means something else on
    // each shelf, and the legend then lists the shelves themselves (its third block).
    const near = several && view.focused !== undefined ? shelves.byShelf.find((entry) => entry.id === view.focused) || null : null;
    const words = shelves.sideWords(near ? near.id : undefined);
    const total = shelves.total, basis = shelves.byBasis();
    // What holds a protein listed with a unit of Cells' law inventory. With one shelf, its
    // families (or its proteins). With several: the families that do on any shelf, the
    // gatherings of families of one and the groups of "no family" that do, and the markers
    // that are lit for them (Shelves.lawHolders).
    const withUnit = (families ? shelves.families : shelves.proteins).filter((item) => item.units.length).length;
    const holders = families && several ? shelves.lawHolders() : null;
    const lawFamilies = holders ? holders.families : withUnit, lawLone = holders ? holders.lone : 0, lawParts = holders ? holders.parts : 0;
    const lawMarkers = holders ? holders.markers : withUnit;
    const unknown = shelves.counts["not known"], picture = shelves.pictureWords(withUnit);
    const soft = basis.predicted + basis["by function"];
    const counted = !families || Boolean(data.by_basis); // a large catalogue counts its sides by basis in the file, or not at all
    const some = (count, all) => (count === all ? (all === 1 ? "its one" : `all ${number(all)}`) : `${number(count)} of the ${number(all)}`);
    // The legend's first block names what colour carries (docs/ATLAS_LOOK.md, decided 16 November 2026), with the
    // choice at its head: the side of each protein's own membrane, how that side is known, a mark the species
    // states (a small catalogue's "Show by" folded into it), or Cells' law inventory. A press on a value shows it alone.
    const legend = this.colourLegend(shelves, view, near, words, basis);
    // The second: what holds a unit of the law inventory (in families), or how the side is known (one marker each; not
    // while colour itself is that).
    const filter = families
      ? withUnit
        ? { title: "Cells' law inventory", unit: several ? "places" : "families", items: [{ id: "units", label: "Holds parts of a unit of the law inventory", title: "Families that hold proteins listed with a unit of the law inventory: candidates for its unit, or parts that go with it. No other is listed with a unit of the inventory.", count: lawMarkers }], active: view.units ? "units" : null }
        : null
      : view.colourBy === "basis"
        ? null
        : {
            title: "How the side is known",
            unit: "proteins",
            items: BASES.filter((id) => basis[id]).map((id) => ({ id, label: shelves.basisWords(id).label, title: shelves.basisWords(id).sentence, count: basis[id] })),
            active: view.basis,
          };
    // The third: of a catalogue in families, the values of a set its file lists (E. coli's chemotaxis proteins,
    // its assemblies), chosen by "Show by". The shelves themselves are in the map of the stack (src/ui/atlas_nav.js).
    const marks = families ? shelves.filterable() : [];
    const mark = families ? this.markShown(shelves) : null;
    const findings = mark
      ? {
          title: mark.measured ? `${mark.label}, measured` : mark.label,
          unit: "proteins",
          items: mark.items.map((item) => ({ id: item.id, label: item.label, count: item.count, title: mark.note || "" })),
          active: view.mark?.name === mark.id ? view.mark.value : null,
        }
      : null;
    // The shelf's own name, as the file gives it, and what its sides cover where the file says more than their names.
    // Whether the one shelf says more of its sides than their names.
    const fuller = !several && shelves.shelf.outside !== words.outside.short;
    const shelf = several
      ? `The shelves, one for each membrane the data tells apart: ${shelves.shelves.map((item) => item.label).join("; ")}.`
      : `The shelf: ${shelves.shelf.label}.` + (fuller ? ` ${shelves.shelf.outside}. ${shelves.shelf.inside}.` : "");
    const law = withUnit
      ? families
        ? several
          ? `${[plural(lawFamilies, "family", "families"), lawLone ? `${plural(lawLone, "gathering")} of families of one` : "", lawParts ? `${plural(lawParts, "group")} of proteins with no family` : ""].filter(Boolean).join(", ").replace(/, ([^,]*)$/, " and $1")} hold proteins listed with units of Cells' law inventory. No other protein here is listed with one.`
          : `${number(withUnit)} families hold proteins listed with units of Cells' law inventory: one that makes a unit has its shape in the middle, in a blue ring; one that only goes with it is drawn plain. No other protein here is listed with one.`
        : `${number(withUnit)} of them are drawn as a unit of Cells' law inventory, in a blue ring. Every other is a plain body: it is listed with no unit of the inventory.`
      : "None of these proteins is listed with a unit of Cells' law inventory: every one is a plain body.";
    const sides =
      [
        basis.stated ? `${number(basis.stated)} stated by a curated entry or a paper` : "",
        basis.predicted ? `${number(basis.predicted)} predicted from the sequence` : "",
        basis["by function"] ? `${number(basis["by function"])} taken from what the protein does` : "",
      ]
        .filter(Boolean)
        .join(", ") || "none known";
    const apart = unknown ? ` ${number(unknown)} have no known side: they are set apart, not placed by guess.` : "";
    const notes = Object.entries({ stated: "Stated", predicted: "Predicted", "by function": "By function", none: "Not known" })
      .filter(([id]) => shelves.notes[id])
      .map(([id, label]) => `${label}: ${shelves.notes[id]}`);
    const made = [
      shelf,
      `Sides: ${sides}.${apart}`,
      picture.made,
      data.from ? `The catalogue: ${data.from}` : null,
      ...notes,
      // Of several shelves the card itself is kept short, beside the legend's list of shelves: what it leaves out is said here.
      several && families ? `A family has a cluster on each shelf that holds members of it, and stands there where most of those members sit, each body in the colour of its own side. Every line of a family of five or more opens on its own; smaller families are gathered by district and side. "${shelves.noFamily.label}" holds the ${number(shelves.noFamily.count)} proteins that have none, by what else they share.` : null,
      several && families && shelves.loneAll.count ? `Families of one: ${number(shelves.loneAll.count)} families have a single member in this catalogue. Their proteins stand together, by shelf, district and side, in fields that open straight to them; each names its family.` : null,
      data.family_from ? `Families: ${data.family_from}` : null,
      data.no_family?.parts_from ? `No family: ${data.no_family.parts_from}` : null,
      data.groups_from ? `Districts: ${data.groups_from}` : null,
    ].filter(Boolean);
    const opened = view.opened, inferred = soft ? `${soft >= total / 2 ? "Most sides" : `${number(soft)} sides`} are predicted or inferred, not measured.` : "";
    return {
      caveat: view.status
        ? null
        : families
        ? `${picture.each} ${shelves.predicted ? "Sides are predictions on predicted proteins." : counted ? inferred : "Each protein's panel says how its side is known."} ${fuller ? `The shelf: ${lower(shelves.shelf.label)}. ` : ""}${picture.unit}`
        : `${picture.each} ${inferred} ${fuller ? `The shelf: ${lower(shelves.shelf.label)}. ` : ""}${picture.unit}`,
      status: view.status || null,
      stamp: `${shelves.label} proteins${data.made ? ` of ${day(data.made)}` : ""} · ${number(total)}`,
      legend,
      filter,
      findings,
      // The trail, the search and the map of the stack (src/ui/atlas_nav.js).
      nav: { trail: this.trailLevels(), species: shelves.id, several, map: several ? this.stackMap() : null, finding: families ? "Gene, protein or family" : "Gene or protein" },
      card: {
        heading: `${shelves.label} proteins`,
        organism: shelves.organism,
        species: this.speciesChoice(),
        ...this.ownChoice(),
        // A family that could not be opened is said on the card too; what is being fetched, under the picture only.
        notice: view.failed ? view.status : null,
        // Of several shelves: the families that open (those with a line), beside the families in all, with those of one member.
        stats: families
          ? several
            ? [[number(total), shelves.predicted ? "proteins, all predicted" : "proteins"], [number(shelves.familyCount), "families that open"], [number(shelves.familiesInAll), "families in all"]]
            : [[number(total), shelves.predicted ? "proteins, all predicted" : "proteins"], [number(shelves.familyCount), "families that open"], [number(shelves.noFamily.count), "with no family"]]
          : [[number(total), "proteins"], [number(shelves.counts.in + shelves.counts.outside), several ? "in a membrane or beyond one" : "in or on the membrane"], [number(withUnit), "with a unit of the law inventory"]],
        open: opened ? { label: opened.label, count: `${number(opened.count)} ${opened.count === 1 ? "protein" : "proteins"}`, id: opened.key } : null,
        text: picture.card,
        check: families
          ? several
            ? law
            : `${law} ${shelves.predicted ? "Every protein here is itself predicted, and so is its side: a prediction on a predicted protein, not a measurement." : soft ? `The side of ${some(soft, total)} is predicted or taken from what the protein does, not measured.` : ""} A family stands where most of its members sit.${apart}`
          : `${law} ${soft ? `The side of ${some(soft, total)} is predicted or taken from what the protein does, not measured.` : ""}${apart}`,
        // In families the first choice is the plain view (the shelves, or the families); each other picks out a set.
        // A catalogue of one marker each shows its marks by the legend's "Colour" instead.
        marks: families && marks.length ? { label: "Show by", options: [["", several ? "Shelves" : "Families"], ...marks.map((item) => [item.id, item.label])], active: mark ? mark.id : "" } : null,
        method: made,
        sources: [...shelves.sources, ...this.shapeSources()].map((source) => {
          const kind = licenceClass(source);
          return { ...source, tag: LICENCE_TAG[kind] || null, tag_title: LICENCE_NOTE[kind] || "" };
        }),
        notCopied: null,
      },
    };
  }

  /** What the units' published shapes were worked out from, for shelves with a unit that wears one: beside the species' own sources, and none named twice. */
  shapeSources() {
    const { shelves } = this.mounted, items = shelves.kind === "families" ? [...shelves.families, ...shelves.parts] : shelves.proteins;
    this.mounted.wears ??= items.some((item) => ((unit) => unit && this.shapes.of(unit))(this.mounted.unitOf(item)));
    if (!this.mounted.wears) return [];
    return this.atlas.sources.filter(({ name }) => SHAPES_FROM[name] && !shelves.sources.some((source) => source.name === name)).map((source) => ({ ...source, holds: SHAPES_FROM[source.name] }));
  }

  chrome() {
    if (this.mounted) return this.ownChrome();
    const { atlas } = this;
    const { stamp, counts } = atlas;
    const lost = stamp.found.missing || 0;
    const choice = this.speciesChoice();
    const own = this.ownChoice();
    // A species without a file of its own in the atlas: the units are shown as the inventory has them, and the card says so.
    const lacking = this.page !== this.shown ? this.list.find((item) => item.id === this.page) : null;
    const reference = (atlas.atlases || []).find((item) => item.reference) || null; // the inventory's own side
    // The mapping and the evidence describe the engine's laws: they are the same in every atlas.
    const legend = {
      title: "Mapping",
      items: atlas.mappings.map((item) => ({ id: item.id, label: item.label, description: item.description, count: item.count, swatch: `map-${item.id}` })),
    };
    const filter = {
      title: "Evidence for a law",
      unit: "records",
      items: atlas.evidence.filter((item) => item.count).map((item) => ({ id: item.id, label: item.label, title: item.description, count: item.count })),
      active: this.evidence,
    };
    if (this.species) {
      // Another species: its own counts, sources and findings, beside the engine's unchanged legend.
      const said = speciesWords(atlas, this.species);
      if (this.shapes.failed) said.caveat = said.caveat.replace(SHAPES_SAID, NO_SHAPES);
      return { ...said, legend, filter, findings: { ...said.findings, active: this.finding }, card: { ...said.card, species: choice, ...own } };
    }
    return {
      caveat: this.shapes.failed ? NO_SHAPES : atlas.caveat,
      stamp: `Inventory of ${day(stamp.created)} · engine ${stamp.read_at}`,
      legend,
      filter,
      card: {
        heading: "The units of Cells' law inventory",
        species: choice,
        ...own,
        stats: [[counts.units, "functional units"], [counts.laws, "laws"], [counts.genes, "candidate genes"]],
        organism: lacking ? lacking.organism : undefined,
        text: `${lacking ? `${lacking.label} has no protein atlas yet. The units are shown as the inventory has them, with its own candidate products${reference ? ` (${reference.label})` : ""}. ` : ""}${atlas.summary} The inventory was made on ${day(stamp.created)}, at engine ${stamp.read_at}.`,
        check:
          `${lost ? `${lost} of its ${stamp.records} law records are no longer found` : `All ${stamp.records} of its law records are still found`} at main ${stamp.checked_at}.` +
          (stamp.gained?.added ? ` The engine has gained ${stamp.gained.added} identifiers since, most under ${stamp.gained.where[0][0]}. ${gainedNote(stamp.gained)}` : ""),
        sources: atlas.sources.map((source) => ({ ...source, holds: [source.holds, SHAPES_FROM[source.name]].filter(Boolean).join("; ") })),
        notCopied: atlas.not_copied,
      },
    };
  }

  get pickRoots() {
    return [this.mounted ? this.mounted.group : this.root];
  }

  activate() {
    const { stage } = this;
    // Which of the two is shown for this species; its own proteins are fetched only now, when the view is.
    this.settleMode();
    this.active = true;
    stage.scene.add(this.mounted ? this.mounted.group : this.root);
    stage.rig.limits = this.rigLimits();
    this.finery.enter();
    stage.rig.setView(this.homeView());
    this.buildLabels();
    this.refresh();
    queueMicrotask(() => this.wearShapes()); // once the page's address has said which of the two is shown: beside the shelves no unit's shape is fetched
    // The picture's own keys, while this view is shown.
    this.keys ??= (event) => this.onKey(event);
    stage.renderer.domElement.addEventListener("keydown", this.keys);
  }

  deactivate() {
    this.active = false;
    if (this.keys) this.stage.renderer.domElement.removeEventListener("keydown", this.keys);
    this.mounted?.reset(); // an open family closes with the view
    this.stage.scene.remove(this.mounted ? this.mounted.group : this.root);
    this.mounted?.release();
    this.finery.leave();
    this.stage.applyPalette(); // back to the stage's own lighting
    this.labels.clear();
  }

  homeView() {
    if (this.mounted) return this.mounted.home();
    // The whole picture from the front and a little above, in what the page's own furniture leaves of the window: on a narrow one the
    // card is closed, and only its button stands above.
    const { stage } = this, { fov, aspect } = stage.camera, free = isPhone(stage.width) ? { left: 0.02, right: 0.02, top: 124 / stage.height, bottom: 96 / stage.height } : freeOf(stage, { trail: false });
    const across = 1 - free.left - free.right, tall = 1 - free.top - free.bottom;
    const view = fitView(new THREE.Box3().setFromPoints(this.corners), { fov, aspect: (aspect * across) / tall, azimuth: 0.1, polar: 1.2, margin: 0, points: this.corners });
    // Drawn into a part of the window: the camera stands so much farther out, and looks so much to one side.
    const distance = view.distance / tall, high = 2 * distance * Math.tan((fov * Math.PI) / 360), aside = ((free.left - free.right) / 2) * high * aspect, up = ((free.top - free.bottom) / 2) * high;
    const { azimuth, polar } = view;
    view.target.add(new THREE.Vector3(Math.cos(azimuth), 0, -Math.sin(azimuth)).multiplyScalar(-aside));
    view.target.add(new THREE.Vector3(-Math.cos(polar) * Math.sin(azimuth), Math.sin(polar), -Math.cos(polar) * Math.cos(azimuth)).multiplyScalar(up));
    return { ...view, distance };
  }

  buildLabels() {
    const labels = this.labels;
    labels.clear();
    labels.calloutFrame = null;
    if (this.mounted) return this.mounted.buildLabels(labels);
    for (const { text, anchor } of this.tags) labels.add({ text, anchor, priority: 500, kind: "layer label-district", lift: -8 });
    for (const side of this.sides) labels.add({ text: side.text, anchor: side.anchor, priority: 400, kind: "note", lift: 0 });
    for (const node of this.nodes.values()) {
      // Where the species shown differs, the name carries the same sign as the ring beside the unit.
      const sign = this.present(node.entity).sign;
      node.label = labels.add({ id: node.entity.id, text: node.entity.short || node.entity.label, anchor: node.top, priority: sign ? 26 : 20, kind: "part label-unit", lift: 6, swatch: sign?.swatch });
    }
  }

  /** Show one species' atlas. The units, their forms and the engine's laws stay as they are. */
  setAtlas(id) {
    const atlas = atlasOf(this.atlas, id) || atlasOf(this.atlas, defaultAtlas(this.atlas));
    const species = atlas && !atlas.reference ? atlas : null;
    this.shown = atlas?.id ?? null;
    // The species the page shows, also where it has no atlas of its own (the inventory's is then shown).
    const page = this.list.some((item) => item.id === id) || atlasOf(this.atlas, id) || shelvesOf(this.atlas,id) ? id : this.shown;
    const moved = page !== this.page;
    this.page = page;
    if (species !== this.species) {
      this.species = species;
      this.finding = null;
      this.buildMarks();
      if (this.active && !this.mounted) {
        this.buildLabels();
        this.refresh();
      }
    } else if (moved) this.onChrome?.();
    // The units or the species' own proteins: settled now if the view is shown, else when it next is.
    if (moved && this.active) this.settleMode();
  }

  /**
   * A flat ring on the membrane beside each unit where the species shown differs from the
   * inventory's candidates: unbroken for another protein family, broken for nothing found.
   * The ring lies in the scene, outside the unit's own group, so the unit's form (which
   * says what the engine's law names) is left alone. The inventory's own atlas has none.
   */
  buildMarks() {
    for (const mark of this.marks) this.root.remove(mark.mesh);
    this.marks = [];
    this.quiet = quietAtlas(this.atlas, this.species);
    if (!this.species) return;
    const words = new Map((this.atlas.findings || []).map((word) => [word.id, word]));
    for (const node of this.nodes.values()) {
      const kind = words.get(node.entity.species?.[this.species.id]?.finding)?.mark;
      node.faint = this.quiet && Boolean(kind); // a quiet atlas draws the unit faint, and no ring
      if (!kind || this.quiet) continue;
      // Inside the ring of the unit in focus, and clear of the neighbouring units.
      const radius = Math.min(node.reach.radius, 6) + 0.7;
      const mesh = new THREE.Mesh(findingMark(kind, radius), this.markMaterial);
      mesh.position.copy(node.ringAt);
      mesh.position.y -= 0.06;
      mesh.renderOrder = 3;
      mesh.userData.pick = node.entity.id; // a click on the ring picks its unit
      this.root.add(mesh);
      mesh.updateMatrixWorld(); // so it can be picked at once, before the next frame is drawn
      this.marks.push({ mesh, node });
    }
  }

  /** What is in focus: a unit of the board, or a protein or a family of the shelves. Choosing either shows where it stands. */
  setSelection(id) {
    const own = id && !this.nodes.has(id) ? this.ownKey(id) : null;
    if (own) {
      if (!this.mounted) this.enter("own");
      this.mounted?.setSelection(own);
      return;
    }
    if (id && this.nodes.has(id) && this.mounted) this.enter("units");
    this.mounted?.setSelection(null);
    this.selected = id && this.nodes.has(id) ? id : null;
    this.refresh();
    if (this.selected) this.closeUp?.(this.selected);
  }

  /** A press on the picture, handed here before it is a choice: a district's name on the shelves is a place to go down to. */
  openOnMap(id) {
    return this.mounted?.openOnMap?.(id) || false;
  }

  setHover(id) {
    if (this.mounted) return this.mounted.setHover(id);
    const next = id && this.nodes.has(id) ? id : null;
    if (next === this.hovered) return;
    this.hovered = next;
    this.refresh();
  }

  /** Show only the units of one mapping (the legend's first block). */
  setIsolate(mapping) {
    // On the shelves the legend's first block lists what colour carries: the sides of the membrane, how a side is
    // known, or the values of a mark; a press shows those proteins alone.
    const view = this.mounted;
    if (view && view.colourBy === "basis") {
      view.basis = BASES.includes(mapping) ? mapping : null;
      view.isolate = null;
    } else if (view && view.colourBy === "mark" && view.shelves.kind === "proteins") {
      view.mark = mapping !== null && mapping !== undefined ? { name: view.markName, value: String(mapping) } : null;
      view.isolate = null;
    } else if (view) view.isolate = SIDES.includes(mapping) ? mapping : null;
    else this.isolate = mapping || null;
    this.refresh();
    if (view) this.onChrome?.(); // the trail names a side shown alone
  }

  /** Show only the units with a law resting on one kind of evidence (the legend's second block). */
  setTogether(evidence) {
    const view = this.mounted;
    if (view) {
      // On the shelves: how a side is known, or (of families) those holding a unit of the law inventory.
      view.units = evidence === "units";
      view.basis = BASES.includes(evidence) ? evidence : null;
    } else this.evidence = evidence || null;
    this.refresh();
    this.onChrome?.();
  }

  /**
   * Of the set picked out, only some proteins: those a door names (the proteins of one part of
   * a machine, schema/MACHINES.md). The legend's choice of the set stays; choosing again in it
   * picks out the whole set. Returns how many of them the species' own proteins hold.
   */
  pickIds(ids) {
    const view = this.mounted, wanted = ids?.length ? new Set(ids.map(String)) : null;
    this.pickedIds = wanted;
    if (view?.mark) view.mark = wanted ? { ...view.mark, ids: wanted } : { name: view.mark.name, value: view.mark.value };
    this.refresh();
    this.onChrome?.();
    return view?.mark && wanted ? view.shelves.highlightTotal(view.mark.name, view.mark.value, wanted) : 0;
  }

  /** Show only the units for which the species' atlas found one thing (the legend's third block). */
  setFinding(finding) {
    this.pickedIds = null;
    const view = this.mounted, mark = view ? this.markShown(view.shelves) : null;
    if (view && view.shelves.kind === "proteins" && mark) {
      // One marker each: a value of a mark (a door, or the address's "finding=") is shown by colouring by that mark
      // and pressing its value in the legend, so that the legend says what is shown alone and lets go of it.
      if (view.colourBy !== "mark" || view.markName !== mark.id) this.setOwnColour(`mark:${mark.id}`);
      const value = finding !== null && finding !== undefined && mark.items.some((item) => item.id === String(finding)) ? String(finding) : null;
      this.stage.renderer.domElement.dispatchEvent(new CustomEvent("cells-isolate", { detail: value, bubbles: true, composed: true }));
      return;
    }
    if (view && !mark && view.shelves.several && view.shelves.kind === "families") {
      // Of several shelves the block lists the shelves: one comes into focus, or the whole stack does.
      view.focusOn(finding === null || finding === WHOLE ? undefined : finding === NO_SHELF ? null : finding);
    } else if (view) {
      // On the shelves the block lists the values of one mark.
      view.mark = mark && finding !== null && mark.items.some((item) => item.id === String(finding)) ? { name: mark.id, value: String(finding) } : null;
    } else {
      this.finding = this.species && (this.atlas.findings || []).some((word) => word.id === finding) ? finding : null;
      // Asked before the species' own proteins are in (an address opened afresh): it waits for them as well.
      this.waitingFinding = this.wanted === "own" && this.ownState(this.page)?.status === "loading" && finding !== null ? { page: this.page, finding } : null;
    }
    this.refresh();
    this.onChrome?.();
  }

  lit(entity) {
    if (this.isolate && entity.mapping !== this.isolate) return false;
    if (this.evidence && !(entity.evidence || []).includes(this.evidence)) return false;
    if (this.finding && entity.species?.[this.species?.id]?.finding !== this.finding) return false;
    return true;
  }

  refresh() {
    if (this.mounted) return this.mounted.paint();
    for (const [id, node] of this.nodes) {
      const lit = this.lit(node.entity);
      const hot = id === this.selected || id === this.hovered;
      // A unit the species' quiet atlas found nothing for is drawn faint, unless it is in focus.
      const faint = Boolean(this.species && node.faint) && !hot;
      for (const mesh of node.meshes) {
        const set = this.tones.get(mesh.userData.tone);
        mesh.material = lit && !faint ? set.lit : set.dim;
      }
      if (node.label) {
        node.label.boost = hot ? 1000 : 0;
        node.label.hidden = !lit && !hot;
        node.label.element.classList.toggle("is-focus", id === this.selected);
        node.label.element.classList.toggle("is-faint", faint && lit);
      }
    }
    for (const mark of this.marks) mark.mesh.visible = this.lit(mark.node.entity);
    this.mark(this.ring, this.selected);
    this.mark(this.hoverRing, this.hovered && this.hovered !== this.selected ? this.hovered : null);
    this.stage.invalidate();
  }

  mark(ring, id) {
    const node = id ? this.nodes.get(id) : null;
    ring.visible = Boolean(node);
    if (!node) return;
    ring.position.copy(node.ringAt);
    ring.scale.setScalar(node.reach.radius + 1.5);
  }

  focus(id) {
    if (this.mounted) return this.mounted.focus(id);
    const node = this.nodes.get(id);
    if (!node) return;
    const rig = this.stage.rig;
    rig.flyTo({ target: node.group.position.clone().setY(node.group.position.y + (node.reach.top + node.reach.bottom) / 2), distance: Math.min(rig.distance, 78), polar: 1.2 }, 1100);
  }

  // ---- the close-up (protein_stage.js): one protein or unit, chosen in either picture, large and lit before it
  closeUp(id) {
    (this.near ??= new ProteinStage(this)).show(id);
  }
  // ---- the close-up ends

  update(dt) {
    // A shadow is laid once and kept; it fades out and in again where the camera comes to rest over what it does not reach.
    const shading = this.active && this.finery.tick(dt, !this.stage.rig.flight);
    const view = this.mounted;
    if (!view) {
      if (!this.active || this.laidWide === this.wide) return shading;
      // A window turned from wide to tall, or back: the units stand in the other rows.
      this.lay();
      this.applyPalette(this.stage.palette);
      this.buildMarks();
      this.finery.laid();
      this.stage.rig.setView(this.homeView());
      this.buildLabels();
      this.refresh();
      return true;
    }
    // A window turned or resized across the two shapes: the shelves laid out for the other one.
    if (this.active && view !== this.ownView()) {
      const chosen = view.selected;
      this.enter("own");
      if (chosen) this.mounted?.setSelection(chosen); // what was chosen, and the family it opened, on the new shelves
      return true;
    }
    return view.update(dt) || shading;
  }

  applyPalette(palette) {
    this.painted = palette;
    for (const tone of this.tones.values()) this.paintTone(tone, palette);
    this.shapes.paint(palette.bioProtein);
    for (const sheet of this.sheets) sheet.paint(new THREE.Color(palette[sheet.hue] || palette.ghost), palette.dark);
    this.dashes.color.set(palette.ghost);
    this.ring.material.color.set(palette.fg);
    this.hoverRing.material.color.set(palette.fg);
    this.markMaterial.color.set(palette.fg);
    for (const state of this.own.values()) for (const view of state.views.values()) view.applyPalette(palette);
    if (this.active) this.finery.light();
    this.stage.invalidate();
  }

  dispose() {
    for (const state of this.own.values()) for (const view of state.views.values()) view.dispose();
    disposeTree(this.root);
    for (const { lit, dim } of this.tones.values()) {
      lit.dispose();
      dim.dispose();
    }
    this.markMaterial.dispose();
    this.shapes.dispose();
    this.disposed = true;
  }
}
