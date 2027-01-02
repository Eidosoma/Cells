// The cell lens: what Cells can simulate, drawn where it happens. One cell opened by
// a flat cut, and round it the larger levels of the species shown: a sheet of its cells,
// and placeholder outlines of an organ and a body for the scales nothing simulates yet.
// Which levels there are, the shape drawn at each and which capabilities have a place in
// the cell all come from the species (schema/SPECIES.md): the lens holds no drawing that
// belongs to one species. The levels are nested: the sheet lies on the body above the
// organ, so zooming out leads from tissue into organ into organism. A species of single
// cells has no such levels, and zooming out ends at its cell.
// Zooming is continuous: each scale fades in as the camera reaches it.
//
// Three things are kept apart:
//   status          built parts are solid, planned parts are sketches; the exact status
//                   is the dot beside each name (or the colour, with "Colour: Status");
//   representation  simulated, modelled or prescribed: stated in the panel;
//   size mode       "schematic" enlarges parts so each can be seen; "real" draws sizes
//                   and numbers nearer a real cell, with dots for what is too small.

import * as THREE from "../three.js";
import { disposeTree, CURVES } from "../core/stage.js";
import { heldByCard, LATER, PIECES_MS, shadersOf, together } from "../core/making.js";
import { waits } from "../core/waits.js";
import { makeEnvironment, makeStudio } from "../core/environment.js";
import { LookTrial } from "../core/look_trial.js";
import { CELL_LEVELS, CellFinery } from "./cell_levels.js";
import { Living, livingAsked, ORGANELLE } from "./cell_living.js";
import { RoadKnob, takes } from "./cell_road.js";
import { R, CUT } from "./cell_parts.js";
import { Hold, patience } from "./cell_hold.js";
import { CellSize } from "./cell_sizes.js";
import { Sheet } from "./sheet_parts.js";
import { SheetFinery } from "./sheet_levels.js";
import { Part, cellContext, colourZone, makeZone, neutralOf, showZone, turns } from "./cell_dress.js";
import { stopOf, CHANNEL, PUMP, TO_SCALE, RIBOSOME_RULE, enlargementOf, whole } from "./cell_layout.js";
import { proteinJobs, proteinKey, proteinNamed, proteinPanel } from "./protein_words.js";
import { REF, cellAcross } from "./shapes.js";
import { buildOutline } from "./outline_parts.js";
import { Bodies } from "./body_stops.js";
import { hasLife, Lifetime, lifetimeOf } from "./life_play.js";
import { middle, words } from "./cell_scenery.js";
import { structureAbsence, structureDoors } from "./cell_structures.js";
import { CellFlux, FLUX_SWITCH } from "../layers/cellflux.js";
import { LEAST_DISTANCE, MachineView, MACHINE_STOP } from "./machine_view.js";
import { MODELLED, cellTypeOf, cellTypesOf, notInEngine } from "../scene/entries.js";
import { HOLD, ILLUSTRATION_SECONDS, hasStages, illustration, journeyOf, openingStage, passagesOf, readStages, recordsPlayer, speciesAt, stripOf } from "../scene/life_stages.js";
import { Player, SPEEDS } from "../replay/player.js";
import { loadRun } from "../replay/source.js";
import { isWide } from "../core/border.js";

const smooth = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
export const SIZE_MODES = ["schematic", "real"];
// A cell more than this many times the reference cell's size (shapes.js, REF): to scale, its parts are the reference's,
// enlarged with it, and the card says so (sizeNote). No species of today is one; an egg a millimetre across is.
export const LARGE_CELL = 4;
// THE PLAY SWITCH of a species' life stages (schema/SPECIES_STAGES.md). Off: the strip's play control shows only where a
// saved run fills a span, and plays that run's span; a visitor goes from one drawn stage to another by pressing its mark
// (or by the keyboard), and the press makes the viewer's own plain change. On (true): play also plays the viewer's own
// change across the strip, each span at its own pace, as the journey is built and tested to (src/scene/life_stages.js,
// journeyOf; tests/life_stages.test.mjs). It stays off until the user has seen a picture of the change played.
export const PLAIN_CHANGE_PLAYS = false;
const PLAYS = (passage) => passage.player.kind !== "none" && (PLAIN_CHANGE_PLAYS || passage.player.kind !== "illustrative");
// The levels a species may have, small to large, with the scene's part for each and the stop's name.
const LEVELS = [
  { id: "molecules", stop: "molecule", entity: "scale.molecule" },
  { id: "cell", stop: "cell", entity: "scale.cell" },
  { id: "tissue", stop: "tissue", entity: "scale.tissue" },
  { id: "organ", stop: "organ", entity: "scale.organ" },
  { id: "organism", stop: "organism", entity: "scale.organism" },
];
// A scene that names no species still draws a cell and its sheet: a generic cell, of no species.
const GENERIC = {
  id: null,
  levels: [{ id: "molecules" }, { id: "cell", shape: { kind: "prism", sides: 6, radius_um: REF.radius, height_um: 13, corner_um: 2.4, edge_um: 1.3 } }, { id: "tissue", shape: { kind: "cell sheet", rings: 6 } }],
  cell: { facts: [], parts: { nucleus: true }, capabilities: {} },
};
// The resting look (core/look.js), as this view asks for it. Contact shade: how far one part
// shades another, in micrometres of a cell twenty across and as a share of the camera's
// distance (the smaller counts), and how much of the shade is laid over the picture. At
// twice this reach the sheets of the endoplasmic reticulum went dark all over, which reads
// as density; at this one a shade shows only where parts meet. Drawn to scale the parts are
// several times smaller and stand closer, so the reach is shorter there, or stacks of sheets
// and shelves go dark between. Filmic light: how much light it lets in, a little over 1,
// which makes up for the curve's dark foot in the middle tones.
export const LOOK = { reach: 0.7, reachToScale: 0.3, reachOnScreen: 0.016, shade: 0.65, exposure: 1.08 };
// The camera's half view on a wide screen, for working out where one level gives way to the next.
const HALF_VIEW = Math.tan((34 * Math.PI) / 360);
/**
 * How long in each frame a size is made that the visitor waits for, in milliseconds: six times what is taken while nobody waits. Measured 29 December 2026, a press at the first
 * picture, the middle of nine: counted from the page's opening it stands 0.2 s sooner than when both sizes were made before that picture (from the press, 0.5 s later), and the longest
 * time without a frame is about what it was for the change itself (0.2 to 0.3 s). With three times it came 0.1 s later; with eight hardly sooner, and frames grew longer.
 */
const ASKED_MS = 6 * PIECES_MS;
const nominal = (size) => Math.max(size[1] / (2 * HALF_VIEW), size[0] / (2 * HALF_VIEW * 1.5));

/**
 * A piece of the species' own scenery as the panel describes it: that it is scenery, what the
 * species' file gives of it with its sources, and what was drawn. The foot of a thread says
 * what machine it is and opens the Protein atlas on the species' proteins that make it.
 */
export function describeScenery(item, species, links) {
  const SCENERY = { label: "Scenery", title: "Nothing in the engine stands behind it: it is drawn so that the cell looks as the species' cell does" };
  const of = (value, unit) => words(value, unit);
  const facts = item.facts || {};
  const given = [];
  if (facts.count !== undefined) given.push({ label: "How many on a cell", detail: of(facts.count) });
  if (facts.length_um !== undefined) given.push({ label: "Length", detail: of(facts.length_um, "µm") });
  if (facts.width_nm !== undefined) given.push({ label: "Width", detail: of(facts.width_nm, "nm") });
  if (facts.across_um !== undefined) given.push({ label: "Across", detail: of(facts.across_um, "µm") });
  if (facts.volume_fl !== undefined) given.push({ label: "Volume", detail: of(facts.volume_fl, "fl") });
  if (facts.share !== undefined) given.push({ label: "Share of the cell's volume", detail: `${Math.round(middle(facts.share) * 100)}%` });
  if (facts.where) given.push({ label: "Where on the cell", detail: facts.where });
  if (facts.from) given.push({ label: "Starts at", detail: `the ${facts.from}` });
  if (given.length) given[given.length - 1].links = links(item.sources);
  if (item.kind === "base") {
    const base = item.base;
    return {
      id: item.id, kind: "scenery", group: "biology", label: item.label, eyebrow: `${species.label} · scenery`, chips: [SCENERY],
      plain: `The machine at the foot of each of the cell's ${String(item.of).toLowerCase()}. Nothing in the engine stands behind it, and no closer view of it is drawn yet.`,
      note: "Its parts are among the species' own proteins: the Protein atlas shows them as one set.",
      doors: base.mark && base.value ? [{ label: `Show the proteins of the ${item.label.toLowerCase()} in the Protein atlas`, lens: "proteins", show: "own", mark: base.mark, value: base.value }] : [],
      sections: [{ title: "Sources", items: links(item.sources).length ? [{ label: "What the species' file gives of it", links: links(item.sources) }] : [] }],
    };
  }
  return {
    id: item.id, kind: "scenery", group: "biology", label: item.label, eyebrow: `${species.label} · scenery`, chips: [SCENERY],
    plain: "Drawn as scenery: nothing in the engine stands behind it, so it has no status.",
    sections: [
      { title: "As the species' file gives it", items: given },
      { title: "As drawn", items: (item.sizes || []).map(([label, text]) => ({ label, lines: [text] })) },
    ],
  };
}

// What Cells models of a species, in two or three words (schema/SPECIES.md, `modelled.state`).
// What Cells models of an entry, in the ladder's words (src/scene/entries.js; schema/ENTRIES.md).
export { MODELLED };

/** The species the page opens on: the one whose file says so, else the first; null in a scene without species. */
export function defaultSpecies(scene) {
  const list = scene?.species || [];
  return (list.find((item) => item.default) || list[0])?.id ?? null;
}

/** Whether a part of the map is not shown in the lens's cell: it has no place in it, or the species keeps it out of its picture for now. */
const unshown = (lens, id) => lens.absent.has(id) || Boolean(lens.leftHere?.has(id));

/** A day of the form 2026-11-17, in the page's words: "17 November 2026". */
const dayWords = (day) => new Date(`${day}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

/** Whether two views are one: as far off, on the same side and of the same place, but for a rounding. */
const sameView = (a, b) => Math.abs(a.distance / b.distance - 1) < 1e-4 && a.target.distanceTo(b.target) < 1e-4 * b.distance && Math.abs(Math.sin((a.azimuth - b.azimuth) / 2)) < 1e-4 && Math.abs(a.polar - b.polar) < 1e-4;

export class CellLens {
  /** `size`: the Sizes the view opens in, where the page's address names one. Nothing is drawn before the view is first shown (`activate`): until then the species, its stage and its cell type are only chosen. */
  constructor(stage, model, labels, { size = null } = {}) {
    this.id = "cell";
    this.stage = stage;
    this.model = model;
    this.labels = labels;
    this.root = new THREE.Group();
    this.zones = [];
    this.byEntity = new Map(); // entity id -> [Part]
    this.sceneryLooks = new Map(); // id of a piece of scenery that can be chosen -> its materials
    this.selected = null;
    this.hovered = null;
    this.isolate = null;
    this.together = null;
    this.colourBy = "biology";
    this.sizeMode = SIZE_MODES.includes(size) ? size : SIZE_MODES[0];
    this.addressed = Boolean(size); // whether the page's address says how it opens: its first picture is then the page's own
    this.built = false; // whether anything is drawn
    this.unmade = null; // the size of the cell not shown (cell_sizes.js), until all of it is drawn
    this.sizeAhead = null; // how to call off its drawing (`aheadOfSize`), or null
    this.sizeAsked = null; // that size, where the visitor chose it before it was drawn (`askSize`), or null
    this.sizeWait = null; // and what the page's bar is told of it (core/waits.js)
    this.crowdDue = null; // the proteins that the page's first picture did not wait for (`crowdOf`), until they stand
    this.held = null; // while the picture of the species before still stands (cell_hold.js), or null
    this.activeStop = "cell";
    this.dustFade = 1;
    // How the schematic picture sizes a ribosome the species' file measures (cell_layout.js, RIBOSOME_RULES): set and rebuild to compare.
    this.ribosomeRule = RIBOSOME_RULE;
    this.clock = 0;
    this.active = false;
    this.capabilityByPart = new Map(model.ofKind("capability").map((entity) => [entity.part, entity]));
    // Parts of the cell that the scene leaves out of the picture for now (its `left_out`):
    // they have no capability in the scene, and are not drawn as scenery either.
    this.leftOut = new Set((model.raw?.left_out || []).map((item) => item.part).filter(Boolean));
    this.environment = makeEnvironment(stage.renderer);
    this.studio = null; // the studio the rich look reflects, asked for when first needed (core/environment.js: every view shares it)
    this.reach = 0; // how far contact shade reaches now, in micrometres
    this.near = true; // whether anything solid is near enough for contact shade to show
    this.trial = null; // the readout a visitor asks for with "fps" in the address
    // The look may change while the lens is shown: the visitor chooses, or the device gives part of it up.
    this.stopLook = stage.look.onChange(() => {
      if (!this.active) return this.undress();
      this.light();
      this.onChrome?.();
    });
    // The quality level may change while the lens is shown (core/quality.js): what it adds to this view is the cell's dress (cell_levels.js).
    this.finery = new CellFinery(this);
    // A living cell, where the address asks for one (cell_living.js).
    const living = livingAsked();
    this.living = living && new Living(this, living);
    this.stopLevel = stage.onLevel?.(() => this.active && (this.redress(), this.bodies.settle()));
    this.stopQuality = stage.quality?.onChange(() => this.undress()); // a view that has Standard alone is told of no level: of the choice made there, and of a card that was lost, the dress kept hears here
    this.colourAsked = null; // the colours asked for while what their picture needs is made (`setColourBy`), or null
    this.sheetFinery = new SheetFinery(this); // and that of its tissue (sheet_levels.js)
    this.sheetAhead = null; // how to call off what is being made of the sheet before anybody goes there (`aheadOfSheet`), or null
    this.hurried = null; // that same, once it has been put before the rest
    this.arrival = null; // the change to the sheet that a visitor waits for there, or null
    this.wayOut = null; // the picture of the finished cell whose way out is made ready (`holdWay`), or null
    this.maker = (level) => this.making(level);
    // The way out past the sheet: the organ and the body as figures, where there are any, and the ring that says where the sheet lies (body_stops.js).
    this.bodies = new Bodies(this);
    this.lifetime = lifetimeOf(this); // the frog's life as one changing form, only where the address asks for it: it answers for the lens where it has an answer (life_play.js, `speaks`)
    this.fill = new THREE.DirectionalLight(0xffffff, 0.7);
    this.fill.position.set(-70, 25, -40);
    this.root.add(this.fill);
    // The species the scene holds; the page shows one at a time (schema/SPECIES.md).
    this.list = model.raw.species || [];
    this.species = null; // the species shown, read through its stage where it has stages (src/scene/life_stages.js)
    this.file = null; // the species as the scene gives it
    this.stageId = null;
    this.pictureWeight = 1; // how much of the picture is drawn: below 1 only while one stage gives way to another
    this.change = null; // the plain change under way, from one drawn stage to another
    this.runs = new Map(); // the saved runs that fill a span of the species' strip: id -> { run } or { why }
    // The strip's one clock: the page's Player, loaded with the species' journey (life_stages.js, journeyOf).
    this.stagePlayer = new Player();
    this.stagePlayer.addEventListener("time", () => this.stripMoved());
    this.stagePlayer.addEventListener("state", () => this.stripMoved());
    // What flows in the cell: shown for a chosen part, or all of it with the Flux switch (layers/cellflux.js).
    this.flux = new CellFlux(this);
    // A closer view of a machine at the foot of an appendage (machine_view.js, schema/MACHINES.md).
    this.machine = new MachineView(this);
    this.setSpecies(defaultSpecies(model.raw));
  }

  // ------------------------------------------------------------ the species shown

  /** The species with this id. A scene that names no species draws the generic cell. */
  speciesOf(id) {
    return this.list.length ? this.list.find((item) => item.id === id) || null : GENERIC;
  }

  /** Show another species: its levels, its shapes and the capabilities that have a place in its cell, in its default cell type. */
  setSpecies(id) {
    const file = this.speciesOf(id);
    if (!file || file === this.file) return;
    this.file = file;
    // A species with life stages opens on the stage its block names, else its file's own (schema/SPECIES_STAGES.md).
    this.stageId = openingStage(file);
    this.species = this.stageId ? speciesAt(file, this.stageId) : file;
    this.cellType = cellTypeOf(this.species);
    this.change = null;
    this.pictureWeight = 1;
    this.makeJourney();
    this.rebuild({ hold: true });
  }

  // ------------------------------------------------------------ the species' life stages (schema/SPECIES_STAGES.md)

  /**
   * Show the species at another of its stages: the species' file read through the stage, built afresh as for a species
   * or a cell type. `change`: by the viewer's own plain change (held, through an empty picture, held), as a press on
   * the strip asks; else at once (an address, a run's span that ends on it). A stage named and not drawn, or one the
   * species does not have, cannot be entered: false.
   */
  setStage(id, { change = false } = {}) {
    if (!id || !hasStages(this.file)) return false;
    const next = speciesAt(this.file, id);
    if (!next) return false;
    if (id === this.stageId && !this.change) return true;
    this.stagePlayer.pause();
    if (change && this.active && !this.stage.rig.instant && !this.stage.reducedMotion && !globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) {
      const marks = stripOf(this.file), at = (stage) => marks.findIndex((mark) => mark.id === stage);
      const [low, high] = [at(this.stageId), at(id)].sort((a, b) => a - b);
      const through = marks.slice(low + 1, high).filter((mark) => !mark.drawn).map((mark) => mark.id);
      this.change = { from: this.stageId, to: id, player: illustration(this.file, { from: this.stageId, to: id, through }), t: 0, rebuilt: false, level: this.currentStops.find((stop) => stop.id === this.activeStop)?.level || "cell" };
      this.seekStrip(id);
      this.onChrome?.();
      this.stage.invalidate();
    } else {
      this.change = null;
      this.pictureWeight = 1;
      this.enterStage(id);
    }
    this.onStage?.(id);
    return true;
  }

  /** The stage shown, or the one a plain change under way is going to. */
  get stageShown() {
    return this.change?.to ?? this.stageId;
  }

  /** Where the visitor stands, for the browser's back to bring back (viewer.js): the stage, the eye and the flux; of the species' life its second. */
  get place() {
    const { rig } = this.stage;
    return this.lifetime?.on ? { life: this.lifetime.at } : { stage: this.stageShown, stop: this.change?.level ?? this.activeStop, view: this.change || this.machine?.open ? null : (rig.flight?.to ?? rig.view()), flux: this.flux.on };
  }

  /** Stand there again: at the stop itself where no eye was kept, and at the stage the species opens on where none is named. */
  setPlace({ stage = null, stop = "cell", view = null, flux = false } = {}) {
    const next = stage ?? openingStage(this.file);
    this.activeStop = stop;
    this.change = null;
    this.pictureWeight = 1;
    if (next !== this.stageId) this.enterStage(next);
    else {
      this.seekStrip(next);
      if (this.active) this.enter();
    }
    if (this.active && view) {
      this.stage.rig.limits.minDistance = 0.03 * Math.min(1, this.u); // as on the way to a stop: what holds the eye off is worked out where it stands
      this.stage.rig.setView(view);
    }
    if (!this.active) return;
    this.flux.setOn(flux);
    this.fades(true);
  }

  /** The species' whole life as one changing form, begun or left as the page asks (viewer.js; life_play.js): made at the first asking. */
  setLife(on, { play = false, stage = null, place = null } = {}) {
    if (!on) return void this.lifetime?.leaveFor(place);
    this.lifetime ??= new Lifetime(this);
    if (play) this.lifetime.from = place;
    this.lifetime.begin(place?.life ?? stage, play);
  }

  /** Build the species at a stage now, keeping the visitor's cell type where the stage has it; `seek`: the strip's playhead goes there too. */
  enterStage(id, { seek = true } = {}) {
    this.stageId = id;
    this.species = speciesAt(this.file, id);
    this.cellType = cellTypeOf(this.species, this.cellType?.id);
    this.rebuild();
    if (seek) {
      this.seekStrip(id);
      // The picture's words are read from where the strip's playhead rests (stageWords), and the rebuild above drew them
      // with the playhead still at the stage left behind: from the egg they read as the passage to the adult. Drawn
      // again now that the playhead is at this stage. (A stage entered at once, with no change played: the camera
      // set to move at once, or a visitor who asks for less motion.)
      if (this.built) this.onChrome?.();
    }
  }

  /**
   * Draw a frame of the viewer's own change (life_stages.js, `frameAt`: each end's picture at its weight): the stage
   * whose picture it holds is built where another was, the camera coming on the log of its distance from where it was
   * to the new stage's own stop; the picture is drawn at its weight. A press's change and a played one draw alike.
   */
  drawFrame(draws, { seek = true } = {}) {
    const top = draws[0];
    if (top?.stage && top.stage !== this.stageId) {
      const from = this.stage.rig.distance;
      this.enterStage(top.stage, { seek });
      const to = this.stage.rig.view();
      this.stage.rig.setView({ ...to, distance: from });
      this.stage.rig.flyTo(to, (0.5 - HOLD) * ILLUSTRATION_SECONDS * 1000);
      if (!seek) this.onStage?.(top.stage);
    }
    this.pictureWeight = top?.weight ?? 0;
    this.fades(true);
  }

  /** The strip's playhead at a stage, without playing. */
  seekStrip(id) {
    const place = this.journey?.placeOf(id);
    if (place === null || place === undefined) return;
    this.settling = true;
    this.stagePlayer.seek(place);
    this.settling = false;
  }

  /**
   * The species' journey along its strip, for the strip's Player: its stages, and what fills each stretch. A span a saved
   * run fills is played from that run's records, fetched from the page's runs; the viewer's own change is played only where
   * the play switch is on (PLAIN_CHANGE_PLAYS).
   */
  makeJourney() {
    if (!hasStages(this.file)) {
      this.journey = null;
      this.stagePlayer.load(null);
      return;
    }
    const runPlayer = (fill, span) => {
      const held = this.runs.get(fill.run);
      if (!held) {
        this.fetchRun(fill.run);
        return { none: `the run ${fill.run} that fills it is on its way` };
      }
      if (held.why) return { none: held.why };
      // The span's word is the run's own: one of the words its view gives its layers.
      const words = new Set((held.run.layers || []).map((layer) => layer.representation).filter(Boolean));
      if (!words.has(fill.kind)) return { none: `the run ${fill.run} gives none of its layers the word ${fill.kind}, as the species file says of it` };
      return recordsPlayer(held.run, { from: span.from, to: span.to, kind: fill.kind, levels: [], label: held.run.info?.label ? `${held.run.info.label} (${held.run.id})` : held.run.id });
    };
    this.journey = journeyOf(this.file, passagesOf(this.file, { runPlayer }), { plays: PLAYS });
    // Loading puts the playhead at the strip's start; it is put back on the stage shown before anything follows it.
    // The speeds offered are one list for every Player (src/replay/player.js): a strip loaded while another view's timeline is
    // bound (a run of a span fetched late) leaves that view's list as it was.
    const kept = this.active ? null : [...SPEEDS];
    this.settling = true;
    this.stagePlayer.load(this.journey);
    this.settling = false;
    if (kept) SPEEDS.splice(0, SPEEDS.length, ...kept);
    this.seekStrip(this.stageId);
  }

  /** Fetch a saved run that fills a span, from the page's catalogue of runs, and make the journey again when it is in. */
  fetchRun(id) {
    if (this.runs.has(id)) return;
    const entry = (this.model.raw.replays?.runs || []).find((run) => run.id === id);
    if (!entry) {
      this.runs.set(id, { why: `the run ${id} that fills it is not among the page's runs` });
      return;
    }
    this.runs.set(id, { why: `the run ${id} that fills it is on its way` });
    const file = this.file;
    loadRun(entry, { root: globalThis.document })
      .then((run) => this.runs.set(id, { run }))
      .catch((error) => this.runs.set(id, { why: `the run ${id} that fills it could not be read (${error.message})` }))
      .then(() => {
        if (this.file !== file) return;
        this.makeJourney();
        this.onChrome?.();
      });
  }

  /** The strip's playhead moved or stopped: a run's span plays, or the playhead came to rest on a stage. */
  stripMoved() {
    if (!this.journey || this.settling || this.change || !this.built) return;
    const player = this.stagePlayer, time = player.time;
    if (player.playing) {
      this.stage.invalidate(); // the picture's frames keep coming, and with them the strip's ticks (update)
      const frame = this.journey.frameAt(time, this.currentStops.find((stop) => stop.id === this.activeStop)?.level || "cell");
      if (frame.kind === "illustrative" || frame.kind === "stage") {
        // The viewer's own change, played (only where the play switch lets it: PLAIN_CHANGE_PLAYS): drawn as a press draws it.
        const was = this.pictureWeight;
        this.drawFrame(frame.draws, { seek: false });
        if ((was > 0) !== (this.pictureWeight > 0)) this.onChrome?.();
      } else if (this.pictureWeight !== 0) {
        // A run's span: nothing of the run is drawn in this view yet; the picture gives way, and its words say what plays.
        this.pictureWeight = 0;
        this.fades(true);
        this.onChrome?.();
      }
      if (this.journey.stretchEnd(time) === null) player.pause();
      return;
    }
    // At rest: the playhead stands on a stage (the keyboard, the slider and the stops move it from stage to stage).
    const near = Math.round(time);
    if (Math.abs(time - near) > 1e-9) {
      this.settling = true;
      player.seek(near);
      this.settling = false;
    }
    const mark = this.journey.stageAt(near);
    if (mark?.enterable && mark.id !== this.stageId) this.setStage(mark.id, { change: this.pictureWeight > 0.5 });
    else if (mark?.enterable) this.pictureWeight = 1;
    else this.pictureWeight = player.time === this.journey.placeOf(this.stageId) ? 1 : 0;
    this.fades(true);
    this.onChrome?.();
  }

  /** A stop of the strip pressed: a drawn stage is entered by the plain change; a named one opens what is known of it. */
  pressStage(event) {
    if (event.enterable) this.setStage(event.stage, { change: true });
    else this.onShown?.(`stage:${this.file.id}.${event.stage}`);
  }

  /** Advance the plain change: hold, give way through an empty picture (rebuilt there for the next stage), hold. */
  stepChange(dt) {
    const change = this.change;
    change.t = Math.min(1, change.t + dt / (ILLUSTRATION_SECONDS * 1000));
    // Held, then given way through an empty picture: past the middle the next stage is built and comes in (drawFrame).
    const draws = change.player.frameAt(change.t, change.level).draws;
    this.drawFrame(change.t >= 0.5 ? draws.filter((item) => item.stage === change.to) : draws.filter((item) => item.stage === change.from));
    if (change.t >= 1) {
      this.change = null;
      this.pictureWeight = 1;
      this.fades(true);
      this.onChrome?.();
    }
    return true;
  }

  /**
   * Show another cell type of the species shown (schema/CELL_TYPES.md): its own cell and tissue
   * levels, its parts and the places of its capabilities; the organ and the body stay the
   * species'. An id that is not one of its types shows its default.
   */
  setCellType(id) {
    const type = cellTypeOf(this.species, id);
    if (!type || type.id === this.cellType?.id) return;
    this.cellType = type;
    this.rebuild({ hold: true });
  }

  /** The cell types of the species shown, its own first. */
  get cellTypes() {
    return cellTypesOf(this.species);
  }

  /** Draw the species and cell type shown afresh, staying at the level the visitor was at where the cell has it. `hold`: from one whole picture to the other, where the picture is one that can wait (`mayHold`). */
  rebuild({ hold = false } = {}) {
    this.plan();
    if (!this.built) return; // drawn once the view is shown
    this.draw(hold && (this.held || this.mayHold));
    this.onChrome?.();
  }

  draw(hold = false) {
    const stop = this.activeStop, opening = !this.built;
    this.built = true;
    this.letGo();
    if (this.sizeAsked) this.sizeMode = this.sizeAsked; // chosen for the cell before, and not there yet: this one is drawn in it
    this.askSize(null);
    this.clear();
    this.build(opening && this.addressed);
    // A view that opens to scale has the schematic cell's beads as they are in a view that opens on them, and so the same rounder shapes for them.
    if (opening && this.sizeMode !== this.modes[0]) this.unmade ? (this.unmade.moved = true) : this.animate(0, 0.35, this.cells[this.modes[0]]);
    // Stay at the same level where the species has it; else at its largest.
    const stops = this.currentStops;
    this.activeStop = (stops.find((item) => item.id === stop) || stops[stops.length - 1]).id;
    if (this.selected && !this.has(this.selected)) this.selected = null;
    if (!hold) return this.show();
    // Its surfaces are made over a cell that is coloured and stands as in its picture: `show` does the same for one drawn at once.
    for (const zone of this.zones) colourZone(zone, this.stage.palette, this.colourBy);
    this.pose();
    this.held = new Hold(this.stage, this.finery.prepare(), (this.showNow ??= () => {
      if (!this.held) return;
      this.show();
      this.refresh(); // what was chosen or pointed at meanwhile, its name too
      this.onChrome?.();
    }));
  }

  /** What was built is put into the picture, in the page's colours and the level's dress, with the camera at its stop and its names. */
  show() {
    const { activeStop } = this;
    this.letGo();
    this.applyPalette(this.stage.palette);
    if (this.active) this.redress();
    this.activeStop = activeStop; // the lines above went by the camera as it stood for what was drawn before
    if (this.active) this.enter();
  }

  /** Whether the picture that stands may stand on until all of the next one is made: above Standard, where that is more than a moment's work, at rest at the cell or in its close-up, and with nothing else on its way. */
  get mayHold() {
    const { stage, finery, machine } = this;
    return Boolean(this.active && finery.row && !finery.due && ["cell", "molecule"].includes(this.activeStop) && !machine.open && !stage.rig.instant && !stage.rig.flight && ![stage.asked, stage.waiting, stage.cover, stage.warming].some(Boolean));
  }

  letGo() {
    this.held?.end();
    this.held = null;
  }

  /** What follows from the species and its cell type before anything is drawn: its levels, its cell's size and what has no place in it. */
  plan() {
    const species = this.species, type = this.cellType || cellTypeOf(species);
    // A cell type gives its own cell and tissue levels; the organ and the body are the species'.
    const own = (id) => (id === "cell" || id === "tissue" ? (type?.levels || []).find((level) => level.id === id) : null);
    this.levels = Object.fromEntries(LEVELS.map(({ id }) => [id, own(id) || species.levels.find((level) => level.id === id) || null]));
    const across = cellAcross(this.levels.cell.shape);
    this.u = across / REF.pitch; // micrometres per unit of the cell's frame
    // Every cell is drawn in both size modes. To scale, a part is a shape where it covers two pixels at the cell's
    // stop and dots where it covers less (cell_layout.js, the layout's scale), so a bacterium's molecules are shapes.
    this.modes = SIZE_MODES;
    if (!this.modes.includes(this.sizeMode)) this.sizeMode = this.modes[0];
    // What has no place in this cell, with the reason the species or its cell type gives.
    const said = type?.capabilities || species.cell.capabilities || {};
    const further = species.no_further_levels || "This species has no such level.";
    this.absent = new Map();
    for (const entity of this.model.ofKind("capability")) {
      if (said[entity.id]?.place === "absent") this.absent.set(entity.id, said[entity.id].why);
      else if (entity.scale !== "cell" && !this.levels[entity.scale]) this.absent.set(entity.id, further);
    }
    // Drawn at a structure the cell does not hold (a nucleus, a Golgi), where its file says nothing of it: cell_structures.js.
    for (const [id, why] of structureAbsence(this.model.ofKind("capability"), { ...species, cell: { parts: type?.parts || species.cell.parts || {}, capabilities: said } })) if (!this.absent.has(id)) this.absent.set(id, why);
    for (const { id, entity } of LEVELS) if (!this.levels[id]) this.absent.set(entity, further);
    // What the species keeps out of its own picture for now, though the capability has a place in it (its file's `left_out`
    // on the capability, schema/SPECIES.md): not drawn, not chosen, not counted or listed; its panel says so, with the reason
    // and the capability's note. Its place stays in the file, so removing the flag draws it again.
    this.leftHere = new Map();
    for (const entity of this.model.ofKind("capability")) {
      const entry = said[entity.id];
      if (entry?.left_out && !this.absent.has(entity.id)) this.leftHere.set(entity.id, { ...entry.left_out, note: entry.note || null });
    }
  }


  /**
   * Whether a part of the cell is drawn for the species shown. A part that the scene leaves
   * out of the picture for now is not, even as scenery; nor is one whose capability has no
   * place in the species. A part with no capability at all is scenery, and is drawn.
   */
  draws(part) {
    if (this.leftOut.has(part)) return false;
    const entity = this.capabilityByPart.get(part);
    return !entity || !unshown(this, entity.id);
  }

  /** Takes down what was drawn for the species shown before. */
  clear() {
    this.machine?.clear();
    this.flux.clear();
    this.leaveSheet();
    this.leaveSize();
    this.unmade = this.crowdDue = null;
    this.wayOut = null;
    this.sheetFinery?.clear();
    this.finery.clear();
    this.stage.remake?.();
    for (const zone of this.zones) {
      this.root.remove(zone.root);
      disposeTree(zone.root);
    }
    this.zones = [];
    this.byEntity.clear();
    this.sceneryLooks.clear();
  }

  // ------------------------------------------------------------ building

  /** A group of things that fade in and out together (cell_dress.js). `scale` is micrometres per unit, for what is built in the cell's frame. */
  zone(name, mode = null, scale = 1) {
    const zone = makeZone(name, mode, scale, CUT, this.stage.renderer);
    this.zones.push(zone);
    this.root.add(zone.root);
    return zone;
  }

  /** What the cell's builders are handed for a zone (cell_dress.js): this lens is the host they ask. */
  context(zone) {
    return cellContext(this, zone);
  }

  /** `first`: for the page's first picture, which does not wait for all of a crowded cell. */
  build(first = false) {
    const species = this.species, u = this.u;
    const notesOf = (level) => (level?.notes || []).map((item) => (typeof item === "string" ? { text: item } : item));
    // The cell, in each size mode it is drawn in: at once in the one shown. It is built in its own frame and scaled to its size.
    const has = (part) => this.draws(part);
    const parts = this.cellType?.parts || species.cell.parts || {};
    const cell = { shape: this.levels.cell.shape, parts, has, neighbours: Boolean(this.levels.tissue), notes: notesOf(this.levels.cell), ribosomeRule: this.ribosomeRule };
    const sizes = this.modes.map((mode) => new CellSize(this, mode, cell));
    this.cells = Object.fromEntries(sizes.map(({ mode, handles }) => [mode, handles]));
    for (const size of sizes) {
      if (size.mode === this.sizeMode) {
        whole(size.drawing(first));
        const { crowd } = size.handles;
        if (crowd?.coming) this.crowdDue = { crowd, pieces: this.crowdOf(crowd) };
      } else this.unmade = Object.assign(size, { pieces: this.otherSize(size) });
    }
    if (first) this.unmade?.borrow("reach", this.cells[this.sizeMode]); // how far out the camera may go is asked of both sizes: one with threads was else drawn twice before the first picture
    // A sheet of the species' own cells, where it forms one.
    this.sheet = null;
    const tissue = this.levels.tissue;
    if (tissue) {
      const zone = this.zone("tissue", null, u);
      const rings = tissue.shape.rings, height = this.cells[this.modes[0]].frame.top * 2;
      // Where it lies, how large it is and what a press meets; what is drawn of it is made later (`aheadOfSheet`), the finished cell in its middle among it.
      const inside = this.zones.find((item) => item.name === "cell" && item.mode === this.modes[0]), plainOf = (object) => ({ material: this.finery?.plainOf(object) ?? object.material, geometry: this.finery?.had.get(object)?.geometry ?? object.geometry });
      this.sheet = new Sheet(this.context(zone), { rings, height, beyond: tissue.shape.beyond, notes: notesOf(tissue), sides: cell.shape.kind === "prism" ? cell.shape.sides : 6, parts, frame: this.cells[this.modes[0]].frame, finished: { zone: inside, plainOf } });
      for (const part of zone.parts) part.anchor?.multiplyScalar(u);
    }
    // The larger scales are placeholder outlines, from the species' shape files.
    this.outlines = {};
    const shapes = this.model.raw.shapes || {};
    for (const name of ["organ", "organism"]) {
      const level = this.levels[name], shape = level && shapes[level.shape.ref];
      if (!shape) continue;
      this.outlines[name] = buildOutline(this.context(this.zone(name)), { level, shape, entity: `scale.${name}`, zone: name, sheet: this.sheet ? this.sheet.reach * u : 0 });
    }
    // Where the species has no level beyond its cell, zooming out past the cell says so.
    if (species.no_further_levels && !tissue && !this.outlines.organ && !this.outlines.organism) this.zone("beyond");
    this.stops = Object.fromEntries(this.modes.map((mode) => [mode, this.makeStops(mode)]));
    this.setRanges();
    this.bodies.build();
    this.flux.build();
  }

  // ------------------------------------------------------------ the proteins of the first picture

  /** The tens of thousands of proteins that the page's first picture did not wait for, in pieces (core/making.js): each put in its place while their shader is made, then all held by the card. */
  *crowdOf(crowd) {
    const { renderer, camera } = this.stage, { part } = crowd;
    const ofTheCard = function* (pieces) {
      try {
        yield* pieces;
      } catch (error) {
        if (!renderer.getContext().isContextLost()) throw error; // lost meanwhile: it is given them with the picture, once it is back
      }
    };
    try {
      yield* together(crowd.coming, ofTheCard(shadersOf(renderer, part.group.children, this.drawnHow)));
      yield* ofTheCard(heldByCard(renderer, camera, part.meshes.map(({ geometry }) => geometry)));
    } finally {
      this.crowdDue.pieces = null;
      this.stage.invalidate(); // the frame in which they begin to grow: with nothing left to make and the cell standing, none would come
    }
  }

  /**
   * At each frame until they stand: first they are made, before all else that is made ahead, in the frames and between them; then they grow
   * into the picture (`grow`, parts/proteins_crowd.js). The page is not at rest before that, and its bar says so. Returns whether they grow.
   */
  aheadOfCrowd() {
    const { crowdDue: due, stage } = this;
    this.crowdWait ??= waits.begin("the cell's proteins");
    if (due.pieces) {
      if (!this.crowdAhead || this.crowdAhead.gone) {
        const ahead = (this.crowdAhead = stage.meanwhile(due.pieces));
        this.between(due.pieces, () => this.crowdAhead === ahead && Boolean(due.pieces));
      }
      // A frame that draws nothing has time for them. One that draws would be long with them: there the time between two frames has to do, where the browser tells of it (Safari does not).
      this.crowdAhead.first(globalThis.requestIdleCallback && (stage.moving || stage.needsRender) ? 1 : 2 * PIECES_MS);
      return false;
    }
    if (due.crowd.part.grow(this.still)) return true;
    this.crowdDue = null;
    this.leaveCrowd();
    if (this.selected === "scale.cell") this.onPanel?.(); // it says how many stand
    return true;
  }

  leaveCrowd() {
    this.crowdAhead?.();
    this.crowdWait?.end();
    this.crowdAhead = this.crowdWait = null;
  }

  // ------------------------------------------------------------ the size not shown, made ahead

  /** The size not shown in pieces (core/making.js): drawn, and then as the one shown is, in the page's colours and the level's dress. It shows nowhere: its zones have no strength. */
  *otherSize(size) {
    const { byEntity, modes, finery, stage } = this;
    yield* size.drawing();
    if (size.borrowed) {
      this.setRanges();
      if (this.active) stage.rig.limits.maxDistance = this.maxDistance;
    }
    if (this.painted) {
      for (const zone of size.zones) colourZone(zone, this.painted, this.colourBy);
      if (size.moved) this.animate(0, 0.35, size.handles); // `draw`
      yield;
      if (finery) yield* finery.prepare(size.zones);
    }
    this.unmade = null;
    if (finery?.row) finery.wear();
    for (const zone of size.zones) if (zone.fade >= 0) showZone(zone, zone.fade, this.dustFade);
    // A part's places in the order of the zones, whichever size was drawn first.
    const place = (part) => (part.zone.mode ? modes.indexOf(part.zone.mode) : modes.length);
    for (const parts of byEntity.values()) parts.sort((a, b) => place(a) - place(b));
    stage.remake?.();
    if (this.sizeAsked) stage.invalidate(); // the frame that shows it
  }

  /** It is drawn once the page's picture stands, before anything else that is made ahead, a little in each frame (`meanwhile`, core/stage.js) and between two of them, so that a press on Sizes soon after finds it there. */
  aheadOfSize() {
    if (this.sizeAhead?.gone) this.sizeAhead = null; // the card was lost under it: gone on with
    if (this.sizeAhead) return;
    const { pieces } = this.unmade, ahead = (this.sizeAhead = this.stage.meanwhile(pieces));
    ahead.first?.(this.sizeAsked ? ASKED_MS : undefined);
    this.between(pieces, () => this.sizeAhead === ahead && this.unmade?.pieces === pieces);
  }

  /** Goes on with `pieces` in the time that two frames leave between them, and a little where they leave none, for as long as they are `wanted`. */
  between(pieces, wanted) {
    const later = () => wanted() && globalThis.requestIdleCallback?.(work, { timeout: PIECES_MS });
    const work = (idle) => {
      const until = idle.didTimeout ? performance.now() + PIECES_MS : 0;
      while (wanted() && (idle.timeRemaining() > 1 || performance.now() < until) && pieces.next().value !== LATER);
      later();
    };
    later();
  }

  /**
   * A size chosen before it is drawn (null: none is, any more). The one shown stands and moves on, the page's switch says at once what was chosen, and what is still
   * to be drawn has more of each frame than while nobody waits (ASKED_MS). `settleSize` puts it there.
   */
  askSize(mode) {
    this.sizeAsked = mode;
    this.sizeWait?.end();
    this.sizeWait = mode && waits.begin("the picture", { ahead: true });
    this.sizeAhead?.first?.(mode ? ASKED_MS : undefined);
  }

  /** At each frame: the size that was chosen, once all of it is drawn. `now`: at once, for an act that goes by the places in it. */
  settleSize(now = false) {
    const mode = this.sizeAsked;
    if (!mode) return;
    if (this.unmade && !now) return void patience(this.sizeWait);
    this.askSize(null);
    this.takeSize(mode);
  }

  leaveSize() {
    this.sizeAhead?.();
    this.sizeAhead = null;
    this.leaveCrowd();
  }

  /** What is still to be drawn of it drawn at once: something of it is asked for. */
  finishSize() {
    if (this.unmade) whole(this.unmade.pieces);
    this.sizeAhead?.();
    this.sizeAhead = null;
  }

  // ------------------------------------------------------------ the sheet, made ahead

  get sheetZone() {
    return this.zones.find((zone) => zone.name === "tissue") ?? null;
  }

  get cellZone() {
    return this.zones.find((zone) => zone.name === "cell" && this.shows(zone));
  }

  /** How much of the finished cell is there, in the Sizes shown. */
  get cellFade() {
    return this.reachOf(this.cellZone);
  }

  /** What the picture at `level` needs, in pieces (core/making.js): the cell's dress, and the sheet's and the figure's where they are in the picture. The other size comes first: a level chosen by hand holds back what is made ahead, and a press on Sizes is not to wait for the level. */
  *making(level) {
    if (this.unmade) yield* this.unmade.pieces;
    yield* this.finery.making(level);
    if (this.sheetZone?.fade > 0.01) {
      if (!this.sheet.ready) yield* this.sheetPieces(false);
      yield* this.sheetFinery.making(level);
    }
    yield* this.bodies.making(level);
  }

  /**
   * What the way out to the sheet needs is made before anybody goes there, a little in each frame (`meanwhile`, core/stage.js): the sheet itself, once the page's first
   * picture stands; above Standard its dress, once the cell wears its own; and what the finished cell is drawn with while it fades. A visitor who is there before
   * all of that is made waits for it, and the page says so (`changeWhenMade`): it comes from one picture to the other.
   */
  aheadOfSheet() {
    const { sheet, stage, sheetFinery } = this, there = this.sheetZone.fade > 0.01;
    if (!there && this.arrival && stage.asked === this.arrival) stage.changeWhenMade(null); // gone again before it was made: nobody waits for it
    if (!there || !stage.asked) this.arrival = null;
    if (this.sheetAhead?.gone) this.sheetAhead = null; // the card was lost under it: begun anew
    if (there) {
      if (sheet.ready && !sheetFinery.due) return;
      if (this.living && sheet.ready && sheet.drawn && stage.rig.instant) return void (this.sheetAhead ??= stage.meanwhile(this.dressSheet())); // with transitions off a change waits for nothing that is made: its dress would never come
      this.leaveSheet();
      if (!stage.asked) stage.changeWhenMade((this.arrival = () => this.arrive()));
    } else if (!sheet.ready) {
      sheet.coming = true;
      this.sheetAhead ??= stage.meanwhile(this.holdSheet());
    } else if (this.living && this.wayOut !== this.pictured) this.sheetAhead ??= stage.meanwhile(this.holdWay()); // the sheet's dress is waited for with the picture standing; the cell's shaders would hold the page up
    else if (sheetFinery.due || sheetFinery.unlit) this.sheetAhead ??= stage.meanwhile(this.dressSheet());
    else if (this.wayOut !== this.pictured) this.sheetAhead ??= stage.meanwhile(this.holdWay());
    if (this.living && this.late && this.hurried !== this.sheetAhead) (this.hurried = this.sheetAhead)?.first(); // somebody waits for the sheet: before all else that is made ahead
  }

  /** Whether the visitor is at the sheet before it is made: until it is, the finished cell stands as it did (`fades`). */
  get late() {
    return Boolean(this.sheet?.coming && !this.sheet.ready && this.reachOf(this.sheetZone) > 0.01);
  }

  /** What the visitor waited for at the sheet is made. */
  arrive() {
    if (this.sheetZone?.fade > 0.01) {
      this.drawSheet();
      this.sheet.ready = true;
    }
    this.redress();
    this.fades(true);
    if (this.living && this.sheetFinery.due) this.heldNext(); // its dress is still to be made, and is begun from a frame
  }

  /** Which picture of the finished cell is shown: its Sizes, its look and whether its colour says a status, whose sketches are other surfaces. */
  get pictured() {
    return [this.sizeMode, this.finery?.row ? this.stage.level : "plain", this.colourBy].join(" ");
  }

  *holdSheet() {
    yield* this.sheetPieces();
    this.sheet.ready = true;
    this.heldNext();
  }

  /** One list is made. The next is begun from a frame, and a page at rest has none: the living page asks for one. */
  heldNext() {
    this.sheetAhead = null;
    if (this.living) this.stage.invalidate();
  }

  /** The sheet comes after both sizes of the cell, as it lies in the picture: of two clear things equally far away, the one made first is drawn first. */
  *sheetPieces(anew = true) {
    const { sheet, sheetZone, stage: { renderer, camera } } = this, shown = [];
    if (this.unmade) yield* this.unmade.pieces;
    yield* (sheet.pieces ??= sheet.making());
    this.drawSheet(anew);
    sheetZone.root.traverse((object) => object.geometry && object.material.visible && shown.push(object));
    yield* heldByCard(renderer, camera, new Set(shown.filter((object) => object.isMesh).map(({ geometry }) => geometry)));
    yield* shadersOf(renderer, shown, this.drawnHow);
  }

  /** A solid part has another shader as soon as it is seen through: without this the page stands still for all of them at the first step out, or in where it opened farther out. */
  *holdWay() {
    const { pictured, living, stage: { renderer, camera, finish } } = this, shown = [];
    for (const { root } of living ? this.zones.filter((zone) => zone !== this.sheetZone && this.shows(zone)) : [this.cellZone].filter(Boolean))
      for (const child of root.children) child.traverseVisible((object) => object.material && !Array.isArray(object.material) && shown.push(object));
    if (living) {
      // Somebody who comes in from outside sees it whole first, with its contact shade; what is hidden still is made for no picture before that.
      yield* shadersOf(renderer, shown, { ...this.drawnHow, turns: undefined });
      if (finish) yield* finish.making({ traverseVisible: (each) => shown.forEach(each) }, camera, finish.contact);
    }
    yield* shadersOf(renderer, shown, this.drawnHow);
    this.wayOut = pictured;
    this.heldNext();
  }

  *dressSheet() {
    yield* this.sheetFinery.making(this.stage.level);
    this.sheetFinery.dress();
    this.heldNext();
  }

  /** What a shader made ahead depends on, beside its surface (`shadersOf`, core/making.js). */
  get drawnHow() {
    const { scene, camera, look } = this.stage;
    return { scene, camera, toneMapping: CURVES[look.on("filmic") && (this.colourAsked ?? this.colourBy) === "biology" ? "filmic" : "plain"], turns };
  }

  /** What is still to be drawn of the sheet drawn at once, and all of it given the colours and the fade of the moment. A change that waits has then more to make (`anew`), but where it is that change which draws it. */
  drawSheet(anew = true) {
    const { sheet, sheetZone, stage } = this;
    if (sheet.drawn) return;
    this.finishSize();
    sheet.finish();
    sheet.drawn = true;
    colourZone(sheetZone, stage.palette, this.colourBy);
    sheet.stand(sheetZone.fade, this.cellFade, this.sizeMode === this.modes[0]);
    showZone(sheetZone, Math.max(0, sheetZone.fade), this.dustFade, this.finery?.inkOf(sheetZone));
    if (anew) stage.remake?.();
    stage.invalidate?.();
  }

  /** The sheet as it stands now: there where it is seen, and in its finer shapes once the finished cell has gone. Returns whether anything of it changed. */
  standSheet(fade) {
    if (fade > 0.01 && !this.sheet.ready && !this.sheet.coming) {
      this.drawSheet(); // the view opens on it, or was built anew where it is seen: it is part of that picture
      this.sheet.ready = true;
    }
    const cell = this.cellFade;
    this.sheetFinery?.shapes(cell <= 0.01);
    return this.sheet.stand(fade, cell, this.sizeMode === this.modes[0]);
  }

  leaveSheet() {
    this.sheetAhead?.();
    this.sheetAhead = null;
  }

  bind(entity, zone, anchor, missing) {
    if (!entity && missing) console.warn(`cell lens: nothing in the scene for "${missing}"; drawn as neutral`);
    const part = new Part(this, entity, zone, anchor);
    if (entity) {
      if (!this.byEntity.has(entity.id)) this.byEntity.set(entity.id, []);
      this.byEntity.get(entity.id).push(part);
    }
    return part;
  }

  neutral(zone, material, options) {
    return neutralOf(zone, material, options);
  }

  /** The stops of the scale rail, one for each level the species has. Sizes are in micrometres. */
  makeStops(mode) {
    const u = this.u;
    const entity = (id) => this.model.get(id);
    const cell = this.cells[mode], molecule = cell.closeUp;
    const out = molecule.outward, centre = molecule.centre.clone().multiplyScalar(u), view = molecule.view.map((value) => value * u);
    const stops = [
      { id: "molecule", level: "molecules", zone: "molecules", anchor: centre.clone().addScaledVector(out, view[1] * 0.3), size: view, target: centre.clone(), azimuth: molecule.fromInside ? Math.atan2(-out.x, -out.z) : Math.atan2(out.x, out.z), polar: molecule.fromInside ? 0.42 : 0.6 },
      { id: "cell", level: "cell", zone: "cell", anchor: cell.shape.point(-Math.PI / 2, 1.6, CUT + 2.6).multiplyScalar(u), size: stopOf(cell.frame).size.map((value) => value * u), target: new THREE.Vector3(0.8 + cell.frame.middle, CUT - 2.6, 0.2).multiplyScalar(u), azimuth: 0.52, polar: 0.84 },
    ];
    if (this.sheet) {
      const extent = this.sheet.extent;
      const spread = this.sheet.spread; // a sheet of squares is wider from corner to corner than a sheet of sixes
      stops.push({ id: "tissue", level: "tissue", zone: "tissue", anchor: new THREE.Vector3(0, this.sheet.height * 2.6, -extent * 0.5).multiplyScalar(u), size: [extent * 1.42 * spread * u, extent * 1.0 * spread * u], target: new THREE.Vector3(0, -6, 0).multiplyScalar(u), azimuth: 0.55, polar: 0.86 });
    }
    // The organ with its surroundings and the sheet's ring in front; then the whole body. Both
    // are seen at a slant, so they have depth. Their frames are as tall as a wide screen needs,
    // so the height sets the distance there and the width only on a tall screen.
    for (const name of ["organ", "organism"]) {
      const outline = this.outlines[name];
      if (outline) stops.push({ id: name, level: name, zone: name, size: outline.frame.frame, target: outline.centre.clone().add(outline.frame.toward), azimuth: outline.frame.azimuth, polar: outline.frame.polar });
    }
    for (const stop of stops) {
      stop.entity = entity(LEVELS.find((level) => level.id === stop.level).entity);
      stop.label = this.levels[stop.level]?.label || stop.entity?.label || stop.id;
    }
    return stops;
  }

  /** Camera distances (in micrometres) at which each level fades in and out. */
  setRanges() {
    const u = this.u;
    const stops = this.stops[this.modes[0]];
    const far = Object.fromEntries(stops.map((stop) => [stop.id, nominal(stop.size)]));
    const chain = stops.map((stop) => stop.id).filter((id) => id !== "molecule");
    // Where one level gives way to the next: as the species says, else between the two stops.
    // Two levels far apart in size do not share a stretch: the smaller goes soon after its stop,
    // and the larger comes shortly before its own.
    const cross = (a, b) => {
      if (far[b] > far[a] * 25) return { out: [far[a] * 2.7, far[a] * 7], in: [far[b] * 0.1, far[b] * 0.5] };
      const shared = far[a] * 2.7 < far[b] * 0.55 ? [far[a] * 2.7, far[b] * 0.55] : [Math.sqrt(far[a] * far[b]) * 0.85, Math.sqrt(far[a] * far[b]) * 1.15];
      return { out: shared, in: shared };
    };
    const ranges = {};
    chain.forEach((name, index) => {
      const level = this.levels[name], before = chain[index - 1], after = chain[index + 1];
      ranges[name] = {};
      if (before) ranges[name].in = level.fade_in_um || cross(before, name).in;
      if (after) ranges[name].out = level.fade_out_um || (far[after] > far[name] * 25 ? null : this.levels[after].fade_in_um) || cross(name, after).out;
    });
    if (ranges.tissue?.in) {
      // The sheet comes first and the finished cell goes after it: the sheet's shells stand round the cell before the cell gives way, and what stands in them
      // comes as the cell goes (sheet_parts.js, `stand`).
      const [from, to] = ranges.tissue.in;
      ranges.tissue.in = [from, from + 0.5 * (to - from)];
      ranges.cell.out = [from + 0.6 * (to - from), Math.max(to, ranges.cell.out[1]) * 1.04];
    }
    const leave = ranges.cell.out ? { out: ranges.cell.out } : {};
    // To scale, the close-up gives way between 0.45 and 1.2 µm and the membrane's dots come in between 0.5 and 1.6 µm:
    // distances for a cell 20 µm across, whose stop stands about 50 µm out. A small cell's stop stands nearer (a bacterium's
    // 1 to 3 µm out), so there each is held to a share of the stop's distance (dustRange), and a large cell's are as they were.
    this.dustRange = [Math.min(0.5, far.cell * 0.15), Math.min(1.6, far.cell * 0.4)];
    // A cell whose molecules are shapes to scale (cell_layout.js, `fine`) has its channels and pumps on the skin as shapes at their
    // own size, not dots: they stay as the camera comes close.
    const fine = this.cells?.real?.scale?.fine;
    const byMode = {
      schematic: { molecules: { out: [7 * u, 13 * u] }, studs: leave, cell: leave },
      real: { molecules: { out: [Math.min(0.45, far.cell * 0.13), Math.min(1.2, far.cell * 0.36)] }, studs: fine ? leave : { in: this.dustRange, ...leave }, cell: leave },
    };
    for (const zone of this.zones) {
      if (zone.mode) zone.range = byMode[zone.mode][zone.name];
      else if (zone.name === "beyond") zone.range = { in: [far.cell * 1.35, far.cell * 2.1] };
      else zone.range = ranges[zone.name] || {};
    }
    this.ranges = ranges;
    // The camera may go out as far as the largest level needs, and a little beyond. A very long
    // cell is framed at its middle, where its parts are; zooming out shows the whole of it.
    // A thread that stands out from the cell may be many times its length: the cell stays framed
    // as it is, and the camera may go out until the whole of the longest thread is in the picture.
    // (In both sizes a cell has the same threads, or none: that is asked of the one shown, which is drawn.)
    const { [this.modes[0]]: first, [this.sizeMode]: shown = first } = this.cells;
    this.maxDistance = Math.max(Math.max(...stops.map((stop) => stop.size[0]), first.frame.long * 1.3 * u) * 4, (shown.reach && first.reach ? first.reach : 0) * 3.5 * u);
  }

  /** The camera view that frames a stop on the current screen. */
  stopView(stop) {
    const { camera } = this.stage;
    const half = Math.tan((camera.fov * Math.PI) / 360);
    const distance = Math.max(stop.size[1] / (2 * half), stop.size[0] / (2 * half * camera.aspect));
    const view = { target: stop.target.clone(), distance, azimuth: stop.azimuth, polar: stop.polar };
    return this.bodies?.between(stop.id, view) ?? view;
  }

  /**
   * The page's cards have come or gone (viewer.js): a camera that stands at an organ's or a body's stop, or is on its way there, and was not moved by hand since, takes the
   * stop's place as it now is.
   */
  roomChanged() {
    const { rig } = this.stage, { id, view } = this.stood ?? {}, stop = this.active && !this.held && this.bodies.stops.some(({ name }) => name === id) && this.currentStops.find((one) => one.id === id);
    if (!stop) return;
    const next = this.stopView(stop), { flight } = rig;
    if (sameView(view, next) || !sameView(view, flight?.to ?? rig)) return;
    this.stood = { id, view: next };
    if (flight) rig.flyTo(next, Math.max(300, flight.duration - flight.elapsed));
    else rig.setView(next);
  }

  get currentStops() {
    return this.stops[this.sizeMode];
  }

  /** World points the input check clicks; they follow the layout of the current size mode. */
  get probes() {
    return Object.fromEntries(Object.entries(this.cells[this.sizeMode].probes).map(([name, point]) => [name, point.clone().multiplyScalar(this.u)]));
  }

  // ------------------------------------------------------------ lens interface

  has(id) {
    if (this.machine?.has(id)) return true;
    if (typeof id === "string" && id.startsWith("stage:")) return Boolean(this.stagePanel(id));
    if (this.species.id && id === `species:${this.species.id}`) return true;
    if (this.sceneryItem(id) || this.flux.has(id)) return true;
    return this.model.get(id)?.group === "biology" && !unshown(this, id);
  }

  /**
   * The species shown, as a part the panel can describe: what Cells models of it, the levels
   * drawn for it, and the capabilities that have no place in it, each with the species' reason.
   */
  describe(id) {
    const staged = this.stagePanel(id);
    if (staged) return staged;
    const species = this.species;
    const sources = species.sources || {};
    const links = (keys) =>
      (keys || [])
        .map((key) => sources[key])
        .filter(Boolean)
        .map((source) => ({ text: source.text, url: source.doi ? `https://doi.org/${source.doi}` : source.url }));
    const machine = this.machine?.describe(id);
    if (machine) return machine;
    const scenery = this.sceneryItem(id);
    if (scenery) {
      const panel = describeScenery(scenery, species, links);
      // The foot of a machine that has a file of its own: a closer view of it can be had.
      const closer = this.machine?.door(scenery);
      if (!closer) return panel;
      // What Cells models of it is the machine file's own sentence (the scene carries it): this organism's machine, and
      // the engine's general laws of its kind in their own scope, where the file names any.
      const own = this.machine.entryAt?.(scenery.base?.id)?.modelled || "Nothing in the engine stands behind it: Cells has no model of it.";
      return { ...panel, plain: `The machine at the foot of each of the cell's ${String(scenery.of).toLowerCase()}. ${own} Look closer to see it drawn from published sizes.`, doors: [...(panel.doors || []), closer] };
    }
    if (this.flux.has(id)) return this.flux.describe(id);
    if (!species.id || id !== `species:${species.id}`) return null;
    const absent = [...this.absent].map(([part, why]) => ({ entity: this.model.get(part), why })).filter((item) => item.entity?.kind === "capability");
    const drawn = LEVELS.filter(({ id: level }) => this.levels[level]).map(({ id: level, entity }) => ({ level: this.levels[level], entity: this.model.get(entity) }));
    return {
      id,
      kind: "species",
      group: "biology",
      label: species.label,
      eyebrow: "Species",
      chips: [{ label: MODELLED[species.modelled.state] || species.modelled.state, title: "What Cells models of this species" }, ...(species.organism ? [{ label: species.organism }] : [])],
      plain: species.modelled.text,
      note: species.plain,
      sections: [
        { title: "Not in this organism", note: "Capabilities of Cells that have no place in this species, each with the reason.", items: absent.map((item) => ({ label: item.entity.label, lines: [item.why] })) },
        // What has a place in it but is left out of its picture for now (its file's `left_out`), with since when and why.
        { title: "Left out of the picture for now", note: "Capabilities that have a place in this species but are not drawn for now, each with the reason. Its file keeps their place.", items: [...(this.leftHere || [])].map(([key, flag]) => ({ label: this.model.get(key)?.label || key, lines: [`Since ${dayWords(flag.since)}: ${flag.reason}.`, flag.note ? `In this cell: ${flag.note}` : null].filter(Boolean) })) },
        { title: "Its cell", items: (this.cellType?.facts || species.cell.facts || []).map((fact) => ({ label: fact.label, detail: fact.value, links: links(fact.sources) })) },
        // Its cell types, where it has more than one (schema/CELL_TYPES.md): each with what Cells models of it.
        ...(this.cellTypes.length > 1 ? [{ title: "Its cell types", items: this.cellTypes.map((type) => ({ label: type.label, detail: MODELLED[type.modelled?.state] || type.modelled?.state || "", lines: [type.plain || type.modelled?.text].filter(Boolean) })) }] : []),
        ...this.stageSections(links),
        { title: "Levels drawn", note: species.no_further_levels || null, items: drawn.map((item) => ({ label: item.level.label || item.entity?.label || item.level.id, lines: item.level.note ? [item.level.note] : [], links: links(item.level.sources) })) },
      ],
    };
  }

  /** A piece of the species' own scenery that can be chosen (a thread, its foot, a chloroplast), as the size mode shown drew it. */
  sceneryItem(id) {
    if (typeof id !== "string" || !id.startsWith("scenery:")) return null;
    return (this.cells?.[this.sizeMode]?.scenery || []).find((item) => item.id === id) || null;
  }

  entities() {
    return this.model.entities.filter((entity) => entity.group === "biology" && !unshown(this, entity.id)).map((entity) => this.inSpecies(entity));
  }

  /** A part as the species shown has it: a level under the species' name for it, with what the species says of it. */
  inSpecies(entity) {
    if (!entity || !this.species.id) return entity;
    if (entity.kind === "scale") {
      const level = this.levels[LEVELS.find((item) => item.entity === entity.id)?.id];
      // A bacterium's own cell: what each size mode draws of it, in full (the card links here).
      const words = entity.id === "scale.cell" ? this.sizeWords() : null;
      const named = level && (level.label || level.note) ? { label: level.label || entity.label, note: [entity.note, level.note].filter(Boolean).join(" ") } : null;
      if (!named && !words) return entity;
      const part = { ...entity, ...named };
      // Written when its panel is opened: it tells of both sizes, and one may not be drawn yet.
      return words ? Object.defineProperty(part, "sections", { configurable: true, enumerable: true, get: () => [...(entity.sections || []), { title: "As drawn", items: words.drawn.map(([label, text]) => ({ label, lines: [text] })) }, ...(this.cells.real.crowd?.kinds ? [{ title: "Its proteins by job, estimated", items: proteinJobs(this.cells.real.crowd) }] : [])] }) : part;
    }
    const said = (this.cellType?.capabilities || this.species.cell.capabilities)?.[entity.id];
    // In a cell type of its own file, a capability may carry its word in this cell, beside the map's status (schema/CELL_TYPES.md).
    const inCell = said?.state ? `In this cell: ${MODELLED[said.state] || said.state}${said.says ? `. ${said.says}` : ""}` : null;
    const note = [entity.note, said?.note ? `${this.species.label}: ${said.note}` : null, inCell].filter(Boolean).join(" ");
    // With what flows through the part, and on what basis it is drawn (layers/cellflux.js).
    const part = this.flux.inPanel(this.structural(said?.note || inCell ? { ...entity, note } : entity)), { marked } = this.living ?? {};
    return marked && marked.id === entity.id ? { ...part, first: () => marked.element() } : part; // of one of its molecules, pressed in a living cell, the card says first how far it has gone
  }

  /**
   * A part with what the picture drew of it, where the picture chose a size or a number
   * (cell_structures.js), and a door into the Protein atlas where the species' own proteins
   * can show its set: a shelf of its membrane, or a set its marks name.
   */
  structural(entity) {
    if (entity?.kind !== "capability") return entity;
    const summary = (this.model.raw.proteins?.shelves || []).find((item) => item.id === this.species.id) || null;
    const doors = structureDoors(entity, this.species, summary);
    const drawn = this.cells?.[this.sizeMode]?.structures?.[entity.part];
    if (!doors.length && !drawn) return entity;
    const sections = drawn ? [...(entity.sections || []), { title: "As drawn", items: drawn.map(([label, text]) => ({ label, lines: [text] })) }] : entity.sections;
    return { ...entity, doors: [...(entity.doors || []), ...doors], ...(sections ? { sections } : {}) };
  }

  sections() {
    const capabilities = this.model.ofKind("capability").filter((entity) => !unshown(this, entity.id));
    return [
      { label: "One cell", entities: capabilities.filter((entity) => entity.scale === "cell") },
      { label: "Tissue", entities: capabilities.filter((entity) => entity.scale === "tissue") },
      { label: "Scales", entities: this.model.ofKind("scale").filter((entity) => !unshown(this, entity.id)).sort((a, b) => a.order - b.order).map((entity) => this.inSpecies(entity)) },
      { label: "Species", entities: this.species.id ? [this.describe(`species:${this.species.id}`)] : [] },
    ].filter((section) => section.entities.length);
  }

  chrome() {
    const species = this.species;
    // What has no place in this species' cell, in the map's own names, each with the species' reason.
    const absent = [...this.absent].map(([id, why]) => ({ entity: this.model.get(id), why })).filter((item) => item.entity?.kind === "capability").map((item) => ({ label: item.entity.label, why: item.why }));
    const said = {
      // Of a species (or a cell type of its own file) that is proposed, planned or designed, nothing is in the engine
      // (the ladder's meaning of those words, schema/ENTRIES.md), so the picture says that in place of the map's caveat about runs.
      // A species' life stages: the strip is the page's one timeline, bound to its journey; while a stage gives way to
      // another, or a run's span plays, its words stand on the picture.
      timeline: this.journey ? this.stripChrome() : null,
      caveat: this.stageWords() || this.partsWords() || (notInEngine(this.cellType && !this.cellType.own ? this.cellType.modelled : species.modelled) ? `${this.cellType && !this.cellType.own ? `${species.label}, ${this.cellType.label}` : species.label}: nothing of it is in the engine. The picture shows where the capabilities of Cells would have a place in it.` : this.model.raw.caveat),
      // A machine's closer view stands among the levels, below one cell (machine_view.js).
      road: this.living && (this.living.knob ??= new RoadKnob(this)), // where one stands between them, in a living cell
      rail: (this.living?.marks ?? this.currentStops).flatMap((stop) => [{ id: stop.id, label: stop.label, title: stop.entity?.plain }, ...(stop.id === "molecule" ? (this.machine?.railStops() ?? []) : [])]),
      railActive: this.machine?.open && !this.machine?.leaving ? MACHINE_STOP : (this.mark ?? this.activeStop),
      // Where the species has no tissue, organ or body, the rail says so in the species' words.
      motion: this.living?.motion, // the switch of a living cell's motion, in the Scale card
      railNote: LEVELS.every(({ id }) => this.levels[id]) ? null : species.no_further_levels || null,
      together: (this.model.raw.model_groups || []).map((group) => ({ id: group.id, label: group.label, title: group.description })),
      togetherActive: this.together,
      proteins: proteinKey(this), // the key to its own proteins' colours, while the picture wears them (ui/protein_key.js)
      flux: this.flux.legend(), // the Flux switch and what it shows, for the legend
      view: {
        colour: this.colourAsked ?? this.colourBy,
        size: this.sizeAsked ?? this.sizeMode,
        sizes: this.modes,
        look: this.lookChrome(),
        machine: this.machine?.chrome(), // while the closer view is open: its detail switch and what the card says of it
        across: cellAcross(this.levels.cell.shape),
        sizeNote: this.sizeNote(), // the card's words on the size mode, for a cell whose molecules are shapes to scale
        species: species.id
          ? {
              options: this.list.map((item) => [item.id, item.label, item.organism]),
              active: species.id,
              organism: species.organism,
              plain: species.plain,
              modelled: species.modelled,
              // The cell type shown, and the species' others: the switch offers them only where there is more than one.
              cellType: this.cellType?.id || null,
              cellTypes: this.cellTypes.map((type) => ({ id: type.id, label: type.label, modelled: type.modelled || species.modelled, own: Boolean(type.own) })),
              facts: this.cellType?.facts || species.cell.facts || [],
              absent,
              sources: species.sources || {},
            }
          : null,
      },
    };
    return this.lifetime?.chrome(said) ?? said;
  }

  /** What the strip's timeline is bound with: the journey's Player, its stops and words, and play only where a run fills a span, or for the species' whole life, where it has one drawn (life_play.js). */
  stripChrome() {
    const player = this.stagePlayer, journey = this.journey;
    return { player, eventWord: "stage", stops: true, named: isWide(this.stage.width), label: "Life stage", play: player.playing || journey.stretchEnd(player.time) !== null, film: !journey.playable && this.onLife && hasLife(this.file) ? { label: `Play the ${this.file.label.toLowerCase()}'s life, drawn as one changing form`, play: () => this.onLife(true) } : null, read: (time) => journey.read(time), onStop: (event) => this.pressStage(event) };
  }

  /** The words that stand on the picture while one stage gives way to another, a run's span plays, or the playhead rests on a stage not drawn. */
  stageWords() {
    if (this.change) return this.change.player.says;
    const journey = this.journey, time = this.stagePlayer.time;
    if (!journey || (!this.stagePlayer.playing && time === journey.placeOf(this.stageId))) return null;
    const mark = journey.stageAt(time);
    if (mark && !mark.drawn) return `${mark.words}: named, not drawn. ${mark.missing}`;
    const passage = journey.passageAt(time);
    if (!passage) return null;
    return passage.player.kind === "illustrative" || passage.player.kind === "none" ? passage.player.says : `${passage.player.says}. Its frames are not drawn in this view yet.`;
  }

  /**
   * On a phone the names of a cell's parts push its own notes off the picture. At a stage whose cell is drawn with
   * another form's parts (the file's, enlarged: an egg's), what its first note says of them stands in the picture's words
   * there, so that the picture never reads as that cell's own inside.
   */
  partsWords() {
    if (isWide(this.stage.width) || !this.species?.stage?.inherits?.includes("cell.parts")) return null;
    const note = (this.levels?.cell?.notes || [])[0];
    const words = typeof note === "string" ? note : note?.text;
    return words ? `${words}.` : null;
  }

  /** What the species' panel says of the stage shown, where the species has stages. */
  stageSections(links) {
    const read = readStages(this.file);
    if (!read?.ok) return [];
    const stage = read.byId.get(this.stageId), mark = stripOf(this.file).find((item) => item.id === this.stageId);
    const said = { "cell.parts": "Its cell's parts are drawn as the species' own cell's: this stage states none of its own.", "cell.facts": "Its cell's facts are the species' own.", modelled: "What Cells models of it is said as of the species.", "cell types": "Its cell types are the species' own." };
    const inherits = this.species.stage?.inherits || [];
    return [{
      title: "At this stage",
      note: stage.own ? "The form the species' file describes." : "This stage states only what differs from the species' file; the rest is the file's.",
      items: [
        { label: mark.words, lines: [mark.timeWords ? `${mark.timeWords[0].toUpperCase()}${mark.timeWords.slice(1)}.` : null, stage.plain || null].filter(Boolean), links: links([...(stage.time?.sources || []), ...(stage.sources || [])]) },
        ...inherits.map((key) => ({ label: "As the species' own", lines: [said[key] || key] })),
      ],
    }];
  }

  /** A stage of the species as a panel (`stage:<species>.<stage>`): what is known of it, and for a stage named and not drawn, what is missing. */
  stagePanel(id) {
    if (typeof id !== "string" || !id.startsWith("stage:") || !this.file?.id) return null;
    const [speciesId, stageId] = id.slice("stage:".length).split(".");
    const read = speciesId === this.file.id ? readStages(this.file) : null;
    const stage = read?.ok ? read.byId.get(stageId) : null;
    if (!stage) return null;
    const mark = stripOf(this.file).find((item) => item.id === stageId), sources = this.file.sources || {};
    const links = (keys) => (keys || []).map((key) => sources[key]).filter(Boolean).map((source) => ({ text: source.text, url: source.doi ? `https://doi.org/${source.doi}` : source.url }));
    return {
      id,
      kind: "stage",
      group: "biology",
      label: stage.label,
      eyebrow: `A life stage of ${this.file.label}`,
      chips: [...(mark.indexWords ? [{ label: mark.indexWords, title: read.system?.label || "" }] : []), { label: mark.drawn ? "Drawn" : "Named, not drawn" }],
      plain: mark.drawn ? stage.plain || `${stage.label}: press its mark on the strip to see it.` : `Named, not drawn: ${stage.missing} It stands on the strip and cannot be entered.`,
      note: stage.note || null,
      sections: [{ title: "What is known of it", items: [
        ...(mark.indexWords ? [{ label: read.system.label, detail: stage.index, links: links(read.system.sources) }] : []),
        ...(mark.timeWords ? [{ label: "Time", detail: mark.timeWords, lines: [`In ${stage.time.where}.`], links: links(stage.time.sources) }] : []),
      ] }],
    };
  }

  /**
   * The card's words on the size mode shown, for a cell whose molecules are drawn as themselves to scale (a bacterium:
   * cell_layout.js, the layout's `fine`): one short sentence and a link to the cell's own panel, where `sizeWords` says
   * in full what each mode draws of it. Null for any other cell, whose card keeps its own words. The card has room
   * for three lines of them at 1280 by 800 (tools/check_species.mjs holds that they show whole, with no scrolling).
   */
  sizeNote() {
    const said = this.sizeWords(), size = this.sizeAsked ?? this.sizeMode;
    if (said) return { text: said.card[size], more: "What each mode draws", open: "scale.cell" };
    // The sheet has one picture in both Sizes: its cells have their size, and what is seen in them is the schematic cell's.
    if (size === "real" && this.sheet && this.activeStop === "tissue") return { text: "The sheet's cells are to scale. What is seen in them is not: it is enlarged, as in Schematic." };
    // A cell many times the reference's size (LARGE_CELL): to scale, its outline is; its parts are the reference cell's
    // (shapes.js, REF), enlarged with it, since at their own size they would be too small to see beside it. The card says
    // so in one line, short enough to show whole at 1280 by 720.
    if (size === "real" && this.u > LARGE_CELL) {
      const across = cellAcross(this.levels.cell.shape);
      const width = across >= 1000 ? `${Number((across / 1000).toPrecision(2))} mm` : `${Number(across.toPrecision(2))} µm`;
      return { text: `A cell about ${width} across: its outline is to scale, its parts are enlarged about ${Math.round(this.u)} times.` };
    }
    return null;
  }

  /**
   * The closest the camera may come at the cut edge, in micrometres: 0.03 units of the cell's frame, as for every cell,
   * but never more than the distance at which the membrane's close-up drawn to scale is framed, which is the same in
   * nanometres for every cell. For every cell drawn before 19 November 2026 (0.2 to 47 µm across) the first is the
   * nearer, at most 0.077 µm against about 0.09 µm; for a cell sixty times the reference's it would keep the camera
   * away from its own close-up.
   */
  closestApproach() {
    const stop = this.stops?.real?.find((item) => item.id === "molecule");
    return Math.min(0.03 * this.u, stop ? this.stopView(stop).distance : Infinity);
  }

  /**
   * What each size mode draws of a bacterium, worked out from what each drew of it: short, for the card, and in full,
   * for the "As drawn" section of the cell's own panel ("One cell"), which a phone can open too. The schematic's
   * factors are its sizes against the picture's own to scale: the membrane's band (0.5 units) against the membrane's
   * thickness (the file's, or a textbook 4.5 nm), and the membrane proteins' own factor (cell_layout.js, enlargementOf:
   * the schematic pump against the pump drawn to scale), which the ribosomes take too where the rule says so (the
   * layout's `ribosome`). The ribosome's size is the species' file's measure (`ribosome`), or else a textbook 20 nm.
   * Null for a cell whose molecules are not shapes to scale.
   */
  sizeWords() {
    const real = this.cells?.real, schematic = this.cells?.schematic;
    if (!real?.scale?.fine || !schematic) return null;
    const { u } = this, membrane = real.scale.membraneNm, across = cellAcross(this.levels.cell.shape);
    const width = across >= 1 ? `${Number(across.toPrecision(1))} µm` : `${Number((across * 1000).toPrecision(1))} nm`;
    // The ribosome as the species' file measures it, or the picture's choice.
    const measured = (this.cellType?.parts || this.species.cell.parts || {}).ribosome;
    // The schematic picture.
    const band = (0.5 * u * 1000) / membrane, protein = enlargementOf("schematic", u);
    const times = (factor) => (Math.round(factor) === 2 ? "about twice" : `about ${Math.round(factor)} times`);
    const thin = band < 1.6 && protein < 1.6;
    // The ribosomes in the schematic picture: enlarged with the proteins (and fewer), or at their own size (cell_layout.js, RIBOSOME_RULES).
    const ribosomeFactor = schematic.scale?.ribosome?.factor ?? 1, withProteins = measured && ribosomeFactor > 1.05;
    // The card's line: what is enlarged, and the ribosomes with the proteins or not.
    const cardLine = thin
      ? "Enlarged to be seen: in a cell this thin, only the small molecules."
      : !measured
        ? `Enlarged to be seen: the membrane ${times(band)} as thick as it is.`
        : times(band) === times(protein) && withProteins
          ? `Enlarged to be seen: the membrane, its proteins and ribosomes ${times(band)} their size.`
          : withProteins
            ? `Enlarged to be seen: membrane ${times(band)}, proteins and ribosomes ${times(protein).replace(/ times$/, "")}.`
            : times(band) === times(protein)
              ? `Enlarged to be seen: membrane and proteins ${times(band)}, not ribosomes.`
              : `Enlarged to be seen: membrane ${times(band)}, proteins ${times(protein).replace(/ times$/, "")}, not ribosomes.`;
    // In full: written when it is asked for, since it tells what each size drew.
    const drawn = () => {
      const threads = (real.scenery || []).filter((item) => item.kind === "flagellum" || item.kind === "pilus").map((item) => item.label.toLowerCase());
      const theirs = threads.length ? `, its ${threads.length > 1 ? `${threads.slice(0, -1).join(", ")} and ${threads.at(-1)}` : threads[0]} as its file gives them` : "";
      // To scale.
      const crowd = real.crowd, depth = crowd?.depth ?? TO_SCALE.slab;
      const envelope = real.scale.envelope?.outer ? "its two membranes and its wall at the widths one paper measured" : `its membrane a textbook ${Number(membrane.toPrecision(2))} nm thick`;
      const shapes = real.molecule?.pored ? `its channels ${CHANNEL.across} nm and its pumps ${PUMP.across} nm across` : `its pumps ${PUMP.across} nm across`;
      const size = (values) => values.map((value) => Number(value.toPrecision(2))).join(" by ");
      const ribosomes = measured
        ? `its ribosomes ${measured.note ? `as the ribosome of ${measured.of}, ` : ""}as the viewer measured it from the Protein Data Bank's entry ${measured.entry}, about ${size(measured.across_nm)} nm`
        : "its ribosomes a textbook 20 nm across";
      const scale = `A cell about ${width} across: ${envelope}, ${shapes}, ${ribosomes}${theirs}. Ions and small molecules are dots, each standing for many. Other counts are the picture's choice.`;
      const slab = crowd
        ? `The crowd of proteins and the chromosome are drawn only in a slab ${depth} nm deep under the cut, as an electron tomogram shows a cell: of its ${crowd.count.toLocaleString("en-US")} protein molecules, ${(crowd.loose + crowd.held).toLocaleString("en-US")} stand there.`
        : `The chromosome is drawn only in a slab ${depth} nm deep under the cut, as an electron tomogram shows a cell. No crowd of proteins is drawn, since the sources read for its file give no one count.`;
      const drawnRibosomes = !measured
        ? "its ribosomes are drawn at a textbook 20 nm"
        : withProteins
          ? `its ribosomes enlarged as its proteins are, and so fewer, standing for the many: as many as fill the same share of the cell`
          : "its ribosomes at their own measured size, all of those below the cut";
      const enlarged = thin
        ? `Parts are enlarged and few, so each can be seen. In a cell this thin its membrane, its membrane proteins and its ribosomes are drawn near their own size${theirs}; only ions and small molecules are enlarged. The two pictures differ mainly in the crowd of proteins and the small molecules.`
        : `Parts are enlarged and few, so each can be seen: here the membrane is drawn ${times(band)} as thick as it is and its proteins ${times(protein)} their size, and ions and small molecules more; ${drawnRibosomes}${theirs}.`;
      return [["Schematic", enlarged], ["To scale", scale], ...(crowd?.kinds ? proteinPanel(crowd, this.cellType?.parts || this.species.cell.parts, this.species.sources) : [["In a slab under the cut, to scale", slab]])];
    };
    return {
      card: {
        schematic: cardLine,
        real: `To scale, a cell about ${width} across; small molecules are dots.`,
      },
      get drawn() {
        return drawn();
      },
    };
  }

  /** What the scale bar may say: micrometres per unit, or why no bar applies here. */
  scaleInfo() {
    const distance = this.stage.rig.distance, u = this.u;
    if (this.machine?.fade > 0.5) return { micronsPerUnit: 1, note: "drawn to scale from published sizes; simple shapes, not structures" };
    if (this.sizeMode === "schematic" && distance < 13 * u) return { note: "Close-up not to scale" };
    // From where the sheet starts to give way to the outlines, the bar says what they are.
    if (this.ranges.tissue?.out && distance > this.ranges.tissue.out[0]) return { micronsPerUnit: 1, note: `the ${this.bodies.called} is a placeholder` };
    // So are the parts seen in the sheet's cells, in both Sizes, from where they are in the picture.
    if (this.ranges.cell?.out && this.ranges.tissue && distance > this.ranges.cell.out[0]) return { micronsPerUnit: 1, note: "small parts enlarged" };
    // A cell that gives way to no larger level (a single cell) is drawn with its parts enlarged however far out the camera goes.
    return { micronsPerUnit: 1, note: this.sizeMode === "schematic" && (distance < 190 * u || !this.ranges.cell?.out) ? "small parts enlarged" : null };
  }

  /** Where callout labels go: the cell's centre and radius on screen, or null to label parts in place. */
  calloutFrame() {
    const zone = this.zones.find((item) => item.name === "cell" && item.mode === this.sizeMode);
    const u = this.u;
    if (!zone || zone.fade < 0.6 || this.stage.width < 900 || this.stage.rig.distance < 34 * u) return null;
    const { camera } = this.stage;
    const centre = new THREE.Vector3(0, CUT - 2.2, 0).multiplyScalar(u);
    const span = camera.position.distanceTo(centre) * Math.tan((camera.fov * Math.PI) / 360);
    const screen = this.stage.project(centre, new THREE.Vector3());
    return { x: screen.x, y: screen.y, radius: (R * 1.1 * u * this.stage.height) / (2 * span) };
  }

  /** The protein of its slice that a press or the pointer met, as its card says it. */
  proteinAt(hit) {
    return proteinNamed(this, hit);
  }

  get pickRoots() {
    return this.held ? [] : [this.root];
  }

  activate() {
    const { stage } = this;
    if (!this.built) this.draw();
    this.active = true;
    this.living?.enter();
    if (this.living) Object.assign(stage, { names: () => this.living.movers, shimmerStands: () => this.living.shimmerStands });
    if (this.still) stage.decoration.pause("still"); // the look's own drift and shimmer too, from the first picture on: two of one address stand at one moment
    stage.scene.add(this.root);
    stage.sun.castShadow = false;
    stage.sun.position.set(55, 100, 80);
    stage.sun.target.position.set(0, 0, 0);
    this.dress();
    this.redress();
    this.enter();
    this.refresh();
    this.bodies.settle();
    this.bodies.rest();
    if (stage.look.trial) (this.trial ??= new LookTrial(stage)).show();
  }

  // ------------------------------------------------------------ the look at rest

  /**
   * Asks the stage for the rich look (core/look.js), as far as it fits what is shown now.
   * Filmic light is for natural colours: with "Colour: Status" every colour says a status,
   * so it stays as the legend shows it. Contact shade reaches under a micrometre in a cell
   * of twenty, and less when the camera is close (never more than about a fortieth of the
   * picture's height), so that it stays a shade where parts meet and never a haze.
   */
  dress() {
    this.reach = this.reachNow();
    const { exposure, shade } = this.finery.row ?? LOOK; // the level's own, while its look is worn
    this.stage.dress({ rich: true, filmic: this.colourBy === "biology", exposure, contact: this.near, reach: this.reach, shade }, CELL_LEVELS, this.maker);
  }

  /** The cell's dress above Standard put on or taken off as the level and the colours now have it, and the light that goes with it. */
  redress() {
    if (this.held) return this.showNow();
    this.pose();
    this.finery.dress();
    if (this.sheet?.ready) this.leaveSheet(); // a dress on its way was for the look before
    this.sheetFinery.dress();
    this.dress();
    // Its outlines' ink goes with the level. Where the camera stands is not asked here: as the view opens it has yet to be put at its stop.
    for (const zone of this.zones) if (zone.fade >= 0) showZone(zone, zone.fade, this.dustFade, this.finery.inkOf(zone));
    this.light();
    this.stage.remake?.(); // what is made beforehand for a change that waits: of the cell as it now is
    this.onChrome?.();
  }

  /** Out of sight the dress is kept for the way back (`deactivate`), for as long as the page is to be drawn above Standard: a choice of Standard or of the plain look, a device that cannot keep up and a card that was lost end that. */
  undress() {
    const { quality, look } = this.stage;
    if (this.active || (quality.level !== "standard" && look.choice === "rich")) return;
    this.sheetFinery.letGo();
    this.finery.letGo();
    this.bodies.letGo();
  }

  /** In a cell just built the beads that swell and shrink have yet to take the size of the moment, by which a shape is made for them. */
  pose() {
    this.animate(...(this.still ? [0.35] : [this.clock, this.resting ?? 0.35]));
  }

  /** Whether the picture is one that stands: a still one was asked for (`still=1`), or this device asks for no motion. */
  get still() {
    const { reducedMotion, rig } = this.stage;
    return Boolean(reducedMotion || rig.instant);
  }

  reachNow() {
    const reach = (this.sizeMode === "real" ? LOOK.reachToScale : LOOK.reach) * (this.finery?.row?.reach ?? 1);
    // An organ is thousands of times the cell: there only the picture's own bound holds it.
    return Math.min(this.bodies?.solid ? Infinity : reach * this.u, LOOK.reachOnScreen * this.stage.rig.distance);
  }

  /** The legend's Flux switch (layers/cellflux.js): all that flows in the cell, or nothing but a chosen part's. */
  setLayer(id, on) {
    if (id === FLUX_SWITCH) this.flux.setOn(on);
  }

  /** How much a looping run is slowed: 1 is true speed. */
  setSlow(slow) {
    this.flux.setSlow(slow);
  }

  /** The page's address named this part: it is chosen as the page opens and shows no flux until the visitor chooses a part or presses the switch. */
  openedWith(id) {
    this.flux.hold(id);
    this.machine?.hold(); // a machine's view the address opened stands until the visitor chooses
  }

  /** A choice is about to be set that was made through the page: the same part chosen again counts as the visitor's choice. */
  chosen() {
    this.flux.release();
    this.machine?.chosen();
  }

  /** The visitor pressed something in the picture: where, so that "Look closer" goes to the foot that was pressed. */
  picked(hit) {
    if (!this.living?.mark(hit)) this.machine?.picked(hit);
  }

  /** What a press or the pointer meets, where the view has more there than the picture gives (`hit`): in a living cell, one of its molecules. */
  meets(hit, spot, touch) {
    return this.living?.meets(hit, spot, touch) ?? hit;
  }

  /** Escape: an eye that goes with one of them stays where it is. */
  escape() {
    return this.living?.escape() ?? false;
  }

  /** Look closer at a machine of the species' cell (`id`, or its first): fetched, built at its foot, flown to. */
  lookCloser(id, options) {
    this.showNow?.();
    this.settleSize(true);
    return this.machine?.lookCloser(id, options);
  }

  /** The level of detail of a machine's closer view: 1, 2 or 3. */
  setDetail(level) {
    this.machine?.setDetail(level);
  }

  /** Escape with nothing chosen, or "Back to the cell": out of a machine's closer view. Returns whether it did. */
  back() {
    if (!this.machine?.open || this.machine?.leaving) return false;
    this.goToScale("cell");
    return true;
  }

  /** "rich", "plain", or "full": rich, with every effect held on whatever the frame rate. */
  setLook(word) {
    if (!this.stage.look.choose(word)) return;
    this.stage.invalidate();
    this.onChrome?.();
  }

  /**
   * What the page shows of the look beside its switch: the choice, and a few plain lines.
   * First, in the legend's own word, that what the look adds to surfaces and what it moves
   * is scenery; then what a device that could not keep up has given up; then that motion
   * is held still for a visitor who asks for less of it.
   */
  lookChrome() {
    const look = this.stage.look, still = this.stage.decoration.still, walks = this.living?.may ? this.living : null, near = ["cell", "molecule"].includes(this.activeStop) ? walks : null, trembling = near?.note() ?? null;
    const far = Boolean(walks) && !near; // from the sheet outward a living cell stands: nothing of it is seen to move
    const drifts = !still && !trembling && !near?.stands && !far, shimmers = !still && !near?.stands && !far;
    const notes = [];
    if (look.rich) {
      const { row, gel } = this.finery ?? {};
      const scenery = this.bodies?.seen ? ["the glass", "the light", row ? "its shadows" : null].filter(Boolean) : [look.on("texture") ? "surface texture" : null, ...(row ? ["the light", "its shadows", gel ? "the gel" : null] : []), look.on("drift") && drifts ? "the crowd's slow jostling" : null, look.on("shimmer") && shimmers ? "the membrane's shimmer" : null].filter(Boolean);
      if (scenery.length) {
        const list = scenery.length > 1 ? `${scenery.slice(0, -1).join(", ")} and ${scenery.at(-1)}` : scenery[0];
        notes.push(`${list[0].toUpperCase()}${list.slice(1)} ${scenery.length > 1 ? "are" : "is"} scenery.`);
      }
      if (trembling) notes.push(trembling);
      if (look.says()) notes.push(look.says());
      if (still && (look.on("drift") || look.on("shimmer"))) notes.push("The crowd and the membrane are held still: this device asks for less motion.");
    }
    if (this.living?.field.said) notes.push("The field of cells is scenery.");
    return { active: look.choice, notes };
  }

  /** Puts the camera at the stop the lens stands on, for the species shown, and writes its labels. */
  enter() {
    const { stage } = this;
    stage.raycaster.params.Points.threshold = 0.06 * this.u;
    stage.rig.limits = { minDistance: 0.03 * Math.min(1, this.u), maxDistance: this.maxDistance, minPolar: 0.1, maxPolar: 2.35 };
    this.stood = { id: this.activeStop, view: this.stopView(this.currentStops.find((stop) => stop.id === this.activeStop)) };
    stage.rig.scales = () => this.wayIn();
    stage.rig.road = () => (this.active && this.built && !this.machine?.open ? (this.living?.road() ?? null) : null);
    stage.rig.setView(this.stood.view);
    this.buildLabels();
    this.fades(true);
  }

  /** Where the wheel, a pinch and the keys lead between the largest picture and the cells (core/controls.js, `zoom`): the cells stand where the ring is, seldom in the middle of an organ or a body. Null for a species, or a stage of one, that has neither. */
  wayIn() {
    if (!this.sheet || !this.bodies.stops.length) return null;
    const { ranges, currentStops: stops } = this, view = (id) => this.stopView(stops.find((stop) => stop.id === id)), { target: middle, distance: far } = this.stopView(stops.at(-1));
    return { home: view("cell").target, near: view("tissue").distance, middle, far, bare: [ranges.tissue.out[1], ranges[stops[stops.findIndex(({ id }) => id === "tissue") + 1].id].in[0]] };
  }

  deactivate() {
    this.showNow?.();
    this.active = false;
    this.stage.rig.scales = this.stage.rig.road = this.stage.rig.goal = null;
    this.living?.leave();
    this.stage.names = this.stage.shimmerStands = null;
    this.stage.decoration.resume("still");
    this.stagePlayer.pause(); // a run's span on the strip does not play on behind another view
    this.flux.shine(); // the bloom and the hold on the look's motion go with the view
    this.machine?.holdLook(false);
    this.trial?.hide();
    this.stage.changeWhenMade?.(null);
    this.leaveSheet();
    this.leaveSize();
    this.sizeWait?.end(); // what was chosen is drawn when the visitor is back, and then shown
    this.sheetFinery.leave();
    this.finery.leave();
    this.bodies.leave();
    this.settleColours();
    this.stage.dress({ rich: false }); // the other views keep the look they had
    this.stage.scene.remove(this.root);
    this.stage.scene.environment = null;
    this.stage.applyPalette(); // back to the stage's own lighting
    this.labels.clear();
    this.labels.calloutFrame = null;
  }

  /** This lens's lighting: reflections from its environment, and a little less direct light. */
  light() {
    const { stage } = this;
    const dark = stage.palette.dark, look = stage.look;
    // Studio reflections: large soft lights to catch, in place of the pale dome.
    const studio = look.on("reflections") ? (this.studio ??= makeStudio(stage.renderer)) : null;
    stage.scene.environment = studio || this.environment;
    stage.scene.environmentIntensity = studio ? (dark ? 0.66 : 0.8) : dark ? 0.5 : 0.62;
    stage.sky.intensity = dark ? 0.95 : 1.2;
    stage.sun.intensity = dark ? 1.45 : 1.2;
    this.fill.intensity = dark ? 0.9 : 0.6;
    this.finery.light();
  }

  shows(zone) {
    return !zone.mode || zone.mode === this.sizeMode;
  }

  buildLabels() {
    const labels = this.labels;
    labels.clear();
    labels.calloutFrame = () => this.calloutFrame();
    for (const zone of this.zones) zone.labels = [];
    for (const parts of this.byEntity.values()) {
      for (const part of parts) {
        part.label = null;
        if (!part.anchor || !this.shows(part.zone)) continue;
        const isScale = part.entity.kind === "scale";
        const atCell = part.zone.name === "cell" || part.zone.name === "studs";
        part.label = labels.add({
          id: part.entity.id,
          text: isScale ? this.inSpecies(part.entity).label : part.entity.label,
          anchor: part.anchor,
          priority: isScale ? 300 : (part.priority ?? (this.model.isBuilt(part.entity) ? 40 : 50)), // a builder may let a name give way (cell_structures.js)
          kind: isScale ? "scale" : "part",
          lift: isScale ? 4 : 9,
          swatch: isScale ? undefined : part.entity.status || "unstated",
          callout: atCell,
        });
        part.zone.labels.push(part.label);
      }
    }
    const zoneOf = (name) => this.zones.find((zone) => zone.name === name && this.shows(zone));
    for (const stop of this.currentStops) {
      if (!stop.anchor || !stop.entity) continue;
      zoneOf(stop.zone).labels.push(labels.add({ id: stop.entity.id, text: stop.label, anchor: stop.anchor, priority: 300, kind: "scale", lift: 4 }));
    }
    // Notes beside the drawing: what the cell and the sheet stand for, and what the
    // placeholder outlines are. A narrow screen gets the short form, or shows none if it is "roomy" (core/labels.js).
    const narrow = this.stage.width < 600;
    const note = (zoneName, item) => {
      zoneOf(zoneName).labels.push(labels.add({ text: narrow && item.short ? item.short : item.text, anchor: item.anchor, priority: item.priority ?? 280, kind: "note", lift: item.lift ?? 0, roomy: item.roomy }));
    };
    // What the cell and the sheet stand for sits just under each stop's name: 3 px under it, and each line 4 px under the
    // one before, by the notes' own measured height (their size follows the window: styles.js). These two notes give way
    // to the names of parts, so they never hide one.
    const under = (stopId, line = 0) => ({ anchor: this.currentStops.find((stop) => stop.id === stopId).anchor, lift: (label) => -(3 + label.height + line * (label.height + 4)), priority: 30 });
    this.cells[this.sizeMode].notes.forEach((item, line) => note("cell", { ...item, ...under("cell", line) }));
    (this.sheet?.notes || []).forEach((item, line) => note("tissue", { ...item, ...under("tissue", line) }));
    this.bodies.label(labels, note);
    const molecule = this.cells[this.sizeMode].molecule, u = this.u;
    const text = molecule.note || (this.sizeMode === "real" ? `To scale: the membrane is about 5 nm thick, the channel ${CHANNEL.across} nm across` : molecule.pored ? "Illustration: channels and pumps are modelled as populations" : "Illustration: pumps and transporters are modelled as populations");
    const beside = molecule.centre.clone().multiplyScalar(u).addScaledVector(molecule.outward, -molecule.view[1] * u * 0.3);
    zoneOf("molecules").labels.push(labels.add({ text, anchor: beside, priority: 290, kind: "note", lift: 0 }));
    if (!molecule.pored) {
      // A species without ion channels: the close-up says so in the species' own words, and shows a pump.
      const why = (this.absent.get(this.capabilityByPart.get("channels")?.id) || "").split(/[.:]/)[0].trim();
      const said = why && why.length <= 80 ? why : "Ion channels have no place in this species";
      zoneOf("molecules").labels.push(labels.add({ text: `${said}: the close-up shows a pump`, anchor: beside, priority: 289, kind: "note", lift: (label) => -(label.height + 4) }));
    }
    this.machine?.label(labels); // the names of a machine's parts, in its closer view
    // Past the cell of a species with no further levels: its own sentence, where they would be. A narrow screen has it in the Scale's list alone (`railNote`): over the picture it lay on the cell.
    if (zoneOf("beyond")) note("beyond", { text: this.species.no_further_levels, anchor: new THREE.Vector3(0, 0, R * 1.9 * u), priority: 290, roomy: true });
    this.flux.label(labels); // what the picture says of the flux it shows
  }

  goToScale(id, immediate = false) {
    this.showNow?.();
    this.settleSize(true);
    if (id === MACHINE_STOP) {
      if (!this.machine?.open || this.machine?.leaving) this.machine?.lookCloser(null)?.then((shown) => shown && this.onShown?.(this.machine?.entry && `machine:${this.machine?.entry.id}`));
      return;
    }
    const stop = id === ORGANELLE ? this.living?.organelle() : this.currentStops.find((item) => item.id === id);
    if (!stop) return;
    if (id === "tissue") this.sheetAhead?.first();
    const view = this.stopView(stop);
    this.stood = { id, view };
    // Out of a machine's closer view: the camera flies there, and the cell comes back as it goes.
    if (this.machine?.open && !this.machine?.leaving) {
      this.stage.rig.limits.minDistance = 0.03 * Math.min(1, this.u);
      this.machine?.leave(immediate ? null : view);
      if (immediate) this.stage.rig.setView(view);
      this.fades(true);
      return;
    }
    this.stage.rig.limits.minDistance = 0.03 * Math.min(1, this.u);
    if (immediate) this.stage.rig.setView(view);
    else this.stage.rig.flyTo(view, this.living ? takes(this.stage.rig.distance, view.distance) : 1700);
    this.fades(true);
  }

  setSelection(id) {
    this.selected = id && this.has(id) ? id : null;
    this.living?.choose(this.selected);
    this.refresh();
  }

  setHover(id) {
    const next = id && this.has(id) ? id : null;
    if (next === this.hovered) return;
    this.hovered = next;
    this.refresh();
  }

  setIsolate(status) {
    this.isolate = status || null;
    this.refresh();
  }

  setTogether(groupId) {
    this.together = groupId || null;
    this.refresh();
    this.onChrome?.();
  }

  /** "biology": each kind of part has its own colour. "status": colour shows status, as in the engine lens. */
  setColourBy(mode) {
    this.showNow?.();
    const by = mode === "status" ? "status" : "biology";
    const change = () => {
      this.colourAsked = null;
      this.colourBy = by;
      if (this.active && this.finery.row) this.redress(); // off before a planned part takes its sketch's surface
      if (this.active) this.dress(); // filmic light is for natural colours only
      this.applyPalette(this.stage.palette);
      if (this.active) this.redress();
      this.onChrome?.();
    };
    // Above Standard the cell's dress goes and comes with the colours it is made for: from one picture to the other, as a level changes,
    // once what the other needs is made. The page's switch says at once what was asked for.
    if (this.active && CELL_LEVELS[this.stage.level] && (by !== this.colourBy || this.colourAsked)) {
      this.colourAsked = by === this.colourBy ? null : by; // asked back before it was made: the picture that stands is the one
      this.stage.changeWhenMade(this.colourAsked && change);
      this.onChrome?.();
    } else change();
  }

  /** The colours asked for last, taken without a picture between: the view is left before what they need was made. */
  settleColours() {
    if (!this.colourAsked) return;
    [this.colourBy, this.colourAsked] = [this.colourAsked, null];
    this.stage.changeWhenMade(null);
    this.applyPalette(this.stage.palette);
  }

  setSizeMode(mode) {
    if (!this.modes.includes(mode) || mode === (this.sizeAsked ?? this.sizeMode)) return;
    if (!this.built) return void (this.sizeMode = mode);
    this.showNow?.();
    const back = mode === this.sizeMode; // before the other was there: the picture that stands is the one
    if (!back && !(this.unmade && this.active && !this.stage.rig.instant)) return this.takeSize(mode);
    this.askSize(back ? null : mode);
    this.onChrome?.();
  }

  takeSize(mode) {
    const atMolecule = this.activeStop === "molecule";
    this.finishSize();
    this.sizeMode = mode;
    if (this.active) {
      this.redress();
      this.buildLabels();
      // The close-up differs by a factor of about a hundred between the modes: go to the new one.
      if (atMolecule) this.goToScale("molecule");
    }
    this.fades(true);
    this.refresh();
    this.onChrome?.();
  }

  /** Whether a part keeps its colours: all but the chosen one step back, unless it was chosen by one of its molecules, which is followed through the whole cell. */
  lit(entity) {
    if (this.selected && !this.living?.marked && entity.kind === "capability" && entity.id !== this.selected && this.model.get(this.selected)?.kind === "capability") return false;
    if (this.isolate && entity.status !== this.isolate) return false;
    if (this.together && entity.kind === "capability" && !(entity.runs_in || []).includes(this.together)) return false;
    return true;
  }

  refresh() {
    if (this.held) return; // all of it is done as the new picture comes
    for (const [id, parts] of this.byEntity) {
      const lit = this.lit(parts[0].entity);
      const hot = id === this.selected || id === this.hovered;
      for (const part of parts) {
        part.dim = !lit;
        part.hot = hot;
        part.look(Math.max(0, part.zone.fade), part.dim, part.hot);
        if (part.label) {
          part.label.boost = hot ? 1000 : 0;
          part.label.element.classList.toggle("is-dim", !lit);
          part.label.element.classList.toggle("is-focus", id === this.selected);
        }
      }
    }
    // Scenery that is chosen or under the pointer lights up a little, in its own neutral colour.
    for (const [id, materials] of this.sceneryLooks) {
      const hot = id === this.selected || id === this.hovered;
      for (const material of materials) material.emissive?.copy(material.color).multiplyScalar(hot ? 0.55 : 0);
    }
    this.flux.refresh(); // a chosen part shows its flux
    this.cells[this.sizeMode].crowd?.part?.stepBack();
    this.finery.casts(); // a part that steps back throws no shadow
    this.stage.invalidate();
  }

  focus(id) {
    this.showNow?.();
    this.settleSize(true);
    const entity = this.model.get(id);
    if (!entity) return;
    if (entity.kind === "scale") {
      const stop = this.currentStops.find((item) => item.entity?.id === id);
      if (stop) this.goToScale(stop.id);
      return;
    }
    const parts = (this.byEntity.get(id) || []).filter((part) => this.shows(part.zone));
    const part = parts.find((item) => item.anchor) || parts[0];
    if (!part) return;
    const zoneName = part.zone.name === "studs" || part.zone.name === "molecules" ? "cell" : part.zone.name;
    const view = this.stopView(this.currentStops.find((item) => item.zone === zoneName));
    if (zoneName === "cell" && part.anchor) {
      view.target = view.target.clone().lerp(part.anchor, 0.35);
      view.distance *= 0.86;
    }
    this.stage.rig.flyTo(view, 1300);
  }

  // ------------------------------------------------------------ fading between scales

  /** How much of a zone the camera is near enough, and far enough, to see: 0 to 1. */
  reachOf({ range }, distance = this.stage.rig.distance) {
    return (range.in ? smooth(range.in[0], range.in[1], distance) : 1) * (range.out ? 1 - smooth(range.out[0], range.out[1], distance) : 1);
  }

  fades(force = false) {
    if (this.held) return false;
    const rig = this.stage.rig;
    const distance = rig.distance, u = this.u;
    let changed = false;
    const dust = this.sizeMode === "real" ? smooth(...(this.dustRange || [0.5, 1.6]), distance) : 1;
    const ratio = this.stage.renderer.getPixelRatio(); // what of its dots is left to draw goes by it: another level, or another screen
    if (Math.abs(dust - this.dustFade) > 0.004 || ratio !== this.ratio) {
      Object.assign(this, { dustFade: dust, ratio });
      force = true;
    }
    // In a machine's closer view the cell gives way to the machine as the camera comes close (machine_view.js).
    const veil = this.machine?.veil(distance) ?? 0, { late } = this;
    for (const zone of this.zones) {
      const own = zone === this.machine?.zone;
      const fade = (own ? veil : (!this.shows(zone) ? 0 : late && zone.name === "cell" ? 1 : this.reachOf(zone)) * (1 - veil)) * (this.pictureWeight ?? 1);
      if (own) this.machine?.applyFade(fade, force);
      const stood = zone.name === "tissue" && this.sheet && this.standSheet(fade);
      const seen = fade > 0.01 && !(late && zone.name === "tissue");
      if (!force && !stood && zone.root.visible === seen && Math.abs(fade - zone.fade) < 0.004) continue;
      changed = true;
      zone.fade = fade;
      zone.root.visible = seen;
      showZone(zone, fade, this.dustFade, this.finery.inkOf(zone));
      for (const label of zone.labels) label.hidden = fade < 0.55 || !zone.root.visible;
    }
    // A living cell that stands until the sheet is made (`late`) stands without its names: they go where they would have gone.
    if (this.living && late) for (const zone of this.zones) if (zone.name === "cell" && zone.root.visible) for (const label of zone.labels) label.hidden = Math.min(zone.fade, this.reachOf(zone)) < 0.55;
    this.bodies.fades();
    if (this.active) this.finery.ground();
    this.machine?.watch(distance); // zoomed or flown out far enough, the closer view ends
    // Which stop are we nearest to, on a log scale?
    let nearest = this.activeStop, best = Infinity;
    for (const stop of this.currentStops) {
      const gap = Math.abs(Math.log(distance) - Math.log(this.stopView(stop).distance));
      if (gap < best) {
        best = gap;
        nearest = stop.id;
      }
    }
    const road = this.living && rig.road?.(), mark = road ? road.nearest(distance) : null; // a living cell's road has a mark of its own among them
    if (nearest !== this.activeStop || mark !== (this.mark ?? null)) {
      this.activeStop = nearest;
      this.mark = mark;
      this.onChrome?.();
    }
    if (road) this.living.knob?.follow();
    // Contact shade is worked out only while something solid is near enough to show it, and its
    // reach follows the camera when it comes close.
    if (this.active) {
      const near = this.zones.some((zone) => zone.name !== "organ" && zone.name !== "organism" && zone.name !== "beyond" && zone.fade > 0.02) || this.bodies.solid;
      const reach = this.reachNow();
      if (near !== this.near || Math.abs(reach - this.reach) > 0.04 * this.reach) {
        this.near = near;
        this.dress();
      }
    }
    // The camera may come close at the cut edge, but looking at the middle of the cell it stays outside.
    const atEdge = 1 - smooth(0.3, 2.8, this.cells[this.sizeMode].shape.depth({ x: rig.target.x / u, z: rig.target.z / u }));
    // In a machine's closer view the camera may come as close as the machine asks (machine_view.js).
    // There it comes as close as 0.03 units, but never kept farther than the membrane's close-up drawn to scale stands: that
    // stop is in nanometres whatever the cell's size, so a cell many times the reference's (an egg a millimetre across) can
    // still be seen close (closestApproach).
    const least = (R + 6) * u * (1 - atEdge) + this.closestApproach() * atEdge, led = this.living?.led(least, distance); // an eye that went with a molecule is not thrown out again
    rig.limits.minDistance = this.machine?.open ? LEAST_DISTANCE : led || road?.holds(rig.target, distance) ? this.closestApproach() : least;
    return changed;
  }

  update(dt, time, real = dt) {
    if (this.living) this.living.alone = false;
    if (this.held?.stands()) return false;
    this.showNow?.();
    if (this.sizeAsked) this.settleSize();
    // A species' stages: the plain change under way, and a run's span playing on the strip.
    const staging = this.change ? this.stepChange(real) : (this.lifetime?.update(real) ?? false);
    const playing = this.stagePlayer?.playing ? this.stagePlayer.tick(real) : false;
    // While its proteins are put in their places the cell stands in its first picture, unless the camera moves: they are there in half the time.
    const coming = Boolean(this.crowdDue), stands = Boolean(this.crowdAhead && this.crowdDue?.pieces), growing = coming && this.aheadOfCrowd();
    const changed = this.fades() || (this.bodies?.update(real) ?? false) || staging || playing || growing;
    const turning = this.machine?.update(dt, time, real) ?? false; // a machine's rotor turns by the time that really passed
    const flowing = this.flux.frame() || turning; // beads keep their own time
    // A flux, a run or a machine's closer view began or ended. What says something comes at once; the look comes back once it is made.
    if (this.finery?.due && !this.finery.wanted) this.stage.fadeOver(() => this.redress());
    else if (this.finery?.due && !this.stage.asked) this.stage.changeWhenMade(() => this.redress());
    else {
      if (this.unmade && (!coming || this.sizeAsked)) this.aheadOfSize();
      if (this.sheet) this.aheadOfSheet();
    }
    if (this.cells[this.sizeMode].crowd?.part?.follow()) this.onChrome?.(); // its proteins by kind: what their colour says, and whether its key stands (after the lines above, which begin a fade from the picture as it was)
    const near = this.zones.some((zone) => zone.mode === this.sizeMode && zone.fade > 0.02);
    if (!near || stands) return changed || flowing;
    // A picture that stands: all that the cell moves by itself is in its first place, and the page rests. So does a living cell, which has a pose of its own for it, below.
    if (this.still && !(this.stage.rig.instant && this.living?.stands)) {
      this.animate(0.35);
      return changed;
    }
    if (this.living?.step(real)) {
      this.animate(this.clock, this.resting ?? 0.35); // nothing moves by itself: all of it stands, and the page rests
      return changed || flowing;
    }
    if (this.living) this.living.alone = !changed && !flowing;
    this.clock += dt / 1000;
    // The cell's own tokens keep a clock of their own: it runs at rest, and holds while any flux shows or the picture
    // is a still one, so that nothing jumps when a part is chosen and they move on from where they stood.
    this.resting ??= 0.35;
    if (!this.flux.flowing && !this.flux.still()) this.resting += dt / 1000;
    this.animate(this.clock, this.resting);
    return true;
  }

  /**
   * The drops where water crosses, the signals that leave and the ions in the close-up's channel
   * are the bodies of their parts, and at rest they move as they always did (the user, 16
   * November 2026: "bring motion back"). Their motion is the picture's own, not a measured
   * flow, and the Flux legend says so (layers/cellflux.js). They stand where they stood for a
   * visitor who asked for less motion, and hold still while any flux shows; while the flux of
   * their part shows they give way to its beads, which are a layer's: drawn out of the look,
   * marked to glow, and holding the look's own motion still. The cages turn in place. The look's
   * motion is not here: the crowd's drift and the membrane's shimmer live in the materials
   * (core/materials.js) and have no direction.
   */
  animate(time, resting = time, cell = this.cells[this.sizeMode]) {
    if (this.living?.roaming && cell === this.cells[this.sizeMode]) return; // in a living cell they go about by chance, with the rest that is loose (cell_living.js)
    const rest = resting, water = !this.flux.takes("water"), leaving = !this.flux.takes("secretion"), crossing = !this.flux.takes("channels");
    for (const stream of cell.streams) {
      stream.drops.forEach((drop, index) => {
        drop.visible = water;
        const t = (rest * 0.2 + index / stream.drops.length) % 1;
        const offset = stream.inward ? stream.reach - t * stream.reach * 1.9 : -stream.reach * 0.9 + t * stream.reach * 1.9;
        drop.position.copy(stream.at(offset));
        drop.scale.setScalar(0.55 + 0.45 * Math.sin(Math.PI * t));
      });
    }
    cell.signals.forEach((bead, index) => {
      bead.visible = leaving;
      const t = (rest * 0.08 + index / cell.signals.length) % 1;
      bead.position.copy(cell.signalPath(t));
      bead.scale.setScalar(0.5 + 0.7 * Math.sin(Math.PI * Math.min(1, t * 1.15)));
    });
    cell.cages.forEach((cage, index) => cage.rotation.set(time * 0.22 + index, time * 0.35 + index * 2, 0));
    cell.molecule.ions.forEach((ion, index) => {
      ion.visible = crossing;
      const t = (rest * 0.3 + index / cell.molecule.ions.length) % 1;
      ion.position.copy(cell.molecule.ionPath(t));
    });
  }

  applyPalette(palette) {
    if (this.held) return this.showNow();
    const { activeStop } = this;
    this.painted = palette;
    this.machine?.applyPalette(palette);
    for (const zone of this.zones) colourZone(zone, palette, this.colourBy);
    this.bodies.tint(palette.dark);
    if (this.active) this.light();
    this.refresh();
    this.fades(true);
    if (!this.active) this.activeStop = activeStop; // while another view is shown the camera is that one's, and says nothing of where this one was left
  }

  dispose() {
    this.machine?.clear();
    this.flux.dispose();
    this.stopLook();
    this.stopLevel?.();
    this.stopQuality?.();
    this.lifetime?.dispose();
    this.leaveSheet();
    this.leaveSize();
    this.sizeWait?.end();
    this.letGo();
    this.sheetFinery.strip();
    this.finery.strip();
    this.bodies.dispose();
    this.living?.field.dispose();
    this.trial?.dispose();
    disposeTree(this.root);
  }
}
