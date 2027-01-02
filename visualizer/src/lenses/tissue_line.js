// The gap-junction example's tumour tissue, in the Experiments tab (src/ui/viewer.js, showPart; the example opens on
// it): the runs in view under one clock, each a tissue of cells drawn as the Experiments view draws a run's cells
// (src/layers/sheet.js: each cell a flat prism of its polygon, standing where the run's view places it), the tumour
// outlined, each cell coloured by the quantity the experiment's driver states beside the run (miR200 minus Zeb
// mRNA) on a scale broken at its criterion's thresholds, with three dots on it, its saved amounts of the switch's
// three molecules; between two cells the junction, and through it, as the page's beads, the miR200 the run
// saved as carried there (src/layers/marks/stream.js, the Transfers layer's own drawing). Beside each tissue its whole
// run as a space-time map, with the clock across it.
//
// The clock follows the action (src/replay/tissue_play.js): each stated state change of the runs in view is held on
// the screen, the hours between pass quickly; the timeline's marks are the changes, each named, and a changed cell is
// ringed and named while its record shows. With less motion nothing plays by itself.
//
// It shows what the runs saved and what the driver states: nothing is interpolated, no state is read from a colour, no
// count and no front is worked out. A cell's state is the driver's, in the driver's word. A pick an engine check
// refused stands in its place in the parameter's order, named, with nothing drawn in it.

import * as THREE from "../three.js";
import { disposeTree } from "../core/stage.js";
import { loadRun, loadPart } from "../replay/source.js";
import { Player } from "../replay/player.js";
import { Catalogue, RUN } from "../replay/catalogue.js";
import { clock, duration, number, reading, unitSign } from "../replay/format.js";
import { lineOf, unionClock, Breaks, rangeOf, timeAxis, bands, TIME_SCALES, partsOf } from "../replay/tissue_line.js";
import { changesOf, Schedule, followBase, marksOf, FOLLOW, DWELL } from "../replay/tissue_play.js";
import { buildCells } from "../layers/sheet.js";
import { worldOf } from "../layers/world.js";
import { paint } from "../layers/marks/tint.js";
import { raise } from "../layers/marks/relief.js";
import { MARKS } from "../layers/marks/index.js";
import { declared } from "../layers/records.js";
import { readTissueColours } from "../ui/tissue_styles.js";
import { mountPartStyles } from "../ui/tissue_part.js";
import { experimentCredit, paperUrl } from "../ui/experiment_paper.js";
import { h, svg } from "../ui/dom.js";
import { isPhone } from "../core/border.js";

export const CELL_ID = "tissue:"; // a cell of a run: `tissue:<arm>:<cell index>`
const PITCH = 10; // the scene's unit is the view's micrometre; where a view gives no geometry, cells stand 10 apart
const POLAR = 1e-4; // the camera's tilt from straight down: the tissues seen from straight above, their rows level
const SHEET_LEAST = 84; // on a phone, how wide a sheet is drawn at the least before words over it or the line beside give way, in pixels (nine cells of nine)
const LOW = 540; // a window no taller than this is a phone held sideways: the room goes to the cells, and the key and the maps are left to the legend and the card
const LOWEST = 350; // a small phone held sideways with its browser's own bar on it (styles.js has the same height)
const BESIDE = 0.5; // a group beside the part's own tissues is drawn this much smaller: the part's own come first
const lower = (text) => (text ? text.charAt(0).toLowerCase() + text.slice(1) : "");

/** The lens for a part of an example, with its styles mounted once (the page's tokens and the viewer's shadow rules). */
export function makeTissueLens(stage, model, labels, partId, { root = null, document = globalThis.document, back = null, open = null } = {}) {
  mountPartStyles(root, document);
  return new TissueLineLens(stage, model, labels, partId, { back, open });
}

export class TissueLineLens {
  constructor(stage, model, labels, partId, { back = null, open = null } = {}) {
    this.id = "experiments";
    this.open = open; // shows another part of the example in this one's place (src/ui/viewer.js, showPart)
    this.back = back; // gives the tab to the example's networks (src/ui/viewer.js, showExample), from the card's own button
    this.partId = partId;
    this.stage = stage;
    this.model = model;
    this.labels = labels;
    this.catalogue = new Catalogue(model.raw.replays);
    this.line = lineOf(model.raw.replays, partId);
    this.paper = this.catalogue.experiments.get(this.line?.entry.part_of)?.paper;
    this.player = new Player();
    this.root = new THREE.Group();
    this.root.name = "tissue";
    this.wantsLeftRoom = true; // framed in the room the cards on the left leave it (src/ui/viewer.js, renderPanel)
    this.active = false;
    this.loading = true;
    this.error = null;
    this.runs = []; // [{ group, slot, run, record, states, amounts, moved, routes, cells, lined }]
    this.groups = []; // the part's own tissues, and a part beside them (groupsOf)
    this.blocks = []; // each group as laid out (build)
    this.changes = [];
    this.marks = [];
    this.scale = TIME_SCALES[0][0];
    this.selected = null; // { arm, cell }
    this.hovered = null;
    this.panel = null;
    this.autoplayed = false;
    this.colours = readTissueColours(stage?.host);
    this.ink = new THREE.Color();
    this.soft = new THREE.Color();
    this.player.addEventListener("time", () => {
      this.draw();
      this.stage?.invalidate();
    });
    this.player.addEventListener("state", () => {
      for (const piece of this.pieces?.values() || []) piece.stream?.retime();
      this.draw();
      this.onChrome?.();
      this.stage?.invalidate();
    });
    this.ready = this.load();
  }

  // ------------------------------------------------------------ the runs

  /**
   * The tissues this view draws: the part's own runs, and, where its entry puts another part beside it (`tissue.beside`,
   * the picture's choice), that part's runs under them, with its own words. Each { id, line, front, role, caption }.
   */
  groupsOf() {
    if (!this.line) return [];
    const tissue = this.line.entry.tissue || {};
    const groups = [{ id: this.line.id, line: this.line, front: tissue.front, role: "main", caption: tissue.caption || null }];
    const beside = tissue.beside;
    // The part beside, read from the catalogue once: its slots stay the same objects from one load to the next, so that an
    // arm fetched before is found again (with every arm in view, or back to the picture's choice).
    if (beside?.part && this.besideOf?.id !== beside.part) this.besideOf = { id: beside.part, line: lineOf(this.model.raw.replays, beside.part) };
    const other = beside?.part ? this.besideOf.line : null;
    if (other) groups.push({ id: other.id, line: other, front: beside.front, everyFront: beside.every_arm_front || null, role: "beside", caption: beside.says || other.short, frontSays: beside.front_says || null, everySays: beside.every_arm_says || null });
    return groups;
  }

  /** The example's other part whose entry gives a caption of its own (the sheet, from the line), to open from the picture; null where none. */
  door() {
    if (typeof this.open !== "function" || !this.line) return null;
    return partsOf(this.model.raw.replays, this.line.entry.part_of).find((part) => part.id !== this.line.id && part.tissue?.caption) || null;
  }

  /** A group's arms in view: those its entry puts in front (the picture's choice), unless the visitor asked for all. */
  armsInView(group) {
    const all = this.slotsOf(group).filter((slot) => slot.kind === "run").map((slot) => slot.arm);
    // With every arm of the part in view, a group beside it keeps the arms its entry names for that (`every_arm_front`: the
    // line's x2 beside the six sheets), so that it stays in sight; none where it names none.
    if (this.everyArm && group.role === "beside") return all.filter((arm) => (group.everyFront || []).includes(arm));
    return this.everyArm || !Array.isArray(group.front) || !group.front.length ? all : all.filter((arm) => group.front.includes(arm));
  }

  /** Whether some group shows fewer arms than it has: the card then offers them all. */
  someLeftOut() {
    return this.groups.some((group) => Array.isArray(group.front) && group.front.length && group.front.length < group.line.runs.length);
  }

  /**
   * A group's slots as drawn: its own, with one taken by a coupling the walk brought in (`this.walk`: { replace, slot },
   * in the part's own group only).
   */
  slotsOf(group) {
    if (group.role !== "main" || !this.walk) return group.line.slots;
    return group.line.slots.map((slot) => (slot.arm === this.walk.replace ? this.walk.slot : slot));
  }

  /** The walk's part (the entry's `tissue.walk`: the ladder), as the catalogue holds it; null where none. */
  walkLine() {
    const part = this.line?.entry.tissue?.walk?.part;
    if (!part) return null;
    this.walkOf ??= lineOf(this.model.raw.replays, part);
    return this.walkOf;
  }

  /**
   * Bring a coupling's run into the line's rows in place of the row nearest it (by D, on a log scale; D = 0 nearest the
   * smallest), or, for one of the line's own, the line's own rows again. The run is fetched as it comes in.
   */
  walkTo(arm) {
    const own = this.line.runs.find((slot) => slot.arm === arm);
    const brought = !own && this.walkLine()?.runs.find((slot) => slot.arm === arm);
    if (own || !brought) {
      if (!this.walk) return;
      this.walk = null;
    } else {
      const at = (value) => (value > 0 ? Math.log10(value) : -Infinity);
      const ranked = [...this.line.runs].sort((a, b) => Math.abs(at(a.value) - at(brought.value)) - Math.abs(at(b.value) - at(brought.value)));
      this.walk = { replace: ranked[0].arm, slot: brought };
    }
    this.loading = true;
    this.onChrome?.();
    this.ready = this.load().then(() => {
      if (this.active) this.enter();
    });
  }

  /** Show every arm, or only those in front: the arms not yet loaded are fetched as they come into view. */
  setEveryArm(on) {
    if (Boolean(on) === Boolean(this.everyArm)) return;
    this.everyArm = Boolean(on);
    this.loading = true;
    this.onChrome?.();
    this.ready = this.load().then(() => {
      if (this.active) this.enter();
    });
  }

  async load() {
    try {
      if (!this.line) throw new Error(`the catalogue has no tissue called ${this.partId}`);
      this.loaded ??= new Map();
      const concentrations = (run) => [...run.records.values()].filter((item) => item.stated?.format === "cells.experiment_quantity@1" && item.set === "cell" && item.axes.length === 2);
      const wanted = (group) => [group.line.entry.opens?.record].flat().filter((id) => typeof id === "string");
      // Each arm in view, fetched once: its run, and of its records in files of their own only what the tissue draws.
      const open = async (group, slot) => {
        const key = `${group.id}/${slot.arm}`;
        if (this.loaded.has(key)) return Object.assign(this.loaded.get(key), { group, slot });
        const run = await loadRun(slot.row);
        const record = wanted(group).map((id) => run.records.get(id)).find((item) => item && item.set === "cell" && item.marks?.length);
        if (!record) throw new Error(`the run ${slot.arm} has no stated quantity with a criterion to colour its cells by`);
        const species = speciesWords(group.line);
        const stated = concentrations(run);
        const want = [...(stated.length ? [] : species.map((item) => `amount.${item.id}`)), ...species.map((item) => `passive_transferred.${item.id}`)];
        for (const part of new Set(want.map((id) => run.pending.get(id)?.part).filter(Boolean))) await loadPart(run, part);
        // The switch's three molecules: the concentrations the driver states beside the run (µM), else the run's saved amounts.
        const amounts = stated.length ? stated.map((item) => ({ id: item.id, label: headOf(item.label), record: item, stated: true })) : species.map((item) => ({ ...item, record: run.records.get(`amount.${item.id}`) || null }));
        const moved = species.map((item) => run.records.get(`passive_transferred.${item.id}`)).find((item) => item && !allStill(run, item)) || null;
        const cells = cellsOf(run);
        const item = { group, slot, run, record, states: record.states ? run.records.get(record.states) || null : null, amounts, moved, routes: Boolean(run.sets.get("passive_route")), cells, lined: isLine(run) };
        this.loaded.set(key, item);
        return item;
      };
      this.groups = this.groupsOf();
      const opened = await Promise.all(this.groups.flatMap((group) => this.slotsOf(group).filter((slot) => slot.kind === "run" && this.armsInView(group).includes(slot.arm)).map((slot) => open(group, slot))));
      const arms = opened.map((item) => item.slot.arm);
      if (new Set(arms).size !== arms.length) throw new Error("two runs in view have the same arm");
      this.runs = opened;
      // One clock for the runs in view: the union of their saved times (each shows its own record at or before it, and
      // a run that ended before the clock shows its last record, said so on the picture).
      this.clock = unionClock(this.runs.map((item) => item.run));
      const { low, high } = rangeOf(this.runs.map((item) => item.record));
      this.breaks = new Breaks(this.runs[0].record.marks, low, high, this.colours);
      // The play: the union of the stated changes of the runs in view, and the clock that follows it. A line's cell is
      // named by its number along the line, a sheet's by the run's own id.
      this.changes = changesOf(this.runs.map((item) => ({ arm: item.slot.arm, label: item.slot.short, run: item.run, states: item.states, naming: item.lined ? "number" : "id" })));
      this.schedule = new Schedule(this.clock.t, this.changes);
      this.marks = marksOf(this.changes);
      // Each molecule's dots reach their full size at its largest amount in the runs in view (the records' own ranges).
      const molecules = [...new Set(this.runs.flatMap((item) => item.amounts.map((amount) => amount.id)))];
      this.most = Object.fromEntries(molecules.map((id) => [id, Math.max(1e-30, ...this.runs.map((item) => item.amounts.find((amount) => amount.id === id)?.record?.range?.[1] ?? 0))]));
      this.player.load(this.clockOf());
      if (Number.isFinite(this.pendingTime)) this.player.seek(this.pendingTime);
      this.pendingTime = null;
      this.loading = false;
      this.build();
      if (this.active) this.enter();
      this.onChrome?.();
      this.onPanel?.();
    } catch (error) {
      this.loading = false;
      this.error = String(error?.message || error);
      this.onChrome?.();
    }
    // `ready` resolves to nothing, as every view's does (a check that waits on it through a debugger brings it back).
  }

  /** The clock the page's timeline and the player keep: the first run's times, with the play's schedule and its marks. */
  clockOf() {
    const run = this.runs[0].run, marks = this.marks, base = followBase(this.schedule);
    const clockRun = Object.create(this.clock);
    Object.assign(clockRun, {
      id: `${this.partId}--clock`,
      timeBase: base,
      events: marks.map((mark) => ({ time: mark.time, label: mark.label })),
      eventsBy: (time) => marks.filter((mark) => mark.time <= time + 5e-4).length,
      validity: null,
      isValid: () => true,
      info: { ...run.info, judged_s: null },
    });
    return clockRun;
  }

  /** The run's seconds that pass each second of watching now: the play's where it follows the changes, else the speed chosen. */
  rate() {
    return this.player.speed === FOLLOW ? this.schedule.rateAt(this.player.time) : this.player.speed;
  }

  /** The maps' time axis: logarithmic about a two-hundredth of the run (the picture's choice), or even. */
  axis() {
    return timeAxis(this.clock.start, this.clock.end, { scale: this.scale, step: (this.clock.end - this.clock.start) / 200 });
  }

  // ------------------------------------------------------------ layout and drawing

  /** Whether the window is a phone's held upright: held sideways, a small one (from 640 px, as styles.js has it) is laid out as every low window is. */
  upright() {
    const { width, height } = this.stage;
    return isPhone(width) && !(width >= 640 && height <= LOW);
  }

  /** The arm drawn alone: a chosen cell's, while its panel stands beside the picture on a small phone held sideways, which leaves no room for the others; else null. */
  alone() {
    return this.selected && isPhone(this.stage.width) && !this.upright() && this.stage.insets?.right > 0 ? this.selected.arm : null;
  }

  /** The room the picture has: the stage less the cards on the left, a panel or chart on the right, the bar above and the timeline below. */
  room() {
    const { stage } = this;
    const narrow = this.upright();
    // The page leaves room at the left and the right only on a wide window (src/ui/viewer.js, renderPanel).
    // On a narrow window the panel's sheet lies over the picture's foot: the layout keeps the room it had without it.
    // With a panel beside a small phone's picture, a chosen cell's tissue has what is left; without one the layout keeps its room.
    const small = isPhone(stage.width) && !narrow, only = this.alone();
    const right = small && !only ? 0 : stage.insets?.right || 0, bottom = narrow ? 0 : stage.insets?.bottom || 0, left = narrow ? 0 : only ? (stage.height > LOWEST ? 108 : 0) : stage.insets?.left || 0; // beside the legend's title, which stands there but in the lowest window (styles.js)
    // On a phone's page the folded card's line stands under the bar, however the phone is held.
    const top = isPhone(stage.width) ? 116 : 70, foot = (narrow ? 180 : small ? 89 : 104) + (stage.edges?.bottom || 0), margin = only ? 8 : narrow ? 10 : 16;
    return { width: Math.max(120, stage.width - left - (narrow ? 0 : right) - 2 * margin), height: Math.max(120, stage.height - top - foot - bottom), top, foot, left, right, bottom, margin, narrow };
  }

  /**
   * Lay the tissues out in the room the page leaves the picture, seen from straight above, so that every name has its own
   * place and none lies on a cell or on another name. The names are measured first (their size is the page's, in
   * pixels, whatever the picture's scale); then the scale is the largest at which the tissues and their names fit the
   * room; then each thing stands where the layout puts it, a pixel being 1/scale of the scene's unit. Groups stand one
   * under the other: the part's own tissues, then a group beside them (smaller). Lines stand one above the other, each
   * with its whole run as a map beside it (under it on a narrow window); sheets stand three to a row.
   */
  /** The part's standing, in its record's own words ("Development work, not judged."), where its entry says it; else null. */
  standing() {
    return (this.line?.entry?.tissue?.says || []).find((words) => /^Development work, not judged\.$/.test(words)) || null;
  }

  build() {
    this.dropPieces();
    this.labels.clear();
    this.tags = null;
    disposeTree(this.root);
    this.root.clear();
    if (!this.runs.length || !this.active) return;
    const narrow = this.upright(), low = !narrow && this.stage.width < 1280 && this.stage.height <= LOW;
    this.narrow = narrow;
    const only = (this.only = this.alone());
    // In the lowest window the words that the card holds too give way to the cells.
    const lowest = low && isPhone(this.stage.width) && this.stage.height <= LOWEST;
    this.leftToLegend = []; // what a run past its record's end shows, where its words found no room on the picture
    const palette = this.stage?.palette || {};
    this.ink.set(palette.fg || "#12283a");
    this.soft.set(palette.muted || "#566878");
    this.axisNow = this.axis();
    const bandsOf = (run) => bands(Array.from(run.t), this.axisNow);
    this.pieces = new Map();
    const frameColour = new THREE.Color(this.colours.frame);
    const room = this.room();
    // A little short of the room: the camera's fit may leave a hair less than it.
    const roomWidth = room.width * 0.97, roomHeight = room.height * 0.97;
    const tags = (this.tags = { chosen: null, changes: [], changeKey: null, ended: [], caption: null, made: [] });
    const made = (kind, parts, { maxWidth = null, title = null } = {}) => {
      const label = this.labels.add({ text: "", anchor: new THREE.Vector3(), kind, priority: 9, lift: 0 });
      label.element.replaceChildren(...parts.filter((part) => part !== null && part !== undefined && part !== ""));
      if (title) label.element.title = title;
      label.boost = 1000;
      tags.made.push(label);
      fit(label, maxWidth);
      return label;
    };
    const fit = (label, maxWidth) => {
      label.element.style.maxWidth = maxWidth ? `${Math.max(40, Math.floor(maxWidth))}px` : "";
      label.width = label.element.offsetWidth;
      label.height = label.element.offsetHeight;
    };
    const line = (words, kind = "") => h("span", { class: `tissue-line${kind ? ` ${kind}` : ""}` }, words);

    // The tissues, built at the scene's origin; placed when the layout is known.
    const blocks = [];
    for (const group of this.groups) {
      const rows = this.slotsOf(group)
        .filter((slot) => !only || slot.arm === only)
        .filter((slot) => (slot.kind === "refused" ? group.role === "main" : this.runs.some((item) => item.slot === slot)))
        .map((slot) => {
          if (slot.kind === "refused") return { slot, group };
          const item = this.runs.find((run) => run.slot === slot);
          const sheet = buildCells(item.run, { pick: (k) => `${CELL_ID}${slot.arm}:${k}` });
          const thick = 0.34 * sheet.pitch;
          raise(sheet, () => thick);
          const across = 2 * sheet.extent, deep = 2 * Math.max(...sheet.cells.map((cell) => Math.abs(cell.centre[1]) + cell.radius));
          return { slot, group, item, sheet, thick, across, deep };
        });
      if (!rows.some((row) => row.sheet)) continue;
      const lined = rows.filter((row) => row.sheet).every((row) => row.item.lined);
      blocks.push({ group, rows, lined, role: group.role, scale: group.role === "beside" ? BESIDE : 1 });
    }

    // The names, measured. A line: its value and place, and its end words (and no routes); a sheet: its place, and its
    // value in small type where it fits, over it, and its end words under it; a group's words over it.
    const placeSays = this.line.entry.tissue?.place_says;
    // The model's source, in few words (its venue and its authors, the link to it): on the picture at every size, where the
    // layout below finds it room. Its full title is in the card's sources.
    const creditWords = experimentCredit(this.paper);
    const credit = creditWords ? made("tissue-credit", [creditWords]) : null;
    for (const block of blocks) {
      const { group } = block;
      if (block.role === "main" && group.caption) block.caption = made("tissue-caption", [((only || lowest) && this.standing()) || group.caption], { maxWidth: Math.min(roomWidth - (isPhone(this.stage.width) && low && !only ? 140 : 0), 640) }); // on a small phone held sideways the source stands beside it, in a column
      else if (block.role === "main" && (this.door() || this.standing())) {
        // From the line: the sheet's door, small, at the picture's top right (its caption is in the card's block). Where the
        // bar's stamp may not show the line's standing (it is hidden on a phone, and shortened under its first words on a
        // window under 1024 px), the picture says it on the same line, in the record's own words.
        const other = only || lowest ? null : this.door();
        const standing = this.stage.width < 1024 ? this.standing() : null;
        // While the walk has a coupling of the ladder in the line's rows, the way back to the line's own four stands here too.
        const restore = !only && this.walk && group.line.entry.tissue?.walk?.restore;
        block.door = made(
          "tissue-door",
          [
            standing ? h("span", { class: "tissue-standing" }, standing) : null,
            restore ? h("button", { class: "tissue-back tissue-walk-restore", type: "button", onclick: () => this.walkTo(this.line.runs[0].arm) }, restore) : null,
            other ? h("button", { class: "tissue-back tissue-door-button", type: "button", dataset: { part: other.id }, onclick: () => this.open(other.id) }, other.short || other.label) : null,
          ],
          { title: other ? other.tissue.caption : null, maxWidth: roomWidth }
        );
        // The note's question, the line a newcomer needs first, as the picture's head line with its source as the card
        // gives it: left of the door on a wide window, over it on a narrow one (where the room allows: layout below).
        const asked = group.line.entry.tissue?.intro?.items?.[0];
        if (asked && block.lined) block.question = made("tissue-question", [asked.says, " ", this.sourceLink(asked)], { maxWidth: narrow ? roomWidth : Math.max(240, roomWidth - block.door.width - 24) });
      } else if (block.role === "beside") block.caption = made("tissue-group", [group.caption], { maxWidth: roomWidth });
      // Over a sheet's grid, once: what x2 is (the record's words), and where its own threshold lies (the dashed line).
      if (!block.lined && block.role === "main") {
        const bracket = group.line.entry.tissue?.bracket;
        const shown = (bracket?.between || []).every((arm) => block.rows.some((row) => row.slot.arm === arm && row.sheet));
        // On a narrow window, in one sentence.
        const over = narrow
          ? [[placeSays ? `Places against x2, ${placeSays}` : null, bracket && shown ? `the dashed line: ${lower(bracket.says)}` : null].filter(Boolean).join("; ").replace(/\s*\(section [\d.]+\)$/, "") + " (section 7.6)."].filter((words) => words.length > 14)
          : [placeSays ? `Each place is against x2, ${placeSays} (section 7.6).` : null, bracket && shown ? `The dashed line: ${lower(bracket.says)}.` : null].filter(Boolean);
        // The sheets' records end before the clock's (at 2,000 s): past that, each shows its last record, said once here.
        const ends = [...new Set(block.rows.filter((row) => row.sheet && row.item.run.end < this.clock.end - 1e-6).map((row) => row.item.run.end))];
        const early = ends.length === 1 ? `Past ${clock(ends[0])} each sheet shows its last record: its run's record ends there.` : null;
        block.early = early;
        if (only && early) this.leftToLegend.push(early);
        else if (!only && (over.length || early)) {
          // On a narrow window the words for after the sheets' end take the place of the words over them (one box, the
          // larger of the two), not a second row kept empty until then.
          block.over = made(`tissue-over${narrow && early ? " is-overlaid" : ""}`, [...over.map((words) => line(words)), early ? line(early, "is-early") : null], { maxWidth: roomWidth });
          if (early) tags.ended.push({ tag: block.over, end: ends[0] });
        }
      }
      // A key over the part's own tissues, in sight on the picture: the three dots in a cell, and a bead (on a phone, over
      // a line; a sheet's phone screen has no room for it beside its caption, and the legend holds it).
      if (block.role === "main" && !(narrow && !block.lined) && !low) {
        const first = block.rows.find((row) => row.sheet)?.item;
        const molecules = (first?.amounts || []).filter((amount) => amount.record);
        const dot = (colour, kind = "") => h("span", { class: `tissue-key-dot${kind}`, style: `background:${colour}` });
        const parts = [];
        if (molecules.length) parts.push(h("span", { class: "tissue-key-item" }, ...molecules.map((amount, m) => dot(this.colours.molecules?.[m] || "#888888")), ` ${molecules.map((amount) => amount.label).join(", ")}${molecules[0].stated ? " (µM, as stated)" : ""}: a dot's area, its share of the largest`));
        if (this.runs.some((item) => item.moved)) parts.push(h("span", { class: "tissue-key-item" }, dot(this.streamColours().ionCss(), " is-bead"), ` a bead: ${speciesWords(group.line).find((item) => item.id === this.runs.find((run) => run.moved)?.moved.species)?.label || "what crosses"} carried across`));
        if (parts.length) block.key = made("tissue-key", parts, { maxWidth: roomWidth });
      }
      // On a wide window, the switch of the chosen cell (else the entry's own) under the tissues, where the room allows it
      // without making them smaller (layout below).
      if (block.role === "main" && !narrow) {
        const at = this.switchCell();
        const figure = at && this.switchFigure(at.item, at.k, "stage", { compact: true, title: `The switch of ${this.cellName(at.item, at.k)}${at.says ? `, ${at.says}` : ""}` });
        if (figure) block.switch = made("tissue-switch-label", [figure]);
        // And the walk (the line's couplings and its ladder's), pressed as the card's: as wide as the room leaves it beside the
        // switch (300 px and the 16 between them), 440 at the most.
        const walkWidth = Math.max(288, Math.min(440, Math.floor(roomWidth - 316)));
        const walk = this.walkFigure({ compact: walkWidth - 18 });
        if (walk) {
          block.walk = made("tissue-walk-label", [walk], { maxWidth: walkWidth });
          block.walk.element.style.pointerEvents = "auto";
        }
      }
      for (const row of block.rows) {
        const { slot } = row;
        if (!row.sheet) {
          row.head = made("tissue-refused", [`${slot.label} · ${lower(group.line.refusedWords)}`], { maxWidth: roomWidth });
          continue;
        }
        const quiet = !row.item.routes && group.line.entry.tissue?.no_routes ? group.line.entry.tissue.no_routes.replace(/^D = 0: /, "") : null;
        const early = block.lined && row.item.run.end < this.clock.end - 1e-6 ? `shows its last record (${clock(row.item.run.end)})` : null;
        if (block.lined) {
          // A line beside the part's own stands two to a row: on a narrow window its words wrap to half the room (one arm alone
          // has the whole width).
          const half = block.role === "beside" && narrow && block.rows.filter((other) => other.sheet).length > 1 ? (roomWidth - 24) / 2 : null;
          row.head = made(`tissue-head${half ? " is-wrap" : ""}`, [[slot.label, where(slot, block.role === "beside" ? null : placeSays)].filter(Boolean).join(" · ")], { maxWidth: half });
          row.end = !only && (slot.end || quiet || early) ? made(`tissue-end${half ? " is-wrap" : ""}`, [slot.end ? line(slot.end) : null, quiet ? line(quiet) : null, early ? line(early, "is-early") : null], { maxWidth: half }) : null;
        } else {
          row.head = made("tissue-head is-stacked", [line(where(slot, null) || slot.label, "is-place"), where(slot, null) ? line(slot.label, "is-value") : null]);
          // On a narrow window with more sheets than a row holds (every arm in view), their end words are left to the card
          // (each arm's row there gives them), so that the sheets and the line beside keep the room.
          const crowded = (narrow && block.rows.length > 3) || only || lowest;
          row.end = !crowded && (slot.end || quiet || early) ? made("tissue-end is-stacked", [slot.end ? line(slot.end) : null, quiet ? line(quiet) : null, early ? line(early, "is-early") : null]) : null;
        }
        if (row.end && early) tags.ended.push({ tag: row.end, end: row.item.run.end });
        row.early = early ? `${slot.label} ${early}` : null;
        if (only && block.lined && row.early) this.leftToLegend.push(row.early);
      }
    }
    // A change's name and a chosen cell's, as tall as they are drawn (each is made when it shows: placeTags).
    const sample = made("tissue-change", ["cell 25: M to X"]);
    const calloutHeight = sample.height;
    this.labels.remove(sample);
    tags.made.splice(tags.made.indexOf(sample), 1);
    const chosenHeight = calloutHeight;
    // Times down a map, as tall and as wide as the widest is drawn.
    let tickHeight = 0, tickWidth = 0;
    for (const words of new Set([...this.axisNow.ticks.map((tick) => tick.words), duration(this.axisNow.end - this.axisNow.start)])) {
      const sample = made("tissue-tick", [words]);
      tickHeight = Math.max(tickHeight, sample.height);
      tickWidth = Math.max(tickWidth, sample.width);
      this.labels.remove(sample);
      tags.made.splice(tags.made.indexOf(sample), 1);
    }

    /**
     * The layout at a scale (pixels for each of the scene's units, the part's own; a group beside it at BESIDE of that):
     * each block's size in pixels and, for each thing, its place in pixels from the block's top left.
     */
    const GAP = 10, ROW = 8, SIDE = 22;
    let switchOn = false, walkOn = false, questionOn = false;
    // On a small phone held sideways a change's name and the chosen cell's have no row of their own under the cells: they stand beside the line's name.
    let namesBeside = false;
    // With every sheet in view, the line beside them may stand at their right rather than under them (build tries both):
    // its top level with the sheets' first names.
    let sideBySide = false;
    // Where the model's source stands: "beside" the tissues' top right, as a narrow column, or "over" them as a line of its own
    // across the room (chosen below); either way outside every block, so that it meets nothing the blocks hold.
    let creditAt = null;
    const besideAt = () => (sideBySide && blocks.length === 2 && blocks[1].role === "beside" ? { x: (blocks[0].gridWidth ?? blocks[0].size.width) + 2 * SIDE, y: blocks[0].rows[0]?.at?.y || 0 } : null);
    const layout = (scale, final = false) => {
      let width = 0, height = 0;
      for (const block of blocks) {
        const s = scale * block.scale;
        let y = 0, w = 0;
        const top = (label) => {
          if (!label) return;
          label.at = { x: null, y };
          y += label.height + 4;
          w = Math.max(w, label.width);
        };
        // Beside the sheets (at their right) the line's words wrap to a narrow column; under them, to the room.
        if (block.role === "beside" && block.caption && block.captionSide !== sideBySide) {
          fit(block.caption, sideBySide ? 230 : roomWidth);
          block.captionSide = sideBySide;
        }
        top(block.caption);
        // The door to the other part stands at the top right: beside the first line's names where the maps leave room there.
        // (Where the door is no wider than the maps' column, which stands over no name of the lines.)
        // The note's question at the top left, where it is shown: on a wide window the door stands at the right of its row.
        const asking = Boolean(block.question && questionOn);
        const doorInRow = asking && block.door && !narrow;
        if (asking) {
          block.question.at = { x: "left", y };
          if (doorInRow) block.door.at = { x: "right", y };
          y += Math.max(block.question.height, doorInRow ? block.door.height : 0) + 6;
        }
        const doorBeside = !asking && block.door && block.lined && block.role === "main" && !narrow && block.door.width <= 24 + 104 + 4 + tickWidth;
        if (block.door && !doorInRow) {
          block.door.at = { x: "right", y };
          if (!doorBeside) y += block.door.height + 6;
        }
        top(block.over);
        // On a narrow window the question takes the key's place: the key is the legend's too.
        if (!(narrow && asking)) top(block.key);
        if (block.lined) {
          // Lines one above the other; on a wide window of the part's own, each with its map beside it; on a narrow one, under it.
          // On a narrow window the maps are left out: the room goes to the cells (the timeline's marks keep the changes).
          const mapsBeside = block.role === "main" && !narrow && !low, mapsUnder = false;
          const columns = block.lineColumns || (block.role === "beside" ? 2 : 1);
          const mapWidth = mapsBeside ? 104 : 0;
          const itemWidth = (row) => Math.max(row.sheet ? row.across * s : 0, row.head?.width || 0, row.end && !sideBySide(row) ? row.end.width : 0);
          const sideBySide = (row) => !row.end || (row.head?.width || 0) + row.end.width + 16 <= (row.sheet ? row.across * s : 0);
          const colWidth = Math.max(...block.rows.map(itemWidth), namesBeside ? 216 : 0) + (mapsBeside ? SIDE + mapWidth + 4 + tickWidth : 0);
          let column = 0, rowTop = y, rowHeight = 0;
          for (const [n, row] of block.rows.entries()) {
            let ry = rowTop;
            const left = column * (colWidth + SIDE);
            row.at = { left, y: ry };
            // The first line's names stand level with the door, at least as low as its foot.
            if (n === 0 && doorBeside) ry += Math.max(0, block.door.height - (row.head?.height || 0));
            if (!row.sheet) {
              row.head.at = { x: left + row.head.width / 2, y: ry };
              ry += row.head.height + ROW;
            } else {
              const lineWidth = row.across * s;
              row.head.at = { x: left + row.head.width / 2, y: ry };
              if (row.end && sideBySide(row)) row.end.at = { x: left + lineWidth - row.end.width / 2, y: ry };
              ry += row.head.height + 2;
              if (row.end && !sideBySide(row)) {
                row.end.at = { x: left + row.end.width / 2, y: ry };
                ry += row.end.height + 2;
              } else if (row.end) ry = Math.max(ry, row.end.at.y + row.end.height + 2);
              ry += 2;
              row.cellsAt = { x: left + lineWidth / 2, y: ry + (row.deep * s) / 2 };
              const cellsTop = ry;
              ry += row.deep * s;
              // Under the cells: a row for a change's name and the chosen cell's (side by side where both show: placeTags).
              row.calloutY = row.chosenY = namesBeside ? row.head.at.y : ry + 3;
              row.namesIn = namesBeside ? [left + row.head.width + 6, left + colWidth] : null;
              ry += namesBeside ? 0 : 3 + Math.max(calloutHeight, chosenHeight) + 2;
              if (mapsBeside) {
                const mapHeight = Math.max(3 * tickHeight, ry - cellsTop);
                row.mapAt = { x: left + lineWidth + SIDE, y: cellsTop, width: mapWidth, height: mapHeight };
                ry = Math.max(ry, cellsTop + mapHeight + tickHeight / 2 + 2);
              } else if (mapsUnder) {
                const mapHeight = Math.max(3 * tickHeight, 44);
                row.mapAt = { x: left + (lineWidth - mapWidth) / 2, y: ry + tickHeight / 2, width: mapWidth, height: mapHeight };
                ry += mapHeight + tickHeight + 4;
              }
            }
            rowHeight = Math.max(rowHeight, ry - rowTop);
            w = Math.max(w, left + colWidth);
            if (++column >= columns) {
              column = 0;
              rowTop += rowHeight + ROW;
              rowHeight = 0;
            }
          }
          if (column) rowTop += rowHeight + ROW;
          y = rowTop;
        } else {
          // Sheets three to a row; the gap between the two the threshold lies between is wide enough for its dashed line.
          // Three to a row; on a narrow window two where that gives the sheets more room (build tries both).
          const columns = Math.min(block.columns || 3, block.rows.length);
          const bracket = block.group.line.entry.tissue?.bracket?.between || [];
          const sheetWidth = Math.max(...block.rows.filter((row) => row.sheet).map((row) => row.across)) * s;
          // A name's value is drawn where it fits the sheet's width; the end words wrap to it.
          // A sheet's value stands under its place where it fits the sheet's width (on a wide window, that and a part of the
          // room between two sheets), and while the sheets stand in one row
          // (with every arm in view the room goes to the sheets; the values are in the card and each cell's panel).
          for (const row of block.rows) {
            if (!row.sheet) continue;
            const value = row.head.element.querySelector(".is-value");
            if (value) {
              value.hidden = false;
              value.hidden = block.rows.length > columns || value.offsetWidth > Math.max(sheetWidth, 96) + (narrow ? 1 : 20);
            }
            fit(row.head, null);
          }
          // The end words wrap to the column: as wide as its sheet or its widest name.
          const named = Math.max(sheetWidth, ...block.rows.map((row) => row.head?.width || 0));
          for (const row of block.rows) if (row.end) fit(row.end, Math.max(named, narrow ? Math.max(72, Math.floor((roomWidth - (columns - 1) * 14) / columns) - 2) : sideBySide ? 150 : 180));
          const colWidth = Math.max(named, ...block.rows.map((row) => row.end?.width || 0));
          // Between two columns: room for the dashed line, less on a narrow window. Where a name is wider than its sheet it takes
          // of that room, and leaves the line its own.
          const between = narrow ? 14 : Math.max(16, 2 * SIDE - Math.max(0, colWidth - sheetWidth));
          const lines = [];
          block.rows.forEach((row, k) => (lines[Math.floor(k / columns)] ||= []).push(row));
          block.divider = null;
          // On a narrow window a change's name is wider than its sheet: a row is kept for it between the names and the
          // sheets, clear of every cell (a leader joins it to the cells). On a wide one it stands on the sheet's top band.
          const kept = narrow ? calloutHeight + 4 : 0;
          for (const [n, rowsOf] of lines.entries()) {
            const headHeight = Math.max(...rowsOf.map((row) => row.head?.height || 0));
            const endHeight = Math.max(0, ...rowsOf.map((row) => row.end?.height || 0));
            const deep = Math.max(...rowsOf.filter((row) => row.sheet).map((row) => row.deep)) * s;
            rowsOf.forEach((row, k) => {
              const left = k * (colWidth + between);
              const middle = left + colWidth / 2;
              row.at = { left, y };
              row.head.at = { x: middle, y: y + headHeight - row.head.height };
              if (row.sheet) {
                row.calloutY = kept ? y + headHeight + 2 : null;
                row.cellsAt = { x: middle, y: y + headHeight + 4 + kept + deep / 2 };
                if (row.end) row.end.at = { x: middle, y: y + headHeight + 4 + kept + deep + 4 };
              }
              w = Math.max(w, left + colWidth);
            });
            // The dashed line between the two arms the sheet's threshold lies between: between their columns in a row,
            // or between two rows where the second starts the next.
            const k1 = rowsOf.findIndex((row) => row.slot.arm === bracket[0]), k2 = rowsOf.findIndex((row) => row.slot.arm === bracket[1]);
            if (k1 >= 0 && k2 === k1 + 1) block.divider = { x: (k1 + 1) * (colWidth + between) - between / 2, y0: y + headHeight, y1: y + headHeight + 4 + kept + deep };
            y += headHeight + 4 + kept + deep + 4 + endHeight + ROW;
            const next = lines[n + 1];
            if (k1 === rowsOf.length - 1 && next && next[0]?.slot.arm === bracket[1]) {
              block.divider = { y: y + 3, x0: 0, x1: null };
              y += 8;
            }
          }
          // The sheets' own width (the words over them may be wider): what stands at their right starts after it.
          block.gridWidth = Math.max(...block.rows.map((row) => row.at.left)) + colWidth;
          if (block.divider && block.divider.x1 === null) block.divider.x1 = block.gridWidth;
        }
        // Under the tissues, side by side: the switch and the walk, each where the room was found for it.
        const below = [block.switch && switchOn ? block.switch : null, block.walk && walkOn ? block.walk : null].filter(Boolean);
        const belowWidth = below.reduce((sum, label) => sum + label.width, 0) + (below.length - 1) * 16;
        if (below.length) {
          block.belowAt = y + 2;
          y += Math.max(...below.map((label) => label.height)) + 10;
        }
        block.size = { width: Math.max(w, block.caption?.width || 0, block.over?.width || 0, block.key?.width || 0, block.door?.width || 0, belowWidth, asking ? block.question.width + (doorInRow ? 16 + block.door.width : 0) : 0), height: y };
        if (asking) block.question.at.x = block.question.width / 2;
        let x = (block.size.width - belowWidth) / 2;
        for (const label of below) {
          label.at = { x: x + label.width / 2, y: block.belowAt };
          x += label.width + 16;
        }
        if (block.door) block.door.at.x = block.size.width - block.door.width / 2;
        for (const label of [block.caption, block.over, block.key]) if (label) label.at.x = block.size.width / 2;
        width = Math.max(width, block.size.width);
        height += y + (height ? GAP : 0);
      }
      const at = besideAt();
      if (at) return { width: Math.max(blocks[0].size.width, at.x + blocks[1].size.width), height: Math.max(blocks[0].size.height, at.y + blocks[1].size.height) };
      return { width, height };
    };
    // The largest scale at which everything fits the room. Whether it fits is not one way in the scale (a line's end words
    // stand beside its name only where the line is long enough), so the scales are tried from the largest down, then the
    // one found is refined between it and the next larger tried. Where none fits, the one that leaves the least over.
    // The layout's size with the model's source where it stands: a line under the tissues ("under"), which may stand in the
    // band between the room and the page's first card under it (the timeline) that no other part uses (`spare`, with the
    // half of the room's margin under the layout); a column at their top right ("beside"); or a line over them ("over").
    // The band is read from the page's cards as drawn when the layout is made (floorUnder); where none is drawn yet, the
    // timeline is taken as it stands with its words on one row on a wide window (66 px, 16 over the foot) and on two on a
    // narrow one (88 px, 80 over it). Not followed: a timeline whose words take a row more after that, as they do while it
    // plays on a 360 px phone with the stand-in font, then reaches into the room and meets the line by a few pixels; laid
    // out again for it, the line would have to stand in the room, which there costs the tissues three quarters of their scale.
    const floor = this.floorUnder(room) ?? this.stage.height - (narrow ? 80 + 88 : 16 + 66);
    const spare = Math.max(0, floor - (room.top + room.height) - 2) + (room.height - roomHeight) / 2, UNDER = narrow ? 1 : 3, ONE_LINE = 24;
    const withCredit = (size) => {
      if (!credit || !creditAt) return size;
      if (creditAt === "beside") return { width: size.width + SIDE + credit.width, height: Math.max(size.height, credit.height) };
      if (creditAt === "under") return { width: Math.max(size.width, credit.width), height: size.height + Math.max(0, UNDER + credit.height - spare) };
      return { width: Math.max(size.width, credit.width), height: size.height + GAP + credit.height };
    };
    const fits = (scale) => {
      const { width, height } = withCredit(layout(scale));
      return { ok: width <= roomWidth && height <= roomHeight, over: Math.max(width - roomWidth, 0) + Math.max(height - roomHeight, 0) };
    };
    const searched = () => {
      let scale = null, upper = null, least = { over: Infinity, scale: 0.05 };
      for (let k = 0; k <= 120; k++) {
        const trial = 60 * Math.pow(0.02 / 60, k / 120);
        const tried = fits(trial);
        if (tried.ok) {
          scale = trial;
          break;
        }
        if (tried.over < least.over) least = { over: tried.over, scale: trial };
        upper = trial;
      }
      if (scale !== null && upper !== null) {
        let low = scale, high = upper;
        for (let k = 0; k < 12; k++) {
          const middle = Math.sqrt(low * high);
          if (fits(middle).ok) low = middle;
          else high = middle;
        }
        scale = low;
      }
      return scale === null ? { scale: least.scale, fits: false } : { scale, fits: true };
    };
    // On a narrow window the sheets take the width: they may stand two to a row rather than three, and the line beside
    // them one arm to a row rather than two (its long lines then leave the width to the sheets), whichever gives the
    // sheets the most room that fits.
    const sheets = blocks.filter((block) => !block.lined && block.role === "main");
    const across = (option) => option.scale * Math.max(...sheets[0].rows.filter((row) => row.sheet).map((row) => row.across));
    const roomiest = () => {
      const besides = blocks.filter((block) => block.lined && block.role === "beside");
      const set = ([columns, lineColumns]) => {
        for (const block of sheets) block.columns = columns;
        for (const block of besides) block.lineColumns = lineColumns;
      };
      set([3, 2]);
      let best = { ...searched(), choice: [3, 2] };
      for (const choice of [[3, 1], [2, 2], [2, 1]]) {
        if (choice[0] === 2 && sheets[0].rows.length <= 2) continue;
        if (choice[1] === 1 && !besides.length) continue;
        set(choice);
        const tried = searched();
        if (tried.fits && (!best.fits || across(tried) > across(best) + 0.5)) best = { ...tried, choice };
      }
      set(best.choice);
      return best;
    };
    const largest = () => (narrow && sheets.length ? roomiest() : searched());
    let found = largest();
    // On a low phone (up to about 670 pixels, or held sideways) the words and the line beside took the whole room, and the sheets were drawn as specks.
    // There what stands in the card as well gives way until a sheet is SHEET_LEAST across: the words over the sheets, else the line
    // beside them (a view of its own, a press away), else both.
    if ((narrow || low) && sheets.length && !(found.fits && across(found) >= SHEET_LEAST)) {
      const all = [...blocks], { over } = sheets[0], beside = all.filter((block) => block.role === "beside");
      const leave = ([words, line]) => {
        sheets[0].over = words ? null : over;
        blocks.splice(0, blocks.length, ...all.filter((block) => !(line && beside.includes(block))));
      };
      let kept = { ...found, without: [false, false] };
      for (const without of [[true, false], [false, true], [true, true]]) {
        if ((without[0] && !over) || (without[1] && !beside.length)) continue;
        leave(without);
        const tried = largest();
        if (tried.fits && (!kept.fits || across(tried) > across(kept))) kept = { ...tried, without };
        if (kept.fits && across(kept) >= SHEET_LEAST) break;
      }
      leave(kept.without);
      if (kept.without[0]) this.leftToLegend.push(sheets[0].early);
      if (kept.without[1]) this.leftToLegend.push(...beside.flatMap((block) => block.rows.map((row) => row.early)));
      found = largest();
      const dropped = [kept.without[0] ? over : null, ...(kept.without[1] ? beside.flatMap((block) => [block.caption, ...block.rows.flatMap((row) => [row.head, row.end])]) : [])].filter(Boolean);
      for (const label of dropped) this.labels.remove(label);
      tags.made = tags.made.filter((label) => !dropped.includes(label));
      tags.ended = tags.ended.filter(({ tag }) => !dropped.includes(tag));
    }
    // A low phone, upright or held sideways, has no height for the lines one above the other, each with its words. The key gives way first
    // (the legend holds it), then the words on how each line ended (each arm's row in the card gives them); held sideways the lines then
    // stand one or two to a row, whichever draws the cells larger.
    const lines = (narrow || low) && !sheets.length ? blocks.filter((block) => block.lined && block.role === "main") : [];
    const drop = (dropped) => {
      for (const label of dropped) this.labels.remove(label);
      tags.made = tags.made.filter((label) => !dropped.includes(label));
      tags.ended = tags.ended.filter(({ tag }) => !dropped.includes(tag));
    };
    if (lines.some((block) => block.key) && !found.fits) {
      drop(lines.map((block) => block.key).filter(Boolean));
      for (const block of lines) block.key = null;
      found = { ...found, ...searched() };
    }
    if (lines.length && !found.fits) {
      drop(lines.flatMap((block) => block.rows.map((row) => row.end)).filter(Boolean));
      for (const block of lines) for (const row of block.rows) {
        if (row.end) this.leftToLegend.push(row.early);
        row.end = null;
      }
      const set = (columns) => lines.forEach((block) => (block.lineColumns = columns));
      const tried = () => (narrow ? [1] : [1, 2]).map((columns) => (set(columns), { columns, ...searched() })).sort((a, b) => Number(b.fits) - Number(a.fits) || b.scale - a.scale);
      let ways = tried();
      const drawn = (way) => way.scale * Math.min(...lines.flatMap((block) => block.rows).filter((row) => row.sheet).map((row) => row.sheet.pitch));
      if (low && !(ways[0].fits && drawn(ways[0]) >= 8)) {
        // Lower still: a line is named by its place, its value left to the card, and the names that come and go stand beside that.
        for (const row of lines.flatMap((block) => block.rows)) {
          const place = row.sheet && where(row.slot, placeSays);
          if (place) row.head.element.replaceChildren(place);
          fit(row.head, null);
        }
        namesBeside = true;
        ways = tried();
      }
      set(ways[0].columns);
      found = { ...found, scale: ways[0].scale, fits: ways[0].fits };
    }
    if (this.everyArm && blocks.length === 2 && blocks[1].role === "beside") {
      sideBySide = true;
      const side = searched();
      if (side.fits && (!found.fits || side.scale > found.scale)) found = { ...found, ...side };
      else sideBySide = false;
    }
    // The model's source stays on the picture at every size (decided by the owner on 2 December 2026, in place of the box
    // with its whole title over the tissues; the title is in the card's sources). It stands where it takes no room from the
    // tissues: in a column at their top right where the room is wider than they need, in a line under them where the foot's
    // band and the room left over hold it, or in a line over them where the room is taller than they need. Where none does,
    // on a narrow window it may cost them a twentieth of their scale (the question's rule), and otherwise it stands where it
    // costs least; `creditCost` says what it cost.
    this.creditCost = 0;
    this.creditAt = null;
    if (credit) {
      creditAt = null;
      const plain = layout(found.scale);
      const shape = (at) => {
        creditAt = at;
        credit.element.classList.toggle("is-column", at === "beside");
        credit.element.classList.remove("is-short");
        // As narrow a column as the room left over at the right holds (and no narrower than two words).
        if (at === "beside") return fit(credit, Math.max(110, roomWidth - plain.width - SIDE - 2));
        fit(credit, roomWidth);
        // A line that would take two, and every line on a narrow window, leaves its venue to the card's sources and is drawn
        // close (18 px tall: the band a phone's room and its timeline leave is about 12 px, with the room's own margin).
        if (narrow || credit.height > ONE_LINE) {
          credit.element.classList.add("is-short");
          fit(credit, roomWidth);
        }
      };
      const tried = (narrow ? ["under", "over"] : ["under", "beside", "over"]).map((at) => {
        shape(at);
        return { at, ...searched() };
      });
      const costing = (share) => (way) => way.fits && way.scale >= share * found.scale;
      const chosen = tried.find(costing(0.999)) || (narrow && tried.find(costing(0.95))) || [...tried].sort((a, b) => Number(b.fits) - Number(a.fits) || b.scale - a.scale)[0];
      shape(chosen.at);
      this.creditAt = chosen.at;
      this.creditCost = Math.max(0, 1 - chosen.scale / found.scale);
      found = { ...found, scale: Math.min(found.scale, chosen.scale), fits: chosen.fits };
    }
    let scale = found.scale;
    // The note's question as the line's head line, then the switch and the walk under the tissues, where together they cost
    // the tissues no more than a twentieth of their scale (the question first, it being what a newcomer needs first): both,
    // else the switch alone, else neither (the card holds them).
    const costs = () => {
      for (let k = 0; k <= 160; k++) {
        const trial = scale * Math.pow(0.5, k / 160);
        if (fits(trial).ok) return trial;
      }
      return null;
    };
    const base = scale;
    if (blocks.some((block) => block.question)) {
      questionOn = true;
      const withIt = costs();
      if (withIt !== null && withIt >= 0.95 * base) scale = withIt;
      else questionOn = false;
    }
    for (const [s1, w1] of [[true, true], [true, false], [false, true]]) {
      if ((s1 && !blocks.some((block) => block.switch)) || (w1 && !blocks.some((block) => block.walk))) continue;
      [switchOn, walkOn] = [s1, w1];
      const withThem = costs();
      if (withThem !== null && withThem >= 0.95 * base) {
        scale = withThem;
        break;
      }
      [switchOn, walkOn] = [false, false];
    }
    for (const block of blocks) {
      if (narrow && questionOn && block.question && block.key) {
        this.labels.remove(block.key);
        tags.made.splice(tags.made.indexOf(block.key), 1);
        block.key = null;
      }
      for (const [key, on] of [["question", questionOn], ["switch", switchOn], ["walk", walkOn]]) {
        if (!block[key] || on) continue;
        this.labels.remove(block[key]);
        tags.made.splice(tags.made.indexOf(block[key]), 1);
        if (key === "switch") this.switchRings?.delete("stage");
        block[key] = null;
      }
    }
    const size = layout(scale, true);
    this.pxScale = scale; // pixels for each of the scene's units, the part's own

    // Each thing in the scene: a block's pixels from its top left are its units over the scale (its own, for a group
    // beside); the blocks stand centred, one under the other.
    let top = 0;
    const rows = [];
    const at = besideAt();
    for (const block of blocks) {
      const s = scale * block.scale;
      const root = new THREE.Group();
      // One under the other, centred; or, side by side, the pair centred.
      if (at) root.position.set((block === blocks[0] ? block.size.width / 2 - size.width / 2 : at.x + block.size.width / 2 - size.width / 2) / scale, 0, (block === blocks[0] ? 0 : at.y) / scale);
      else root.position.set(0, 0, top / scale);
      root.scale.setScalar(block.scale);
      this.root.add(root);
      block.root = root;
      const unit = (px) => px / s;
      const xOf = (px) => unit(px - block.size.width / 2);
      block.unit = unit;
      block.xOf = xOf;
      const anchor = (label) => {
        // The label layer stands a label's middle bottom on its point.
        const point = root.localToWorld(new THREE.Vector3(xOf(label.at.x), 0, unit(label.at.y + label.height)));
        label.anchor.copy(point);
        label.local = { x: xOf(label.at.x), z: unit(label.at.y + label.height) };
      };
      root.updateMatrixWorld(true);
      for (const label of [block.caption, block.question, block.door, block.over, block.key, block.switch, block.walk]) if (label) anchor(label);
      for (const row of block.rows) {
        row.block = block;
        rows.push(row);
        if (row.head) anchor(row.head);
        if (row.end) anchor(row.end);
        if (!row.sheet) {
          const outline = dashedRect(xOf(row.at.left), xOf(row.at.left + row.head.width), unit(row.head.at.y), unit(row.head.at.y + row.head.height), frameColour);
          outline.userData.unpickable = true;
          root.add(outline);
          this.pieces.set(row.slot.arm, { row, refused: true });
          continue;
        }
        const { item, sheet, thick, slot } = row;
        const group = new THREE.Group();
        group.position.set(xOf(row.cellsAt.x), 0, unit(row.cellsAt.y));
        group.add(sheet.mesh);
        if (sheet.seams) group.add(sheet.seams.mesh);
        root.add(group);
        const surface = { cells: sheet.cells, geometry: sheet.geometry, links: sheet.seams ? sheet.seams.quads : [], pitch: sheet.pitch, low: sheet.low, high: sheet.high, extent: sheet.extent, root: group, outside: null, world: null };
        surface.world = worldOf(item.run, sheet.cells.map((cell, k) => ({ set: "cell", index: k, face: cell.face, ring: cell.ring, centre: cell.centre, radius: cell.radius })));
        const channels = channelMesh(item.run, sheet, thick, this.ink);
        if (channels) group.add(channels);
        const tumor = this.tumorOf(item, sheet);
        if (tumor) group.add(tumor.mesh);
        const dots = this.dotsOf(item, sheet, thick);
        if (dots) group.add(dots);
        // What the junctions' routes carried, as the page's beads (the Transfers layer's own drawing).
        let stream = null;
        if (item.moved) {
          const source = declared(item.run, item.moved.id);
          stream = MARKS.stream.create({ surface: { ...surface, pitch: 1.4 * sheet.pitch }, run: item.run, fed: { sources: [source] }, colours: this.streamColours(), strength: "bold", speed: () => this.rate(), paused: () => !this.player.playing, still: () => Boolean(this.stage?.reducedMotion) });
          // Each bead drawn large enough to read at the cells' size (its path stays from one cell's middle to the other's).
          stream.tokens?.setRadius?.(0.12 * sheet.pitch);
        }
        const rings = ringMesh(item.cells.count, this.colours.accent || "#1f6fd0");
        group.add(rings);
        const piece = { row, item, sheet, surface, group, stream, rings, dots, thick, tumor, board: null, map: null, cursor: null, column: null };
        if (row.mapAt) {
          // The whole run as a map, flat beside (or under) the line: the same cells across in the view's order, time running
          // down it, the clock across it; its times at its right edge.
          const mapWidth = unit(row.mapAt.width), mapDepth = unit(row.mapAt.height);
          const board = new THREE.Group();
          board.position.set(xOf(row.mapAt.x), 0, unit(row.mapAt.y));
          root.add(board);
          const mapAt = { x0: 0, z0: 0 };
          const bandsNow = bandsOf(item.run);
          const map = mapMesh(item, mapAt.x0, mapAt.z0, mapWidth, mapDepth, bandsNow, this.breaks);
          map.userData.pick = (hit) => {
            const local = board.worldToLocal(hit.point.clone());
            const cell = Math.min(item.cells.count - 1, Math.max(0, Math.floor(((local.x - mapAt.x0) / mapWidth) * item.cells.count)));
            return `${CELL_ID}${slot.arm}:${cell}`;
          };
          map.userData.recordAt = (hit) => {
            const local = board.worldToLocal(hit.point.clone());
            return this.timeAtShare((local.z - mapAt.z0) / mapDepth, item.run);
          };
          board.add(map);
          const mapFrame = rectLines(mapAt.x0 - unit(1), mapAt.x0 + mapWidth + unit(1), mapAt.z0 - unit(1), mapAt.z0 + mapDepth * (1 + (bandsNow[bandsNow.length - 1].to - 1)) + unit(1), frameColour, 0.03);
          mapFrame.userData.unpickable = true;
          board.add(mapFrame);
          const cursor = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: this.ink, toneMapped: false, side: THREE.DoubleSide }));
          cursor.scale.set(mapWidth + unit(8), 1, unit(2));
          cursor.position.set(mapAt.x0 + mapWidth / 2, 0.06, mapAt.z0);
          cursor.userData.unpickable = true;
          board.add(cursor);
          const marker = rectLines(0, 1, 0, 1, this.ink, 0.07);
          marker.visible = false;
          marker.userData.unpickable = true;
          board.add(marker);
          Object.assign(piece, { board, map, mapAt, mapWidth, mapDepth, cursor, column: marker, bands: bandsNow });
          // Its times, a third of its depth apart at least (and a name's height), its end always.
          const kept = [], least = Math.max(0.3, (tickHeight + 2) / row.mapAt.height);
          for (const tick of this.axisNow.ticks) {
            if (tick.at === 1) while (kept.length > 1 && 1 - kept.at(-1).at < least) kept.pop();
            if (tick.at === 1 || !kept.length || tick.at - kept.at(-1).at >= least) kept.push(tick);
          }
          for (const tick of kept) {
            const label = made("tissue-tick", [tick.at === 1 ? duration(tick.time - this.axisNow.start) : tick.words]);
            label.at = { x: row.mapAt.x + row.mapAt.width + 4 + label.width / 2, y: row.mapAt.y + tick.at * row.mapAt.height - label.height / 2 };
            anchor(label);
          }
        }
        this.pieces.set(slot.arm, piece);
      }
      // The sheet's own threshold: a dashed line between the two arms it lies between.
      if (block.divider) {
        const d = block.divider;
        const from = d.x !== undefined ? new THREE.Vector3(xOf(d.x), 0.05, unit(d.y0)) : new THREE.Vector3(xOf(d.x0), 0.05, unit(d.y));
        const to = d.x !== undefined ? new THREE.Vector3(xOf(d.x), 0.05, unit(d.y1)) : new THREE.Vector3(xOf(d.x1), 0.05, unit(d.y));
        const mark = dashedLine(from, to, this.ink, unit(6), unit(4));
        mark.userData.unpickable = true;
        root.add(mark);
        this.bracket = { block, from, to };
      }
      block.top = top;
      top += block.size.height + GAP;
    }
    if (!blocks.some((block) => block.divider)) this.bracket = null;
    this.blocks = blocks;
    this.rows = rows;
    this.calloutHeight = calloutHeight;
    const half = (size.width / 2) / scale;
    this.box = { x0: -half, x1: half, z0: 0, z1: (at ? size.height : top - GAP) / scale, y0: 0, y1: 0 };
    // The model's source, outside the blocks (its middle bottom on its point, as every name's): a column whose top is level
    // with theirs, at their right; a line under them, in their middle; or a line over them. The box the camera frames takes
    // it in, but for the part of a line under them that stands in the foot's band (`spare`).
    if (credit) {
      if (creditAt === "beside") {
        credit.anchor.set((size.width / 2 + SIDE + credit.width / 2) / scale, 0, credit.height / scale);
        this.box.x1 = (size.width / 2 + SIDE + credit.width) / scale;
        this.box.z1 = Math.max(this.box.z1, credit.height / scale);
      } else if (creditAt === "under") {
        const bottom = this.box.z1 * scale;
        credit.anchor.set(0, 0, (bottom + UNDER + credit.height) / scale);
        this.box.z1 = (bottom + Math.max(0, UNDER + credit.height - spare)) / scale;
        this.box.x0 = Math.min(this.box.x0, -credit.width / 2 / scale);
        this.box.x1 = Math.max(this.box.x1, credit.width / 2 / scale);
      } else {
        credit.anchor.set(0, 0, -GAP / scale);
        this.box.z0 = -(GAP + credit.height) / scale;
        this.box.x0 = Math.min(this.box.x0, -credit.width / 2 / scale);
        this.box.x1 = Math.max(this.box.x1, credit.width / 2 / scale);
      }
    }
    this.root.updateMatrixWorld(true);
    this.draw();
  }

  dropPieces() {
    for (const piece of this.pieces?.values() || []) piece.stream?.dispose();
    this.pieces = null;
  }

  /** The tumour's cells, as the record names them (the overlay's `tissue.tumor`), outlined by one band round them; null where none is named. */
  tumorOf(item, sheet) {
    const named = item.group.line.tumor?.cells || [];
    const indices = named.map((id) => item.cells.ids.indexOf(id)).filter((index) => index >= 0);
    if (!indices.length) return null;
    const pad = 0.2 * sheet.pitch;
    const hull = convexHull(indices.flatMap((k) => sheet.cells[k].ring.map(([x, y]) => [x, y])));
    // The hull pushed out by `pad`, drawn as a flat band on the ground round the tumour's cells.
    const outer = offsetRing(hull, pad), inner = offsetRing(hull, pad * 0.5);
    const positions = [], index = [];
    outer.forEach(([x, y], k) => positions.push(x, 0.04, y, inner[k][0], 0.04, inner[k][1]));
    for (let k = 0; k < outer.length; k++) {
      const a = 2 * k, b = 2 * ((k + 1) % outer.length);
      index.push(a, b, a + 1, b, b + 1, a + 1);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setIndex(index);
    const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: this.ink, toneMapped: false, side: THREE.DoubleSide }));
    mesh.userData.unpickable = true;
    const nearest = outer.reduce((best, point) => (point[1] > best[1] ? point : best), outer[0]);
    const middle = outer.reduce((sum, [x]) => sum + x, 0) / outer.length;
    return { mesh, indices, anchor: [middle, nearest[1]] };
  }

  /** Three dots on each cell's top, one for each molecule of the switch, each as large (by its area) as its share of that molecule's largest saved amount in the runs in view. */
  dotsOf(item, sheet, thick) {
    const species = item.amounts.filter((amount) => amount.record);
    if (!species.length) return null;
    const mesh = new THREE.InstancedMesh(new THREE.CircleGeometry(1, 28).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ toneMapped: false, side: THREE.DoubleSide }), sheet.cells.length * species.length);
    mesh.userData.unpickable = true;
    mesh.userData.species = species;
    mesh.renderOrder = 3;
    const colour = new THREE.Color();
    sheet.cells.forEach((_, k) => species.forEach((amount, m) => mesh.setColorAt(k * species.length + m, colour.set(this.colours.molecules?.[m] || "#888888"))));
    return mesh;
  }

  /**
   * The colours the beads are drawn in: what crosses a junction stands out from the cells it crosses between, which are
   * deep on a light page and pale on a dark one, so the beads are white on a light page and the page's dark ground on a
   * dark one (`colours.bead`).
   */
  streamColours() {
    const palette = this.stage?.palette || {};
    const css = this.colours.bead || (palette.dark ? palette.bg || "#0d1b2a" : "#ffffff");
    const crossing = new THREE.Color(css);
    return { ink: this.ink, ground: new THREE.Color(palette.bg || "#eef2f6"), ion: () => crossing, ionCss: () => css, dark: Boolean(palette.dark) };
  }

  /** A time of a run on its map from a share of the map's depth (a press on a map moves the clock to that run's record). */
  timeAtShare(share, run) {
    const at = Math.min(1, Math.max(0, share)), t = run.t;
    let best = 0;
    for (let k = 0; k < t.length; k++) if (this.axisNow.at(t[k]) <= at + 1e-9) best = k;
    return t[best];
  }

  /** Colour the cells and size their dots by the record at the clock; ring the cells whose stated state changed at it; move the maps' cursors and the beads. */
  draw() {
    if (!this.pieces || !this.runs.length) return;
    const rgb = [0, 0, 0], matrix = new THREE.Matrix4(), hidden = new THREE.Matrix4().makeScale(0, 0, 0);
    this.changedNow = [];
    for (const piece of this.pieces.values()) {
      if (piece.refused) continue;
      const { item, sheet, surface, dots, rings, cursor, mapAt, mapDepth, stream, thick } = piece;
      // Each run shows its own record at or before the clock; past its end, its last record (said so: placeTags).
      const index = item.run.indexAt(this.player.time);
      stream?.update(index, true);
      if (cursor) cursor.position.z = mapAt.z0 + this.axisNow.at(item.run.t[index]) * mapDepth;
      // While its record stays the one shown (a change held on the screen), nothing of it is painted again.
      if (piece.shown === index) {
        this.changedNow.push(...(piece.changed || []));
        continue;
      }
      piece.shown = index;
      paint(surface, (k) => this.breaks.colour(item.record.at(index, item.cells.columns[k]), rgb));
      if (sheet.seams) paintSeams(sheet.seams, this.ink);
      if (dots) {
        const species = dots.userData.species, pitch = sheet.pitch;
        sheet.cells.forEach((cell, k) =>
          species.forEach((amount, m) => {
            const share = Math.max(0, amount.record.at(index, item.cells.columns[k])) / this.most[amount.id];
            const radius = Math.max(0.03, Math.sqrt(Math.min(1, share))) * 0.2 * pitch;
            // The three round the cell's middle, a third of a turn apart, on its top.
            const turn = (m / species.length) * 2 * Math.PI - Math.PI / 2, reach = species.length > 1 ? 0.21 * pitch : 0;
            matrix.makeScale(radius, 1, radius).setPosition(cell.centre[0] + Math.cos(turn) * reach, thick + 0.02 * pitch, cell.centre[1] + Math.sin(turn) * reach);
            dots.setMatrixAt(k * species.length + m, matrix);
          })
        );
        dots.instanceMatrix.needsUpdate = true;
      }
      // The cells whose stated state changed at the record shown: ringed, and named on the picture (placeTags).
      const changed = this.changes.filter((change) => change.arm === item.slot.arm && change.record === index);
      for (let k = 0; k < item.cells.count; k++) rings.setMatrixAt(k, hidden);
      for (const change of changed) {
        const cell = sheet.cells[change.cell];
        matrix.makeScale(cell.radius * 1.22, 1, cell.radius * 1.22).setPosition(cell.centre[0], thick + 0.03 * sheet.pitch, cell.centre[1]);
        rings.setMatrixAt(change.cell, matrix);
      }
      rings.instanceMatrix.needsUpdate = true;
      piece.changed = changed.map((change) => ({ change, piece }));
      this.changedNow.push(...piece.changed);
    }
    this.placeMarks();
    this.placeTags();
    this.moveSwitchRings();
  }

  /** The chosen and the hovered cell: a ring round the cell and a frame round its column of the map. */
  placeMarks() {
    for (const piece of this.pieces?.values() || []) {
      if (piece.refused) continue;
      const which = this.selected?.arm === piece.item.slot.arm ? this.selected : this.hovered?.arm === piece.item.slot.arm ? this.hovered : null;
      if (!piece.chosen) {
        piece.chosen = new THREE.Mesh(new THREE.RingGeometry(1, 1.16, 48).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: this.ink, toneMapped: false, side: THREE.DoubleSide }));
        piece.chosen.userData.unpickable = true;
        piece.chosen.renderOrder = 7;
        piece.group.add(piece.chosen);
      }
      piece.chosen.visible = Boolean(which);
      if (piece.column) piece.column.visible = Boolean(which);
      if (!which) continue;
      const cell = piece.sheet.cells[which.cell];
      piece.chosen.material.color.copy(which === this.selected ? this.ink : this.soft);
      piece.chosen.scale.setScalar(cell.radius * 1.08);
      piece.chosen.position.set(cell.centre[0], piece.thick + 0.05 * piece.sheet.pitch, cell.centre[1]);
      if (!piece.column) continue;
      const w = piece.mapWidth / piece.item.cells.count;
      piece.column.scale.set(w, 1, piece.mapDepth);
      piece.column.position.set(piece.mapAt.x0 + which.cell * w, 0, piece.mapAt.z0);
    }
  }

  // ------------------------------------------------------------ words on the picture

  /**
   * The words that change with the clock: a run past its record's end says so in its end words; the cells whose stated
   * state changed at the record shown are named (a line's in the row under it kept for that, "cell 6: M to X"; a sheet's
   * of one record and kind together, over their middle, "c3_3, c3_5: M to X"); the chosen cell is named with the
   * driver's state (a line's in the row under it kept for that). Every other name stands where build() put it.
   */
  placeTags() {
    if (!this.active || !this.tags) return;
    const { labels, tags } = this;
    for (const { tag, end } of tags.ended) {
      const early = tag.element.querySelector(".is-early");
      if (!early) continue;
      const past = this.player.time > end + 1e-6;
      early.style.visibility = past ? "visible" : "hidden";
      if (tag.element.classList.contains("is-overlaid")) for (const other of tag.element.querySelectorAll(".tissue-line:not(.is-early)")) other.style.visibility = past ? "hidden" : "visible";
    }
    const pxOf = (piece, x) => piece.row.cellsAt.x + x * this.pxScale * piece.row.block.scale;
    // Where a name that comes and goes may stand beside its line's own, no nearer to it than that (namesIn).
    const within = (piece, x, label) => (piece.row.namesIn ? Math.max(piece.row.namesIn[0] + label.width / 2, Math.min(x, piece.row.namesIn[1] - label.width / 2)) : x);
    const under = (piece, xPx, yPx, label) => piece.row.block.root.localToWorld(new THREE.Vector3(piece.row.block.xOf(xPx), 0, piece.row.block.unit(yPx + label.height)));
    // Made again only when the changes shown are others (a play draws every frame; the names stay while their record shows).
    const key = (this.changedNow || []).map(({ change }) => `${change.arm}:${change.cell}:${change.record}`).join("|");
    if (key !== tags.changeKey) {
      tags.changeKey = key;
      for (const tag of tags.changes) labels.remove(tag);
      for (const leader of tags.leaders || []) {
        leader.removeFromParent();
        leader.geometry.dispose();
        leader.material.dispose();
      }
      tags.leaders = [];
      const together = new Map();
      for (const { change, piece } of this.changedNow || []) {
        const at = piece.item.lined ? piece.row.slot.arm : `${piece.row.slot.arm}:${change.from}:${change.to}`;
        if (!together.has(at)) together.set(at, { piece, changes: [] });
        together.get(at).changes.push(change);
      }
      tags.changes = [...together.values()].map(({ piece, changes }) => {
        const cells = changes.map((change) => piece.sheet.cells[change.cell]);
        const x = cells.reduce((sum, cell) => sum + cell.centre[0], 0) / cells.length, z = cells.reduce((sum, cell) => sum + cell.centre[1], 0) / cells.length;
        const lined = piece.item.lined;
        const words = lined ? changes.map((change) => change.words).join("; ") : changes.length === 1 ? changes[0].words : `${changes.map((change) => change.name).join(", ")}: ${changes[0].from} to ${changes[0].to}`;
        const tag = labels.add({ text: words, anchor: new THREE.Vector3(), kind: "tissue-change", priority: 10, lift: 0 });
        tag.boost = 1000;
        if (lined) {
          tag.px = within(piece, pxOf(piece, x), tag);
          tag.piece = piece;
          tag.anchor.copy(under(piece, tag.px, piece.row.calloutY, tag));
        } else {
          // Clear of the tumour (whose cells are the ones that change): in the row kept over the sheet on a narrow window,
          // else on the sheet's top band; a thin leader down to the changed cells' middle.
          const s = this.pxScale * piece.row.block.scale;
          const edge = Math.min(...piece.sheet.cells.map((cell) => cell.centre[1] - cell.radius));
          const kept = piece.row.calloutY !== null && piece.row.calloutY !== undefined;
          const foot = new THREE.Vector3(0, piece.thick + 0.02, kept ? (piece.row.calloutY + tag.height - piece.row.cellsAt.y) / s : edge + (tag.height + 3) / s);
          if (kept) {
            tag.px = piece.row.cellsAt.x;
            tag.piece = piece;
            tag.anchor.copy(under(piece, tag.px, piece.row.calloutY, tag));
          } else tag.anchor.copy(piece.group.localToWorld(foot.clone()));
          const leader = new THREE.Line(new THREE.BufferGeometry().setFromPoints([foot, new THREE.Vector3(x, piece.thick + 0.02, z)]), new THREE.LineBasicMaterial({ color: this.colours.accent || "#1f6fd0", toneMapped: false, depthTest: false, transparent: true }));
          leader.userData.unpickable = true;
          leader.renderOrder = 8;
          piece.group.add(leader);
          tags.leaders.push(leader);
          if (kept) Object.assign(tag, { leader, foot, target: new THREE.Vector3(x, piece.thick + 0.02, z) });
        }
        return tag;
      });
      // Names in a kept row stand apart from each other, inside the block, each leader following its name.
      const rows = new Map();
      for (const tag of tags.changes) if (tag.leader) {
        const key = `${tag.piece.row.calloutY}`;
        if (!rows.has(tag.piece.row.block)) rows.set(tag.piece.row.block, new Map());
        const inRow = rows.get(tag.piece.row.block);
        if (!inRow.has(key)) inRow.set(key, []);
        inRow.get(key).push(tag);
      }
      for (const [block, inRow] of rows) for (const list of inRow.values()) {
        list.sort((a, b) => a.px - b.px);
        list.forEach((tag, k) => (tag.px = Math.max(tag.px, tag.width / 2, k ? list[k - 1].px + (list[k - 1].width + tag.width) / 2 + 6 : -Infinity)));
        for (let k = list.length - 1; k >= 0; k--) list[k].px = Math.min(list[k].px, block.size.width - list[k].width / 2, k < list.length - 1 ? list[k + 1].px - (list[k + 1].width + list[k].width) / 2 - 6 : Infinity);
        for (const tag of list) {
          tag.anchor.copy(under(tag.piece, tag.px, tag.piece.row.calloutY, tag));
          tag.foot.x = (tag.px - tag.piece.row.cellsAt.x) / (this.pxScale * block.scale);
          tag.leader.geometry.setFromPoints([tag.foot, tag.target]);
        }
      }
    }
    const piece = this.selected ? this.pieces?.get(this.selected.arm) : null;
    if (!piece?.item) {
      if (tags.chosen) {
        labels.show(tags.chosen, false);
        tags.chosen.hidden = true;
      }
      return;
    }
    const { item, sheet } = piece, k = this.selected.cell, cell = sheet.cells[k];
    const index = item.run.indexAt(this.player.time);
    const state = item.states ? item.states.text(index, item.cells.columns[k]) : null;
    const words = `${this.cellName(item, k)}${state ? ` · ${state}` : ""}`;
    if (!tags.chosen) {
      tags.chosen = labels.add({ text: words, anchor: new THREE.Vector3(), kind: "tissue-state", priority: 10, lift: 0 });
      tags.chosen.boost = 1000;
    }
    const tag = tags.chosen;
    tag.hidden = false;
    labels.setText(tag, words);
    if (item.lined) {
      tag.lift = 0;
      // In the row under the line, beside a change's name standing there.
      let x = within(piece, pxOf(piece, cell.centre[0]), tag);
      const beside = tags.changes.find((other) => other.piece === piece);
      if (beside && Math.abs(x - beside.px) < (tag.width + beside.width) / 2 + 6) {
        const right = beside.px + (beside.width + tag.width) / 2 + 6, left = beside.px - (beside.width + tag.width) / 2 - 6;
        x = right + tag.width / 2 <= (piece.row.namesIn?.[1] ?? piece.row.block.size.width) ? right : left;
      }
      tag.anchor.copy(under(piece, x, piece.row.chosenY, tag));
    } else {
      // On a sheet: over the cell, on the picture; at the right of a sheet drawn alone, which is small enough for the name to hide what it names.
      tag.lift = -tag.height / 2;
      const x = this.only ? piece.sheet.extent + (tag.width / 2 + 8) / (this.pxScale * piece.row.block.scale) : cell.centre[0];
      tag.anchor.copy(piece.group.localToWorld(new THREE.Vector3(x, piece.thick, cell.centre[1])));
    }
  }

  // ------------------------------------------------------------ the lens interface

  get pickRoots() {
    return [this.root];
  }

  activate() {
    const { stage } = this;
    this.active = true;
    stage.scene.add(this.root);
    stage.dress?.({ rich: false });
    this.labels.clear();
    this.labels.calloutFrame = null;
    this.tags = null;
    if (this.runs.length) this.enter();
    stage.invalidate();
  }

  /** Lay the tissues out and frame them, and start the clock unless motion is unwanted or the page is held still. */
  enter() {
    const { stage } = this;
    this.build();
    this.home = this.homeView();
    stage.rig.limits = { ...this.reach(this.home), minPolar: POLAR, maxPolar: 1.45 };
    stage.rig.setView(this.home);
    this.sized = { width: stage.width, height: stage.height, insets: JSON.stringify(stage.insets || {}) };
    if (!this.autoplayed && !stage.reducedMotion && !stage.rig.instant && this.player.time === this.player.start && !Number.isFinite(this.pendingTime)) this.player.play();
    this.autoplayed = true;
  }

  /**
   * How near and how far the camera goes. No further than where the whole picture, as laid out, stands in its room: its
   * words and its two charts keep their size in pixels, so further away they would slide over one another, and there is
   * nothing more to see. That is where it opens, but for a window too low or too narrow for it: there, as far as it is over.
   */
  reach({ distance }) {
    const room = this.room(), { x0, x1, z0, z1 } = this.box;
    const over = Math.max(1, ((x1 - x0) * this.pxScale) / room.width, ((z1 - z0) * this.pxScale) / room.height);
    return { minDistance: distance * 0.15, maxDistance: distance * over };
  }

  deactivate() {
    this.active = false;
    this.player.pause();
    this.stage.scene.remove(this.root);
    this.labels.clear();
    this.tags = null;
  }

  /** The room changed (a panel opened, the window turned): laid out again for it, and framed. */
  /**
   * The top of the page's first card at the room's foot (the timeline), in the stage's pixels, as drawn; null where none is.
   * A card at the foot reaches below the room and starts in its lower half (a timeline that grew a row reaches into the
   * room); a sheet that covers half the room or more (a phone's panel, which the room does not give way to) is not one.
   */
  floorUnder(room = this.room()) {
    const bottom = room.top + room.height, left = room.left + room.margin, right = left + room.width;
    const cards = (typeof this.labels?.blocked === "function" ? this.labels.blocked() : []).filter((card) => card.bottom > bottom && card.top >= room.top + room.height / 2 && card.bottom - card.top < room.height / 2 && card.left < right && card.right > left);
    return cards.length ? Math.min(...cards.map((card) => card.top)) : null;
  }

  roomChanged() {
    if (!this.active || !this.runs.length || !this.home) return;
    this.sized = { width: this.stage.width, height: this.stage.height, insets: JSON.stringify(this.stage.insets || {}) };
    const { rig } = this.stage;
    this.build();
    const next = this.homeView();
    this.home = next;
    rig.limits = { ...rig.limits, ...this.reach(next) };
    rig.setView(next);
    this.draw();
  }

  /**
   * The camera that frames the layout in the room the page leaves the picture, from straight above: found by projecting
   * the layout's corners through the stage's own camera (its view offset keeps the cards' room) and moving and pulling
   * back until they fill the room.
   */
  homeView() {
    const { stage } = this;
    const camera = stage.camera, room = this.room(), box = this.box;
    const saved = { position: camera.position.clone(), quaternion: camera.quaternion.clone() };
    const corners = [];
    for (const x of [box.x0, box.x1]) for (const z of [box.z0, box.z1]) corners.push(new THREE.Vector3(x, 0, z));
    const left = room.left + room.margin, right = left + room.width, top = room.top, bottom = top + room.height;
    const direction = new THREE.Vector3(0, Math.cos(POLAR), Math.sin(POLAR));
    const target = new THREE.Vector3((box.x0 + box.x1) / 2, 0, (box.z0 + box.z1) / 2);
    const half = Math.tan((camera.fov * Math.PI) / 360);
    let distance = Math.max(box.x1 - box.x0, box.z1 - box.z0) / (2 * half);
    const point = new THREE.Vector3(), rightWay = new THREE.Vector3(), upWay = new THREE.Vector3();
    for (let round = 0; round < 10; round++) {
      camera.position.copy(target).addScaledVector(direction, distance);
      camera.lookAt(target);
      camera.updateMatrixWorld();
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const corner of corners) {
        stage.project(point.copy(corner), point);
        x0 = Math.min(x0, point.x);
        x1 = Math.max(x1, point.x);
        y0 = Math.min(y0, point.y);
        y1 = Math.max(y1, point.y);
      }
      // Moved so that the layout's middle stands in the room's, and pulled back or in to the scale it was laid out at.
      const perPixel = (2 * distance * half) / stage.height;
      rightWay.setFromMatrixColumn(camera.matrixWorld, 0);
      upWay.setFromMatrixColumn(camera.matrixWorld, 1);
      target.addScaledVector(rightWay, ((x0 + x1) / 2 - (left + right) / 2) * perPixel);
      target.addScaledVector(upWay, -((y0 + y1) / 2 - (top + bottom) / 2) * perPixel);
      distance *= (x1 - x0) / Math.max(1, (box.x1 - box.x0) * this.pxScale);
    }
    camera.position.copy(saved.position);
    camera.quaternion.copy(saved.quaternion);
    camera.updateMatrixWorld();
    return { target, distance, azimuth: 0, polar: POLAR };
  }

  setSelection(id) {
    this.panel = id || null;
    const cell = this.cellOf(id);
    const changed = JSON.stringify(cell) !== JSON.stringify(this.selected);
    this.selected = cell;
    if (this.only !== undefined && this.only !== this.alone()) this.roomChanged();
    if (!cell) this.switchRings?.delete("panel");
    // The card's switch, and the one under the tissues, are the chosen cell's.
    if (changed) {
      const label = this.blocks?.find((block) => block.switch)?.switch, at = this.switchCell();
      const figure = label && at && this.switchFigure(at.item, at.k, "stage", { compact: true, title: `The switch of ${this.cellName(at.item, at.k)}${at.says ? `, ${at.says}` : ""}` });
      if (figure) label.element.replaceChildren(figure);
      this.onChrome?.();
    }
    // A press on a map moves the clock to the record pressed (picked said where, just before).
    if (cell && this.pressedAt?.id === id) {
      this.player.pause();
      this.player.seek(this.pressedAt.time);
    }
    this.pressedAt = null;
    this.draw();
    this.stage?.invalidate();
  }

  /** Where a press on the picture landed (src/ui/viewer.js, before it chooses what was hit): on a map, the record pressed. */
  picked(hit) {
    const at = hit?.object?.userData.recordAt;
    this.pressedAt = at && hit.id ? { id: hit.id, time: at(hit) } : null;
  }

  setHover(id) {
    const next = this.cellOf(id);
    if (JSON.stringify(next) === JSON.stringify(this.hovered)) return;
    this.hovered = next;
    this.placeMarks();
    this.stage?.invalidate();
  }

  setIsolate() {}

  /** A cell chosen from the list or the address: the camera stays where it frames every tissue; the cell is ringed and named there. */
  focus() {}

  /** Move the clock; before the runs are in, the time is kept for when they are (the address's `time=`). */
  seek(seconds) {
    if (!Number.isFinite(seconds)) return;
    if (this.runs.length) this.player.seek(seconds);
    else this.pendingTime = seconds;
  }

  update(dt, time, real = dt) {
    if (!this.active) return false;
    // The window changed size (turned, or made narrow): laid out and framed again, as when the page's cards change the room.
    const { width, height } = this.stage;
    if (this.sized && (this.sized.width !== width || this.sized.height !== height)) this.roomChanged();
    this.sized = { width, height };
    const was = this.player.playing;
    const playing = this.player.tick(real);
    let moving = false;
    // The beads keep the clock: as much of the run passes for them as for the playhead.
    if (was && this.pieces) for (const piece of this.pieces.values()) if (piece.stream) moving = piece.stream.tick(real) || moving;
    return playing || moving;
  }

  /** A cell named by its id, or null. */
  cellOf(id) {
    if (typeof id !== "string" || !id.startsWith(CELL_ID)) return null;
    const [arm, cell] = [id.slice(CELL_ID.length, id.lastIndexOf(":")), Number(id.slice(id.lastIndexOf(":") + 1))];
    const item = this.runs.find((run) => run.slot.arm === arm);
    return item && Number.isInteger(cell) && cell >= 0 && cell < item.cells.count ? { arm, cell } : null;
  }

  has(id) {
    if (typeof id !== "string") return false;
    if (id.startsWith(RUN)) return this.runs.some((item) => item.run.id === id.slice(RUN.length));
    return Boolean(this.cellOf(id));
  }

  /** The list: each run, then its cells. */
  sections() {
    return this.runs.map((item) => ({
      label: `${item.group.line.short}: ${item.slot.label}`,
      entities: [{ id: RUN + item.run.id, label: `The run at ${item.slot.label}` }, ...item.cells.ids.map((name, k) => ({ id: `${CELL_ID}${item.slot.arm}:${k}`, label: `${this.cellName(item, k)} at ${item.slot.short}`, keywords: [item.lined ? name : "", item.group.line.tumor?.cells?.includes(name) ? "tumor" : ""].filter(Boolean).join(" ") }))],
    }));
  }

  entities() {
    return this.sections().flatMap((section) => section.entities);
  }

  describe(id) {
    if (typeof id !== "string") return null;
    if (id.startsWith(RUN)) {
      const item = this.runs.find((run) => run.run.id === id.slice(RUN.length));
      return item ? { ...this.catalogue.describe(id, item.run), eyebrow: item.group.line.entry.label } : null;
    }
    const cell = this.cellOf(id);
    if (!cell) return null;
    const item = this.runs.find((run) => run.slot.arm === cell.arm);
    const column = item.cells.columns[cell.cell], name = item.cells.ids[cell.cell];
    const index = item.run.indexAt(this.player.time);
    const state = item.states ? item.states.text(index, column) : null;
    const line = item.group.line;
    const tumor = line.tumor?.cells?.includes(name);
    const label = item.record.label;
    const at = clock(item.run.t[index], { precise: true });
    const changes = this.changes.filter((change) => change.arm === cell.arm && change.cell === cell.cell);
    const amounts = item.amounts.filter((amount) => amount.record).map((amount) => [`${amount.label} at ${at} (${amount.stated ? "as the driver states it" : "saved"})`, reading(amount.record, amount.record.at(index, column)) || "no value"]);
    return {
      id,
      label: `${this.cellName(item, cell.cell)}, at ${item.slot.label}`,
      eyebrow: line.entry.label,
      kind: "cell",
      plain: `One cell of the tissue in the run at ${item.slot.label}. The chart shows its ${lower(label)} at every saved record, as the experiment's driver states it beside the run; the line through it is the clock.`,
      note: `Every point is a saved record, and nothing is interpolated between them. The state is the driver's own (${item.record.stated?.file || "its file"}), never read from the colour.`,
      chips: [{ label: item.slot.label, title: "The run this cell is shown in." }, ...(tumor ? [{ label: "Tumor", title: line.tumor.source || "" }] : [])],
      figure: this.switchFigure(item, cell.cell, "panel"),
      facts: [
        // On a line the cell is named by its number; the driver's own id stands beside it here, once.
        ...(item.lined ? [["Cell", `${this.cellName(item, cell.cell)}, the driver's ${name}`]] : []),
        ["Run", item.slot.arm],
        [`${label} at ${at}`, reading(item.record, item.record.at(index, column)) || "no value"],
        ...(state ? [["State there, as the driver states it", state]] : []),
        ...amounts,
        ...(item.slot.end ? [[line.endsLabel, item.slot.end]] : []),
      ],
      chart: {
        run: item.run,
        record: item.record,
        index: column,
        player: this.player,
        title: label,
        judged: null,
        levels: item.record.marks || [],
        events: changes.map((change) => ({ time: change.time, label: change.words })),
        eventsSay: "its stated state changed here",
        extra: item.states ? (step) => `state ${item.states.text(step, column)}` : null,
      },
      sections: [
        changes.length
          ? { title: "When its stated state changed", items: changes.map((change) => ({ label: `At ${clock(change.time)}`, detail: `${change.from} to ${change.to}` })) }
          : { title: "When its stated state changed", items: [{ label: "Never in this run", detail: state ? `${state} throughout` : "" }] },
      ],
      related: [],
      sources: line.sources,
    };
  }

  chrome() {
    const line = this.line;
    const doi = paperUrl(this.paper);
    // The model's source whole in the card's sources: its title, as the link to it, then its authors and where it stands
    // (the picture carries it in few words: experimentCredit).
    const paperSource = doi && this.paper.title
      ? { name: this.paper.title, url: doi, holds: [this.paper.byline, this.paper.venue].filter(Boolean).join(", "), licence: this.paper.licence }
      : null;
    const status = this.error ? `The tissue could not be shown: ${this.error}` : this.loading ? "Loading the tissue's runs…" : null;
    const revision = this.runs[0]?.run.info.revision;
    const chrome = {
      quiet: true,
      status,
      // The record's first line of the part (its standing: development work, not judged) heads the stamp, so that it is in sight beside the pictures' captions.
      stamp: [line?.says?.[0]?.replace(/\.$/, ""), line?.entry.short || line?.entry.label, revision ? `engine ${revision.slice(0, 8)}` : null].filter(Boolean).join(" · "),
      timeline: this.runs.length ? { player: this.player, eventWord: "change", stops: true } : null,
      card: line
        ? {
            heading: line.entry.label,
            stats: [],
            text: null,
            own: () => this.cardParts(),
            choices: this.runs.length
              ? [
                  // The arms in view: those the entries put in front (the picture's choice), or every arm, fetched as it comes into view.
                  ...(this.someLeftOut() ? [{ key: "arms", label: "In view", options: [["front", `${this.groups.reduce((sum, group) => sum + (group.front?.length || group.line.runs.length), 0)} arms (the picture's choice)`], ["all", (() => {
                          // Every arm of the part, and what a group beside it keeps then.
                          const own = this.groups.filter((group) => group.role === "main").reduce((sum, group) => sum + group.line.runs.length, 0);
                          const kept = this.groups.filter((group) => group.role === "beside").reduce((sum, group) => sum + (group.everyFront || []).length, 0);
                          return `All ${own}${kept ? `, ${kept} beside` : ""}`;
                        })()]], active: this.everyArm ? "all" : "front", set: (value) => this.setEveryArm(value === "all") }] : []),
                  { key: "time-scale", label: "Time down the maps", options: TIME_SCALES, active: this.scale, set: (value) => this.setScale(value) },
                ]
              : [],
            sources: [
              ...(paperSource ? [paperSource] : []),
              ...line.sources.map((source) => ({ name: source.path, url: this.model.sourceUrl?.(source) || null, holds: source.where, licence: source.revision ? `at ${source.revision.slice(0, 8)}` : "" })),
            ],
          }
        : { heading: "The tissue", stats: [], text: status || "", sources: [] },
      legend: { title: "Shown", items: [] },
    };
    if (this.runs.length) {
      const record = this.runs[0].record;
      const unit = unitSign(record.unit);
      const span = this.breaks.high - this.breaks.low, at = (value) => (value - this.breaks.low) / span;
      chrome.legend.scale = {
        label: record.label,
        unit,
        gradient: this.breaks.css(),
        ticks: [this.breaks.low, 0, this.breaks.high].filter((value, k, all) => all.indexOf(value) === k && value >= this.breaks.low && value <= this.breaks.high).map((value) => ({ at: at(value), text: number(value, 0) })),
        marks: record.marks.map((mark) => ({ at: at(mark.value), text: `${number(mark.value, 1)} ${unit}: ${mark.label}` })),
        said: `The colour of a cell is the experiment's own quantity, stated by its driver beside each run (${record.stated?.file || "its file"}) and copied as stated: not a field of the engine. The scale breaks at the criterion's thresholds. The criterion's own words are in the card.`,
      };
      const species = this.runs[0].amounts.filter((amount) => amount.record);
      const stream = [...(this.pieces?.values() || [])].find((piece) => piece.stream)?.stream;
      chrome.legend.keys = [
        ...(species.length
          ? [
              {
                key: "tissue-bars",
                chips: species.map((amount, m) => ({ colour: this.colours.molecules?.[m], label: amount.label })),
                text: species[0].stated
                  ? `Three dots in a cell: its concentrations at the record shown, as the driver states them beside the run, each as large (by its area) as its share of its largest in the runs in view (${species.map((amount) => `${amount.label} ${number(this.most[amount.id], 1)} ${unitSign(amount.record.unit)}`).join(", ")})`
                  : `Three dots in a cell: its saved amounts at the record shown, each as large (by its area) as its share of its largest in these runs (${species.map((amount) => `${amount.label} ${number(this.most[amount.id] * 1000, 1)} amol`).join(", ")})`,
              },
            ]
          : []),
        // A bead: what crossed a junction, by the species' own name (the summary's), in the beads' colour.
        ...(stream
          ? [
              { key: "ions", chips: [{ colour: this.streamColours().ionCss(), label: speciesWords(line).find((item) => item.id === stream.lanes.find((lane) => lane.species)?.species)?.label || "what crosses" }], text: "A bead on a junction: what its route carried there, as the run saved it, moving the way the record's sign gives" },
              ...stream.keys().filter((key) => key.key !== "ions"),
            ]
          : [{ key: "unplaced", text: "No run in view saved what its junctions carried: no beads" }]),
        { key: "tissue-ring", text: `A ring and a name over a cell: its stated state changed at the record shown (the driver's words)${this.player.speed === FOLLOW ? `, held ${DWELL} s` : ""}` },
        ...(line.tumor ? [{ key: "tissue-bracket", text: `The outline: ${lower(line.tumor.label)} (${line.tumor.source})` }] : []),
        ...(this.blocks?.some((block) => block.maps) ? [{ key: "tissue-line", text: `${this.blocks.every((block) => block.maps) ? "Beside each tissue" : "Beside each line"} its whole run as a map: the same cells across, time running away from the tissue; the bar across it is the clock` }] : []),
        ...(this.bracket ? [{ key: "tissue-threshold", text: `The dashed line: ${lower(this.line.entry.tissue?.bracket?.says || "")}` }] : []),
        ...(this.leftToLegend || []).filter(Boolean).map((text, k) => ({ key: `tissue-ended-${k}`, text })),
        ...(line.refused.length ? [{ key: "tissue-refused", text: "A dashed place: a pick an engine check refused, with no run to show" }] : []),
      ];
      chrome.legend.note = { text: `${this.player.speed === FOLLOW ? `The clock plays the stated changes: each is held ${DWELL} s, the time between two changes passes in a second or less; the timeline's marks are the changes, each named. ` : ""}${this.axisNow?.words || ""}` };
      chrome.legend.folded = true;
    }
    return chrome;
  }

  /**
   * What the card says beyond the experiment's heading: the way to the networks; the example's other parts, one whose
   * entry gives a caption under its caption (the sheet, from the line); the plain lines and the record's own lines; the
   * changes; the criterion; then each group's picks in their places.
   */
  cardParts() {
    const line = this.line;
    if (!line) return [];
    const whole = this.catalogue.experiments.get(line.entry.part_of);
    const others = typeof this.open === "function" ? partsOf(this.model.raw.replays, line.entry.part_of).filter((part) => part.id !== line.id) : [];
    const door = (part) => h("button", { class: "tissue-back tissue-sibling", type: "button", dataset: { part: part.id }, onclick: () => this.open(part.id) }, part.short || part.label);
    const groups = this.groups?.length ? this.groups : [{ id: line.id, line, role: "main", front: line.entry.tissue?.front }];
    return [
      // The way to the example's networks, at the card's head: on a phone the tab's list is a select whose chosen option is the example already.
      typeof this.back === "function" && whole ? h("button", { class: "tissue-back tissue-way-back", type: "button", onclick: () => this.back() }, "The example's networks and sweeps") : null,
      // What a newcomer is looking at, in the record's own sentences, each with its source; what to do first.
      this.introParts(line),
      this.comparisonParts(whole?.comparison),
      // The walk: the line's couplings and its ladder's, each a point to press.
      this.runs.length ? this.walkFigure() : null,
      // The switch of the chosen cell, else of the entry's own: its records in the plane of its two stated concentrations.
      (() => {
        const at = this.runs.length && this.switchCell();
        const figure = at && this.switchFigure(at.item, at.k, "card");
        return figure ? h("section", { class: "tissue-switch-block" }, h("p", { class: "tissue-intro-title" }, `The switch of ${this.cellName(at.item, at.k)}${at.says ? `, ${at.says}` : ""}`), figure) : null;
      })(),
      // The example's other parts, each its own view here: a part with a caption of its own stands under it, in full.
      ...others.map((part) => (part.tissue?.caption ? h("div", { class: "tissue-sibling-block", dataset: { part: part.id } }, h("p", { class: "card-text" }, part.tissue.caption), door(part)) : door(part))),
      h("p", { class: "card-text" }, line.entry.plain),
      h("ul", { class: "tissue-says" }, line.says.map((said) => h("li", {}, said))),
      // Which arms stand in view, and why, while only some do (the picture's choice).
      ...(!this.everyArm ? groups.map((group) => (group.role === "beside" ? group.frontSays : group.line.entry.tissue?.front_says)) : groups.map((group) => (group.role === "beside" ? group.everySays : null))).filter(Boolean).map((said) => h("p", { class: "card-text tissue-front" }, said)),
      // The changes of the runs in view, each a press away: the timeline's marks, in a list.
      this.marks.length
        ? h(
            "details",
            { class: "tissue-changes" },
            h("summary", {}, `Stated changes · ${this.changes.length}`),
            h("ul", {}, this.marks.map((mark) => h("li", {}, h("button", { class: "link-button", type: "button", dataset: { time: String(mark.time) }, onclick: () => (this.player.pause(), this.player.seek(mark.time)) }, mark.label))))
          )
        : null,
      // The criterion in its own words, with its source, as the driver's file gives them.
      ...(this.runs[0]?.record.criterion ? [h("details", { class: "tissue-criterion" }, h("summary", {}, "The criterion, in its own words"), h("p", { class: "card-text" }, `“${this.runs[0].record.criterion.words}”`), h("p", { class: "card-text tissue-criterion-source" }, `Its source, as the file gives it: ${this.runs[0].record.criterion.source}`))] : []),
      ...groups.map((group) =>
        h(
          "div",
          { class: "tissue-slots", role: "group", "aria-label": group.role === "main" ? "The picks, in the order of D" : group.caption, dataset: { group: group.id } },
          h("span", { class: "seg-label" }, group.role === "main" ? `Picks · ${group.line.slots.length}` : `${group.caption} · ${group.line.slots.length}`),
          ...group.line.slots.map((slot) =>
            h(
              "div",
              { class: `tissue-slot${slot.kind === "refused" ? " is-refused" : ""}`, dataset: { arm: slot.arm } },
              h("b", {}, [slot.label, where(slot, null)].filter(Boolean).join(" · ")),
              h("span", {}, slot.kind === "refused" ? group.line.refusedWords : slot.end || ""),
              slot.kind === "run" && this.runs.some((item) => item.slot === slot) ? h("button", { class: "tissue-open", type: "button", onclick: () => this.onShown?.(RUN + slot.id) }, "Run details") : null
            )
          ),
          h("p", { class: "card-text tissue-ends-said" }, group.line.entry.tissue?.ends_says || `${group.line.endsLabel}.`)
        )
      ),
    ].filter(Boolean);
  }

  /**
   * The cell whose switch the card draws: the chosen cell, else the entry's own (`tissue.switch.cell`: the tumour's edge
   * cell of an arm in front), where its run is in view. { item, k, says } or null.
   */
  switchCell() {
    const chosen = this.selected && this.runs.find((item) => item.slot.arm === this.selected.arm);
    if (chosen) return { item: chosen, k: this.selected.cell, says: "the cell chosen" };
    const cfg = this.line?.entry.tissue?.switch?.cell, says = this.line?.entry.tissue?.switch?.cell_says || "";
    let item = cfg && this.runs.find((run) => run.slot.arm === cfg.arm);
    // Where the walk brought a coupling in place of the entry's arm, the same cell of the arm brought in, its caption
    // saying which arm.
    if (cfg && !item && this.walk?.replace === cfg.arm) {
      item = this.runs.find((run) => run.slot.arm === this.walk.slot.arm);
      const k = item ? item.cells.ids.indexOf(cfg.cell) : -1;
      const kind = says.split(", at ")[0];
      return item && k >= 0 ? { item, k, says: `${kind}, at ${item.slot.short}${item.slot.where ? ` · ${item.slot.where}` : ""}` } : null;
    }
    const k = item ? item.cells.ids.indexOf(cfg.cell) : -1;
    return item && k >= 0 ? { item, k, says } : null;
  }

  /** The room across the card for a drawing, in pixels: a phone's card, and any other window's. */
  cardWidth() {
    return isPhone(this.stage?.width) ? 192 : 244;
  }

  /**
   * The switch of one cell (the entry's `tissue.switch`: two stated concentrations, x and y): every saved record of the
   * cell a point in their plane, coloured as the cell is at that record; the criterion's two lines (x minus y at its two
   * thresholds), the three bands between them named as the criterion names them; the record shown ringed. Only stated
   * values, and no curve the records do not hold. Returns an element, its ring kept up to the clock by draw().
   */
  switchFigure(item, k, place, { compact = false, title = null } = {}) {
    const cfg = this.line?.entry.tissue?.switch;
    const xr = cfg && item.amounts.find((amount) => amount.id === cfg.x)?.record, yr = cfg && item.amounts.find((amount) => amount.id === cfg.y)?.record;
    if (!xr || !yr || !item.record.marks?.length) return null;
    const column = item.cells.columns[k], n = item.run.count;
    const xs = Array.from({ length: n }, (_, i) => xr.at(i, column)), ys = Array.from({ length: n }, (_, i) => yr.at(i, column));
    const top = Math.max(10, Math.ceil(Math.max(...xs, ...ys) / 10) * 10);
    // As wide as its place gives it, so that its words are seen at the size they are written.
    const W = compact ? 200 : place === "panel" ? 260 : this.cardWidth(), H = compact ? 162 : Math.round(0.87 * W), left = 42, bottom = 34, right = 10, upper = 10;
    const sx = (v) => left + (Math.max(0, v) / top) * (W - left - right), sy = (v) => H - bottom - (Math.max(0, v) / top) * (H - bottom - upper);
    const marks = item.record.marks.map((mark) => mark.value).sort((a, b) => a - b);
    const [low, high] = [marks[0], marks[marks.length - 1]];
    // The criterion's lines: x - y = high (E beyond it) and x - y = low (M beyond it), inside the plot.
    const lineAt = (d) => (d >= 0 ? [[d, 0], [top, top - d]] : [[0, -d], [top + d, top]]);
    const words = (mark, pattern) => (item.record.marks.find((m) => m.value === mark)?.label || "").match(pattern)?.[1] || "";
    const above = words(high, /(\w+) above/), below = words(low, /(\w+) below/), between = words(low, /, (.+) between/);
    const letter = (name, fallback) => (/\(([A-Z])\)/.exec(name)?.[1] || name.charAt(0).toUpperCase() || fallback);
    const ink = this.stage?.palette?.fg || "#12283a", muted = this.stage?.palette?.muted || "#566878";
    const dots = xs.map((x, i) => {
      const rgb = this.breaks.colour(item.record.at(i, column));
      return svg("circle", { cx: sx(x).toFixed(1), cy: sy(ys[i]).toFixed(1), r: 1.9, fill: `rgb(${rgb.map((c) => Math.round(c * 255)).join(",")})` });
    });
    const ring = svg("circle", { r: 5.5, fill: "none", stroke: ink, "stroke-width": 2 });
    const figure = h(
      "figure",
      { class: "tissue-switch" },
      svg(
        "svg",
        { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": `${xr.label ? headOf(xr.label) : "x"} against ${yr.label ? headOf(yr.label) : "y"}, every saved record of ${this.cellName(item, k)}` },
        svg("rect", { x: left, y: upper, width: W - left - right, height: H - bottom - upper, fill: "none", stroke: muted, "stroke-opacity": 0.4 }),
        ...[low, high].map((d) => { const [[x0, y0], [x1, y1]] = lineAt(d); return svg("line", { x1: sx(x0), y1: sy(y0), x2: sx(x1), y2: sy(y1), stroke: ink, "stroke-width": 1.2, "stroke-dasharray": "4 3" }); }),
        // E's name in its band's open middle (its records gather at its far corner), M's at its band's top left.
        svg("text", { x: sx(top * 0.55), y: H - bottom - 6, "text-anchor": "middle", class: "tissue-switch-band" }, `${letter(above, "E")} · ${above}`),
        svg("text", { x: left + 4, y: upper + 12, class: "tissue-switch-band" }, `${letter(below, "M")} · ${below}`),
        svg("text", { x: sx(top * 0.62), y: sy(top * 0.62) - 9, "text-anchor": "middle", transform: `rotate(-${(Math.atan2(H - bottom - upper, W - left - right) * 180) / Math.PI} ${sx(top * 0.62)} ${sy(top * 0.62) - 9})`, class: "tissue-switch-band" }, `${letter(between, "X")} · ${between.replace(/\s*\([A-Z]\)$/, "")}`),
        ...dots,
        ring,
        ...[0, top / 2, top].map((v) => svg("text", { x: sx(v), y: H - bottom + 14, "text-anchor": "middle", class: "tissue-switch-tick" }, String(v))),
        ...[0, top / 2, top].map((v) => svg("text", { x: left - 5, y: sy(v) + 4, "text-anchor": "end", class: "tissue-switch-tick" }, String(v))),
        svg("text", { x: (left + W - right) / 2, y: H - 4, "text-anchor": "middle", class: "tissue-switch-axis" }, `${xr.label ? headOf(xr.label) : "x"} (${unitSign(xr.unit)})`),
        svg("text", { x: 11, y: (upper + H - bottom) / 2, "text-anchor": "middle", transform: `rotate(-90 11 ${(upper + H - bottom) / 2})`, class: "tissue-switch-axis" }, `${yr.label ? headOf(yr.label) : "y"} (${unitSign(yr.unit)})`)
      ),
      compact
        ? h("figcaption", {}, title || `The switch of ${this.cellName(item, k)} at ${item.slot.short}: each saved record a point; the ring, the record shown`)
        : h("figcaption", {}, `Every saved record of ${this.cellName(item, k)} at ${item.slot.short} is a point, as the driver states it; the dashed lines are ${lower(headOf(item.record.label))} at ${number(high, 0)} and at ${number(low, 0)} (the criterion); the ring is the record shown.`)
    );
    (this.switchRings ||= new Map()).set(place, { item, column, ring, sx, sy, xs, ys });
    this.moveSwitchRings();
    return figure;
  }

  /**
   * The walk (the entry's `tissue.walk`): for each coupling of the line and of its walk's part (the ladder), a row of the
   * note's tables as the overlay holds it (`walk.points`: the tumor's cells E at the end, whether every cell is, and the
   * first record with every cell E where the note gives it); the threshold the search reported marked. Its D is the
   * catalogue's (no run is fetched to draw it); a point pressed brings its run into the line's rows (walkTo), fetched
   * then. Nothing is drawn between two couplings.
   */
  walkFigure({ compact = 0 } = {}) {
    const walk = this.line?.entry.tissue?.walk, other = this.walkLine();
    if (!walk || !other) return null;
    const slots = [...this.line.runs, ...other.runs];
    const points = (walk.points || [])
      .map((row) => ({ slot: slots.find((slot) => slot.arm === row.arm), end: row }))
      .filter((point) => point.slot)
      .sort((a, b) => a.slot.value - b.slot.value);
    if (points.length < 2) return null;
    const x2 = points.find((point) => point.slot.place?.x2)?.slot.place.x2;
    const positive = points.filter((point) => point.slot.value > 0).map((point) => Math.log10(point.slot.value));
    const lo = Math.min(...positive) - 0.08, hi = Math.max(...positive) + 0.08;
    // As wide as its place gives it, so that its words are seen at the size they are written. Each chart's name stands over
    // it, at its left. On the picture (`compact`: its width there) it is wide and low, so that the lines over it keep their height.
    const W = compact || this.cardWidth(), left = 44, right = 10, zeroGap = 22, top1 = 19, h1 = compact ? 32 : 78, gap = compact ? 19 : 26, h2 = compact ? 30 : 64, H = top1 + h1 + gap + h2 + (compact ? 34 : 50);
    // D on a log scale, its ticks at 1, 2 and 5 of each power of ten in the walk's range, read in the power of its least
    // value ("5, 10, 20, 50" for 5e-15 to 5e-14); D = 0 stands apart at the left, past a break.
    const sx = (value) => (value > 0 ? left + zeroGap + ((Math.log10(value) - lo) / (hi - lo)) * (W - left - zeroGap - right) : left + 6);
    const power = Math.floor(lo + 0.08);
    const ticks = [];
    for (let e = Math.floor(lo); e <= Math.ceil(hi); e++) for (const m of [1, 2, 5]) if (Math.log10(m * 10 ** e) >= lo && Math.log10(m * 10 ** e) <= hi) ticks.push(m * 10 ** e);
    // The power of ten raised in the drawing itself (the font may lack superscript signs).
    const tenTo = (rest) => ["10", svg("tspan", { dy: -5 }, String(power).replace("-", "−")), svg("tspan", { dy: 5 }, rest)];
    // The tumor's cells as the packages state them (its summary's tumor_cells).
    const tumor = this.line.tumor?.cells?.length || Math.max(1, ...points.map((point) => point.end.tumor_E));
    const sy1 = (n) => top1 + h1 - (n / Math.max(1, tumor)) * h1;
    const times = points.map((point) => point.end.all_E_first_s).filter((time) => Number.isFinite(time) && time > 0);
    const tlo = Math.log10(Math.min(...times)) - 0.1, thi = Math.log10(Math.max(...times)) + 0.1;
    const sy2 = (time) => top1 + h1 + gap + h2 - ((Math.log10(time) - tlo) / (thi - tlo)) * h2;
    const ink = this.stage?.palette?.fg || "#12283a", muted = this.stage?.palette?.muted || "#566878", accent = this.colours.accent || "#1f6fd0";
    const inView = new Set(this.runs.filter((item) => item.group.role === "main").map((item) => item.slot.arm));
    const press = (arm) => (event) => {
      if (event.type === "keydown" && event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault?.();
      this.walkTo(arm);
    };
    const dot = (point, cx, cy) => {
      const shown = inView.has(point.slot.arm), all = point.end.every_E === true;
      const said = `${point.slot.label}${point.slot.where ? ` (${point.slot.where})` : ""}: ${point.end.end}; ${point.end.tumor_E} of the tumor's ${tumor} cells E${point.end.all_E_first_s ? `; every cell E first at ${clock(point.end.all_E_first_s)}` : ""}`;
      const g = svg(
        "g",
        { class: `tissue-walk-point${shown ? " is-shown" : ""}`, role: "button", tabindex: 0, "data-arm": point.slot.arm, "aria-label": `${said}. Press to show its run in the line's rows.` },
        svg("title", {}, said),
        svg("circle", { cx, cy, r: 9, fill: "transparent" }),
        svg("circle", { cx, cy, r: shown ? 5 : 4, fill: all ? accent : "none", stroke: shown ? ink : accent, "stroke-width": shown ? 2.2 : 1.6 })
      );
      g.addEventListener("click", press(point.slot.arm));
      g.addEventListener("keydown", press(point.slot.arm));
      return g;
    };
    const xLine = x2 ? sx(x2) : null;
    const tick = (time) => (time < 3600 ? `${Math.round(time / 60)} min` : `${number(time / 3600, 1)} h`);
    const figure = h(
      "figure",
      { class: "tissue-walk" },
      svg(
        "svg",
        { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "group", "aria-label": walk.title },
        // The upper chart: the tumor's cells E at the end.
        svg("rect", { x: left, y: top1, width: W - left - right, height: h1, fill: "none", stroke: muted, "stroke-opacity": 0.35 }),
        ...[0, tumor / 2, tumor].map((n) => svg("text", { x: left - 5, y: sy1(n) + 4, "text-anchor": "end", class: "tissue-switch-tick" }, String(n))),
        svg("text", { x: left, y: top1 - 8, class: "tissue-switch-axis" }, "tumor cells E"),
        // The lower chart: the first record with every cell E, where every cell ends E (a log scale of time).
        svg("rect", { x: left, y: top1 + h1 + gap, width: W - left - right, height: h2, fill: "none", stroke: muted, "stroke-opacity": 0.35 }),
        ...[Math.min(...times), Math.max(...times)].map((time) => svg("text", { x: left - 5, y: sy2(time) + 4, "text-anchor": "end", class: "tissue-switch-tick" }, tick(time))),
        svg("text", { x: left, y: top1 + h1 + gap - 4, class: "tissue-switch-axis" }, "all E first"),
        // The threshold the search reported.
        ...(xLine ? [svg("line", { x1: xLine, x2: xLine, y1: top1 - 4, y2: top1 + h1 + gap + h2, stroke: ink, "stroke-dasharray": "3 3", "stroke-width": 1.1 }), svg("text", { x: xLine + 4, y: top1 + h1 + gap - 4, class: "tissue-switch-band" }, "x2")] : []),
        // D's axis: 0 apart at the left past a break, then a log scale with its ticks.
        ...[top1, top1 + h1 + gap].map((y0, k) => svg("line", { x1: left + zeroGap - 5, x2: left + zeroGap - 5, y1: y0, y2: y0 + (k ? h2 : h1), stroke: muted, "stroke-opacity": 0.6, "stroke-dasharray": "2 2" })),
        svg("text", { x: left + 6, y: top1 + h1 + gap + h2 + 14, "text-anchor": "middle", class: "tissue-switch-tick" }, "0"),
        ...ticks.flatMap((value) => [
          svg("line", { x1: sx(value), x2: sx(value), y1: top1 + h1 + gap + h2, y2: top1 + h1 + gap + h2 + 3, stroke: muted }),
          svg("text", { x: sx(value), y: top1 + h1 + gap + h2 + 14, "text-anchor": "middle", class: "tissue-switch-tick" }, number(value / 10 ** power, 0)),
        ]),
        svg("text", { x: W / 2, y: H - (compact ? 3 : 19), "text-anchor": "middle", class: "tissue-switch-axis" }, "D (", ...tenTo(` ${this.line.parameter.unit})${compact ? ", log; 0 apart" : ", a log scale;"}`)),
        compact ? null : svg("text", { x: W / 2, y: H - 4, "text-anchor": "middle", class: "tissue-switch-axis" }, "D = 0 apart at the left"),
        ...points.map((point) => dot(point, sx(point.slot.value), sy1(point.end.tumor_E))),
        ...points.filter((point) => point.end.all_E_first_s).map((point) => dot(point, sx(point.slot.value), sy2(point.end.all_E_first_s)))
      ),
      h(
        "figcaption",
        {},
        h("span", { class: "tissue-walk-describe" }, `Each point a coupling: above, how many of the tumor's ${tumor} cells are E at the end (filled where every cell is); below, the first record at which every cell is E. ${walk.points_says || ""} The dashed line: ${walk.threshold}. Press a point to show its run in the line's rows. `),
        h("span", { class: "tissue-walk-caution" }, other.entry.tissue?.caution || "")
      )
    );
    return h(
      "section",
      { class: "tissue-walk-block" },
      h("p", { class: "tissue-intro-title" }, compact ? walk.short || walk.title : walk.title),
      figure,
      this.walk ? h("button", { class: "tissue-back", type: "button", onclick: () => this.walkTo(this.line.runs[0].arm) }, walk.restore) : null
    );
  }

  /** Each switch's ring to the record at the clock. */
  moveSwitchRings() {
    for (const { item, ring, sx, sy, xs, ys } of this.switchRings?.values() || []) {
      const i = item.run.indexAt(this.player.time);
      ring.setAttribute("cx", sx(xs[i]).toFixed(1));
      ring.setAttribute("cy", sy(ys[i]).toFixed(1));
    }
  }

  /**
   * The block "What you are looking at" (the entry's `tissue.intro`): what to do first, then the record's own sentences,
   * each with a link to its source; the first few in sight (one on a narrow window), the rest folded.
   */
  /**
   * A cell's name where a visitor reads it: on a line its number along the line, counted from one as the note's tables
   * count them and as a change's name says it ("cell 6"); on a sheet the run's own id ("c3_3").
   */
  cellName(item, k) {
    return item.lined ? `cell ${k + 1}` : item.cells.ids[k];
  }

  /** An intro sentence's source, as the card gives it: its place in the note ("In short", "§7.1"), linked at its revision. */
  sourceLink(item) {
    const where = String(item.source?.where || "");
    const short = /^Section ([\d.]+)/.exec(where)?.[1] ? `§${/^Section ([\d.]+)/.exec(where)[1]}` : where.split(" (")[0];
    const url = item.source ? this.model.sourceUrl?.(item.source) : null;
    const title = item.source ? `${item.source.path}, ${where}${item.source.revision ? `, at ${item.source.revision.slice(0, 8)}` : ""}` : "";
    return url ? h("a", { class: "tissue-intro-source", href: url, target: "_blank", rel: "noopener", title }, short) : h("span", { class: "tissue-intro-source", title }, short);
  }

  introParts(line) {
    const intro = line.entry.tissue?.intro;
    if (!intro?.items?.length) return null;
    const shown = isPhone(this.stage?.width) ? intro.shown_narrow ?? 1 : intro.shown ?? intro.items.length;
    const said = (item) => h("p", { class: "tissue-intro-says" }, item.says, " ", this.sourceLink(item));
    return h(
      "section",
      { class: "tissue-intro", "aria-label": intro.title },
      h("p", { class: "tissue-intro-title" }, intro.title),
      intro.first ? h("p", { class: "tissue-intro-first" }, h("span", { class: "tissue-intro-play", "aria-hidden": "true" }), intro.first) : null,
      ...intro.items.slice(0, shown).map(said),
      intro.items.length > shown ? h("details", { class: "tissue-intro-more" }, h("summary", {}, intro.more || "More"), ...intro.items.slice(shown).map(said)) : null
    );
  }

  comparisonParts(comparison) {
    if (!comparison?.items?.length) return null;
    return h("details", { class: "tissue-comparison tissue-intro-more" },
      h("summary", {}, comparison.title),
      comparison.items.map((item) => h("p", { class: "tissue-intro-says" }, h("strong", {}, item.label), " · ", item.says, " ", this.sourceLink(item)))
    );
  }

  setScale(value) {
    if (!TIME_SCALES.some(([id]) => id === value) || value === this.scale) return;
    this.scale = value;
    this.build();
    this.onChrome?.();
    this.stage?.invalidate();
  }

  applyPalette() {
    this.colours = readTissueColours(this.stage?.host);
    if (this.breaks) this.breaks.setColours(this.colours);
    if (this.runs.length) this.build();
    if (this.active) this.onChrome?.();
    this.stage?.invalidate();
  }

  dispose() {
    this.dropPieces();
    disposeTree(this.root);
  }
}

/** A slot's place against the threshold as the summary states it ("x2/4"), with what x2 is where the entry says it; none for D = 0's "0". */
function where(slot, placeSays) {
  return slot.where && /x2/.test(slot.where) ? `${slot.where}${placeSays ? `, ${placeSays}` : ""}` : null;
}

/** A part's species by name, as its run folder's summary states them (`species`: id to name), in their order. */
function speciesWords(line) {
  const said = line?.species;
  return said && typeof said === "object" ? Object.entries(said).map(([id, label]) => ({ id, label })) : [];
}

/** Whether a run's cells stand on one line (a tissue line), not over a plane (a sheet): their polygons' middles share one y. */
function isLine(run) {
  const { vertices = [], faces = [] } = run.sets.get("cell")?.geometry || {};
  const middles = faces.map((face) => face.reduce((sum, index) => sum + vertices[index][1], 0) / face.length);
  const xs = vertices.map(([x]) => x), span = Math.max(...xs) - Math.min(...xs) || 1;
  return middles.length > 1 && middles.every((y) => Math.abs(y - middles[0]) <= 1e-6 * span);
}

/** A stated quantity's own label, to its first clause: "miR200 in each cell, in µM; …" is "miR200". */
function headOf(label) {
  return String(label || "").split(/ in each cell|[;,]/)[0].trim() || String(label || "");
}

/** Whether a saved total never changes in the run (a run with no coupling carries nothing). */
function allStill(run, record) {
  for (let k = 1; k < run.count; k++) for (let e = 0; e < record.width; e++) if (record.at(k, e) !== record.at(0, e)) return false;
  return true;
}

/** The cells of a run as its view places them along the line: x from the first cell's left edge, each radius, and the record's column for each. */
export function cellsOf(run) {
  const set = run.sets.get("cell");
  const ids = (set?.ids || []).filter((id) => id !== null);
  const geometry = set?.geometry;
  const spheres = geometry?.kind === "spheres" && Array.isArray(geometry.centres) && geometry.centres.length === ids.length;
  const radius = ids.map((_, k) => (spheres ? Number(Array.isArray(geometry.radius) ? geometry.radius[k] : geometry.radius) || PITCH / 2 : PITCH / 2));
  const along = ids.map((_, k) => (spheres ? Number(geometry.centres[k][0]) : k * PITCH));
  const start = Math.min(...along.map((x, k) => x - radius[k]));
  const x = along.map((value) => value - start);
  const width = Math.max(...x.map((value, k) => value + radius[k]));
  const columns = ids.map((_, k) => k); // the record's columns follow the set's order (src/replay/run.js)
  return {
    ids,
    count: ids.length,
    x,
    radius,
    width,
    columns,
    /** The cell whose column holds a place along the line, or null. */
    columnAt(offset) {
      for (let k = 0; k < ids.length; k++) if (offset >= x[k] - radius[k] && offset < x[k] + radius[k]) return k;
      return null;
    },
  };
}

/** The seams between joined cells, in the ink's tone: every junction of these runs is drawn alike. */
function paintSeams(seams, ink) {
  const colour = seams.geometry.attributes.color;
  for (let k = 0; k < seams.quads.length * 4; k++) colour.array.set([ink.r, ink.g, ink.b, 0.35], k * 4);
  colour.needsUpdate = true;
}

/** A short channel across the gap between each pair of joined cells' rims: the junction, at the middle of the cells' thickness. */
function channelMesh(run, sheet, thick, ink) {
  const junctions = run.sets.get("junction");
  if (junctions?.geometry?.kind !== "links" || junctions.geometry.between !== "cell") return null;
  const ends = junctions.geometry.ends;
  const mesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 14).rotateZ(Math.PI / 2), new THREE.MeshStandardMaterial({ color: ink, roughness: 0.6, metalness: 0, transparent: true, opacity: 0.6, toneMapped: false }), ends.length);
  const matrix = new THREE.Matrix4(), quaternion = new THREE.Quaternion(), along = new THREE.Vector3(1, 0, 0);
  ends.forEach(([a, b], k) => {
    const one = sheet.cells[a], other = sheet.cells[b];
    const dx = other.centre[0] - one.centre[0], dz = other.centre[1] - one.centre[1], apart = Math.hypot(dx, dz) || 1;
    // From well inside one cell's rim to well inside the other's: the channel is seen between the two.
    const length = Math.max(apart - (one.radius + other.radius) * 0.72, 0.1 * sheet.pitch);
    quaternion.setFromUnitVectors(along, new THREE.Vector3(dx / apart, 0, dz / apart));
    matrix.compose(new THREE.Vector3((one.centre[0] + other.centre[0]) / 2, thick * 0.5, (one.centre[1] + other.centre[1]) / 2), quaternion, new THREE.Vector3(length, 0.09 * sheet.pitch, 0.09 * sheet.pitch));
    mesh.setMatrixAt(k, matrix);
  });
  mesh.userData.unpickable = true;
  return mesh;
}

/** One flat ring for each cell, shown where its stated state changed at the record shown. */
function ringMesh(count, hex) {
  const mesh = new THREE.InstancedMesh(new THREE.RingGeometry(0.92, 1.1, 48).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: new THREE.Color(hex), toneMapped: false, side: THREE.DoubleSide }), count);
  const hidden = new THREE.Matrix4().makeScale(0, 0, 0);
  for (let k = 0; k < count; k++) mesh.setMatrixAt(k, hidden);
  mesh.userData.unpickable = true;
  mesh.renderOrder = 7;
  return mesh;
}

/** The whole run as a flat map on the ground: a band for each cell and each saved record, from its time to the next, in the colour of its value. */
function mapMesh(item, x0, z0, width, depth, bandsNow, breaks) {
  const { cells, record } = item;
  const count = cells.count * bandsNow.length;
  const positions = new Float32Array(count * 18), colours = new Float32Array(count * 18);
  const colour = new THREE.Color(), rgb = [0, 0, 0], w = width / cells.count;
  let v = 0;
  for (let k = 0; k < cells.count; k++) {
    const xa = x0 + k * w, xb = xa + w;
    for (const band of bandsNow) {
      const za = z0 + band.from * depth, zb = z0 + band.to * depth;
      breaks.colour(record.at(band.k, cells.columns[k]), rgb);
      colour.setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
      for (const [x, z] of [[xa, za], [xa, zb], [xb, zb], [xa, za], [xb, zb], [xb, za]]) {
        positions.set([x, 0.02, z], v * 3);
        colours.set([colour.r, colour.g, colour.b], v * 3);
        v++;
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colours, 3));
  geometry.computeBoundingSphere();
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ vertexColors: true, toneMapped: false, side: THREE.DoubleSide }));
  mesh.name = "space-time";
  return mesh;
}

function lineLoop(points, colour) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map(([x, y, z]) => new THREE.Vector3(x, y, z)));
  return new THREE.LineLoop(geometry, new THREE.LineBasicMaterial({ color: colour, toneMapped: false }));
}

/** A rectangle's edges on the ground, x0..x1 by z0..z1, a little above it. */
function rectLines(x0, x1, z0, z1, colour, y = 0.03) {
  return lineLoop([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], colour);
}

/** A dashed line on the ground from one point to another. */
function dashedLine(from, to, colour, dashSize = 3, gapSize = 2) {
  const geometry = new THREE.BufferGeometry().setFromPoints([from, to]);
  const line = new THREE.LineSegments(geometry, new THREE.LineDashedMaterial({ color: colour, dashSize, gapSize, toneMapped: false }));
  line.computeLineDistances();
  return line;
}

function dashedRect(x0, x1, z0, z1, colour) {
  const line = rectLines(x0, x1, z0, z1, colour);
  line.material = new THREE.LineDashedMaterial({ color: colour, dashSize: 1.6, gapSize: 1.2, toneMapped: false });
  line.computeLineDistances();
  return line;
}

/** The convex hull of points in a plane (Andrew's monotone chain). */
function convexHull(points) {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lowerHull = [], upperHull = [];
  for (const point of sorted) {
    while (lowerHull.length >= 2 && cross(lowerHull[lowerHull.length - 2], lowerHull[lowerHull.length - 1], point) <= 0) lowerHull.pop();
    lowerHull.push(point);
  }
  for (const point of [...sorted].reverse()) {
    while (upperHull.length >= 2 && cross(upperHull[upperHull.length - 2], upperHull[upperHull.length - 1], point) <= 0) upperHull.pop();
    upperHull.push(point);
  }
  return [...lowerHull.slice(0, -1), ...upperHull.slice(0, -1)];
}

/** A convex ring pushed out by `distance` along each corner's mean outward normal. */
function offsetRing(ring, distance) {
  const n = ring.length;
  // The hull runs anticlockwise in (x, y): an edge's outward normal is its direction turned a quarter clockwise.
  return ring.map((point, k) => {
    const before = ring[(k + n - 1) % n], after = ring[(k + 1) % n];
    const normal = (a, b) => {
      const dx = b[0] - a[0], dy = b[1] - a[1], length = Math.hypot(dx, dy) || 1;
      return [dy / length, -dx / length];
    };
    const [ax, ay] = normal(before, point), [bx, by] = normal(point, after);
    let nx = ax + bx, ny = ay + by;
    const length = Math.hypot(nx, ny) || 1;
    nx /= length;
    ny /= length;
    const cos = Math.max(0.3, nx * ax + ny * ay);
    return [point[0] + (nx * distance) / cos, point[1] + (ny * distance) / cos];
  });
}
