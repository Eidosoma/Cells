// The way out from the sheet of cells to the organ it lies on and on to the whole body: one figure for both (body_parts.js), one ring that says where
// the sheet lies, one ground behind them and one lamp.
//
// The figure comes ready-made (body_file.js). Until it has come, and wherever there is none (a species or a stage of life without forms, a page for the
// disk or the artifact, a file that cannot be read), the outline stands (outline_parts.js); then the one gives way to the other. The outline stands too while
// colours say a status, a flux shows or a saved run plays: there a part that nothing simulates is a sketch.
//
// A figure's file is fetched ahead, once the first picture stands and the page has nothing else to do, or, where the browser saves data or is a phone's, when the
// camera leaves the cell outward. Made ready in pieces (core/making.js), it is on the card before it is shown. Where the visitor is there first, that is a wait, and the
// page's bar shows it (core/waits.js).

import * as THREE from "../three.js";
import { isWide } from "../core/border.js";
import { LATER, shadersOf } from "../core/making.js";
import { RULES } from "../core/quality.js";
import { CURVES } from "../core/stage.js";
import { waits } from "../core/waits.js";
import { GRAINS, bodyPath, fetchBody, grainOf, heightRound, readBody } from "./body_file.js";
import { BodyShape, Figure } from "./body_parts.js";
import { apart, drawnOn, placeFor, viewOf } from "./body_words.js";
import { quiet } from "./cell_levels.js";
import { UNDER, broadLines } from "./outline_parts.js";
import WORDS from "../../data/species/bodies/words.mjs";

/** How long what is made in one frame may take while the camera moves, and how long the figure takes to come, in milliseconds. */
const MOVING_MS = 5, COMES = 450;
/** A view that moves by itself leaves the browser no idle moment: after so long without one, what lies ahead is fetched all the same. */
const MOVES_ON = 1500;
/**
 * The ring, in the page's pixels: its ink and the pale casing on both sides of it; the smallest radius at which the sheet's own size is still a ring to be seen, and
 * the one it has where the sheet is far too small for that. And how many points it has.
 */
const RING = { ink: 2.4, casing: 5.4, seen: 5, least: 15, points: 96 };
const INKS = { light: { casing: 0xffffff, ink: 0x8a2f12, leader: 0x0b1f2c }, dark: { casing: 0x04090d, ink: 0xffd9a0, leader: 0xe6edf3 } };
/** How far apart lines of words stand that belong together, in the page's pixels. */
const LINE_GAP = 6;
/** Of the page's width, in its pixels: how far a drawing keeps from the cards at its sides, and what the list of the scales takes at the right where no panel stands. On a wide window the cards stand at the sides. */
const CLEAR = 26, LIST = 160;
/** How much farther back a stop may stand for it, at most; an organ's no farther than where it begins to give way to the body. */
const BACK = { organ: 1.25, organism: 2 };
const smooth = (a, b, x) => { const t = a === b ? Number(x >= b) : Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }; // two stops may stand at one distance

/** Whether the browser asks to save data or is a phone's: then nothing is fetched before the way there is taken. */
export function sparing({ navigator, matchMedia, screen } = globalThis) {
  return Boolean(navigator?.connection?.saveData) || Boolean(matchMedia?.("(pointer: coarse)").matches && Math.min(screen.width, screen.height) < RULES.phoneSide);
}

/** The radius the ring is drawn with, in micrometres: the sheet's own as long as that is a ring to be seen, and larger from there. */
export function ringOn(sheet, perPixel) {
  const own = sheet / perPixel;
  return own >= RING.seen ? sheet : perPixel * (RING.seen + (RING.least - RING.seen) * smooth(0, 0.6, 1 - own / RING.seen));
}

/** A ring of that radius on the plane that lies best on the skin round it (`heightAt(turn)`), a hair above: a ring everywhere, where the skin's own bumps would bend it out of shape. */
export function roundOn(heightAt, radius, count = RING.points) {
  let lies = 0, east = 0, south = 0; // the plane's height in the middle, and its slope along x and z
  for (let i = 0; i < count; i++) { const turn = (i / count) * 2 * Math.PI, height = heightAt(turn); lies += height / count; east += (2 * height * Math.cos(turn)) / (count * radius); south += (2 * height * Math.sin(turn)) / (count * radius); }
  const steep = Math.hypot(east, south), [cos, sin] = steep ? [east / steep, south / steep] : [1, 0], along = 1 / Math.hypot(1, steep); // of a step up the slope, so much lies along the ground
  return Array.from({ length: count }, (_, i) => {
    const turn = (i / count) * 2 * Math.PI, up = radius * Math.cos(turn) * along, over = radius * Math.sin(turn);
    return [up * cos - over * sin, lies + up * steep + Math.max(1, 0.01 * radius), up * sin + over * cos];
  });
}

/** What is written of the ring: a species' own words (`note`) where they are true of it as it is drawn, and else as much as holds for any. */
export function ringSays(note, sheet, perPixel) {
  const exact = ringOn(sheet, perPixel) === sheet;
  if (exact !== /not to scale/.test(note)) return note;
  return exact ? "The sheet, to scale" : `Here lies the sheet, ${Number((sheet / 500).toPrecision(2))} mm across: hard to see so small, so its ring is not to scale`;
}

export class Bodies {
  constructor(lens) {
    Object.assign(this, { lens, stops: [], ref: null, figure: null, kept: new Map(), files: new Map(), here: 0, there: 0, near: 0, idle: false, work: null, still: null, told: {}, ring: null, leader: null });
    this.group = new THREE.Group(); // the ring and what leads to its words
    this.group.userData.unpickable = true;
    this.group.visible = false;
    lens.root.add(this.group);
    this.drawing = () => this.follow();
    lens.stage.beforeDraw?.add(this.drawing);
  }

  // ------------------------------------------------------------ what there is to show

  /** After the lens has built a species or a stage of one: which of its levels a figure stands for. */
  build() {
    const { lens } = this, { outlines, levels, zones, ranges } = lens, names = ["organ", "organism"].filter((name) => outlines[name]), ref = names.length ? levels[names[0]].shape.ref : null;
    this.stops = names.map((name) => ({ name, level: levels[name], outline: outlines[name], zone: zones.find((zone) => zone.name === name), own: levels[name].shape.ref === ref, said: null }));
    this.work?.();
    this.work = null;
    if (ref !== this.ref) {
      this.figure?.wear(null);
      Object.assign(this, { ref, figure: null, here: 0 });
      if (ref && GRAINS.some((grain) => this.pathOf(grain))) {
        this.figure = this.kept.get(ref) ?? new Figure(lens.stage.renderer);
        this.kept.delete(ref);
        this.kept.set(ref, this.figure); // the last ones are kept, for a way back to them
        for (const [old, figure] of this.kept) if (this.kept.size > 2) (figure.dispose(), this.kept.delete(old));
        this.figure.clearance = this.clearance = lens.model.raw.shapes[ref].tissue_on?.clearance_um ?? 0;
        lens.root.add(this.figure.group);
      }
    }
    // The figure is a surface at any distance: it comes in as the sheet goes, under it, however far it is from there to the organ's own stop.
    const first = names[0] && ranges[names[0]].in, sheet = ranges.tissue?.out;
    this.range = first && sheet ? [Math.min(first[0], 0.8 * sheet[0]), Math.min(first[1], 0.8 * sheet[1])] : (first ?? [0, 0]);
    if (this.figure) this.figure.lit(...this.stops.map((stop) => this.viewAt(stop)));
    this.layRing(sheet);
    this.settle();
    this.press();
    this.wake();
  }

  pathOf(grain, ref = this.ref) {
    const { ownerDocument } = this.lens.stage.canvas ?? {};
    return ref && this.files.get(`${ref} ${grain}`)?.state !== "failed" ? bodyPath(ref, grain, ownerDocument) : null;
  }

  shapeOf(grain) {
    return this.files.get(`${this.ref} ${grain}`)?.shape ?? null;
  }

  /** The grain a level is drawn in: its own, or the other where the page has only that. */
  grainAt(level) {
    const own = grainOf(level);
    return this.pathOf(own) ? own : GRAINS.find((grain) => this.pathOf(grain)) ?? null;
  }

  /** Whether the colours let a figure stand (`quiet`, cell_levels.js). */
  get wanted() {
    return Boolean(this.figure) && quiet(this.lens);
  }

  /** Whether it stands: worn, and its place in the picture its own. */
  get stands() {
    return this.wanted && Boolean(this.figure.worn);
  }

  // ------------------------------------------------------------ fetched and made ready

  /** Whether the visitor is where the figure is seen, or on the way there. */
  get needed() {
    const { rig } = this.lens.stage;
    return this.wanted && (this.there > 0.01 || (rig.flight?.to.distance ?? 0) > this.range[0]);
  }

  fetch(grain) {
    const key = `${this.ref} ${grain}`, path = this.pathOf(grain), { needed } = this;
    if (!path) return null;
    let file = this.files.get(key);
    if (!file) {
      file = { state: "coming", shape: null, bytes: null, job: null };
      this.files.set(key, file);
      fetchBody(path, (file.job = waits.begin("the shape of a body", { ahead: !needed }))).then((bytes) => Object.assign(file, { state: "here", bytes }), (error) => this.failed(file, error)).then(() => this.wake());
    }
    if (needed && !file.shape && file.state !== "failed") (file.job ??= waits.begin("the shape of a body")).wanted();
    return file;
  }

  /** A file that nobody waits for any more, as the page went to another level or another species before its shape was made, is no wait: the page's bar would else stand for good. */
  unasked() {
    const { stage } = this.lens, own = this.shapeOf(this.grainAt(stage.level)), there = own && this.figure?.dressed(own, stage.level), asked = this.grainAt(stage.waiting ?? stage.level);
    for (const [key, file] of this.files) if (file.job && (!this.figure || !key.startsWith(`${this.ref} `) || (there && key !== `${this.ref} ${asked}`))) file.job = file.job.end() ?? null;
  }

  failed(file, error) {
    console.warn("cell lens: a figure could not be read, and its outline stands:", error?.message ?? error);
    file.job?.end();
    Object.assign(file, { state: "failed", bytes: null, job: null });
  }

  /** What is to be fetched now, if anything: what the level shown is drawn with. */
  ask() {
    const { lens } = this, { stage } = lens;
    if (!lens.active || !this.wanted) return;
    const out = lens.ranges.cell?.out, left = out && stage.rig.distance > out[0];
    if (this.needed || left || (this.idle && !(this.spare ??= sparing()))) this.fetch(this.grainAt(stage.waiting ?? stage.level));
  }

  /** The next thing to make: { file, grain, level }, or null. */
  next() {
    const { level } = this.lens.stage, own = this.grainAt(level);
    if (!own || !this.figure) return null;
    for (const grain of [own, ...GRAINS.filter((other) => other !== own)]) {
      const file = this.files.get(`${this.ref} ${grain}`);
      if (file?.shape && this.figure.dressed(file.shape, level)) return null;
      if (file?.state === "here") return { file, grain, level };
    }
    return null;
  }

  /** What is to be made now, if anything, as pieces: places for the words of the stop come to, the ring's shader, a file read, its shape's surfaces and its numbers on the card. */
  due() {
    for (const stop of this.stops) for (const said of this.wordsOf(stop)) if (said.laying || this.unplaced(stop, said)) return (said.laying ??= this.placing(stop, said));
    if (!this.figure) return null;
    if (this.ring && !this.ring.ready) {
      this.ring.ready = true;
      return shadersOf(this.lens.stage.renderer, this.group.children, this.how());
    }
    const one = this.next();
    if (!one && this.figure.left && this.there < 0.01) return this.figure.relit();
    return one && this.shaping(one);
  }

  *shaping({ file, level }) {
    const { figure } = this, began = performance.now();
    try {
      yield* this.reading(file);
      yield* figure.making(file.shape, level, this.how());
    } catch (error) {
      if (this.lens.stage.renderer.getContext().isContextLost()) throw error; // the card is gone, and not the file at fault: made again once it is back
      return this.failed(file, error);
    }
    file.job = file.job?.end() ?? null;
    (this.told[this.ref] ??= {})[`${file.shape.file.grain} ${level}`] = { ready_ms: Math.round(performance.now() - began), triangles: file.shape.triangles };
    this.settle();
  }

  /** All there is to make, one thing after another. While the camera moves a frame gets a few milliseconds of it, and not all that the stage would give (`Stage.meanwhile`). */
  *working(first) {
    const { stage } = this.lens;
    for (let pieces = first; pieces; pieces = this.due()) for (let since = performance.now(); ; ) {
      const { done, value } = pieces.next();
      if (done) break;
      const rest = value === LATER || (stage.moving && performance.now() - since > MOVING_MS);
      yield rest ? LATER : undefined;
      if (rest) since = performance.now();
    }
    this.work = null;
  }

  *reading(file) {
    if (file.shape) return;
    const list = readBody(file.bytes);
    for (;;) {
      const { done, value } = list.next();
      if (done) { file.shape = new BodyShape(value); break; }
      yield;
    }
    file.bytes = null;
  }

  how() {
    const { stage, colourBy } = this.lens;
    return { scene: stage.scene, camera: stage.camera, dark: stage.palette.dark, toneMapping: CURVES[stage.look.on("filmic") && colourBy === "biology" ? "filmic" : "plain"] };
  }

  /** What the figure needs at another level, for the change to it (core/stage.js): only where it is what is seen; elsewhere it is made after. */
  *making(level) {
    const shape = this.shapeOf(this.grainAt(level)) ?? GRAINS.map((grain) => this.shapeOf(grain)).find(Boolean);
    if (this.stands && shape && this.there > 0.01) yield* this.figure.making(shape, level, this.how());
  }

  /** Something may be wanted now that was not before: it is asked for, and what there is to make is made in the page's own time, a little in each frame (`Stage.meanwhile`). */
  wake() {
    const { stage, active } = this.lens;
    if (!active || stage.disposed) return;
    this.ask();
    this.unasked();
    if (this.work?.gone) {
      this.work = null; // the card was lost under it: words half placed, and shapes half made, are begun anew
      for (const { said } of this.stops) for (const set of Object.values(said ?? {})) if (set) set.laying = null;
    }
    const first = this.work ? null : this.due();
    if (first) this.work = stage.meanwhile(this.working(first));
  }

  /** The figure in the best that is made of it for the level shown. */
  settle() {
    const { figure, lens } = this, { stage } = lens;
    if (!figure) return;
    const own = this.grainAt(stage.level), dress = [own, ...GRAINS].map((grain) => this.shapeOf(grain)).map((shape) => shape && figure.dressed(shape, stage.level)).find(Boolean);
    if (dress && dress !== figure.worn) {
      if (!figure.worn && (this.there < 0.01 || stage.rig.instant || stage.reducedMotion)) this.here = 1;
      figure.place(dress.shape, this.clearance);
      figure.wear(dress);
      this.press();
      stage.invalidate();
    }
    if (stage.level === "standard" && !stage.waiting && figure.worn?.level === "standard") figure.letGo((made) => made.level === "standard");
    this.wake();
  }

  // ------------------------------------------------------------ pressed, named

  /** The coarse shapes that are pressed: the organ at its stop, all of it at the body's. The outline's own are then out of the way. */
  press() {
    const shape = this.figure?.worn?.shape;
    if (!shape) return;
    for (const stop of this.stops) {
      if (!stop.own || stop.pressed?.shape === shape) continue;
      stop.pressed?.group.removeFromParent();
      const group = new THREE.Group(), all = shape.file.press.filter(({ of }) => stop.name === "organism" || of === "organ");
      group.userData.pick = `scale.${stop.name}`;
      for (const one of all) {
        one.geometry ??= Object.assign(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(one.position, 3)).setIndex(new THREE.BufferAttribute(one.index, 1)));
        group.add(new THREE.Mesh(one.geometry, (Bodies.unseen ??= new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, visible: false }))));
      }
      group.scale.copy(this.figure.group.scale);
      group.position.copy(this.figure.group.position);
      stop.zone.root.add(group);
      stop.pressed = { shape, group };
    }
  }

  /**
   * The words beside what is drawn at a stop: what it is, and what the ring is. There is a set for the outline and one for the figure (`said`), each off its own drawing;
   * where they stand is found as the stop is come to (`placing`).
   */
  label(labels, note) {
    for (const stop of this.stops) {
      const { outline, zone } = stop, words = WORDS[this.ref]?.[stop.name], add = (item) => {
        const had = zone.labels.length;
        note(stop.name, { ...item, anchor: new THREE.Vector3(), lift: 0 });
        zone.labels[had]?.element?.classList.add("label-beside");
        return zone.labels[had] ?? null;
      };
      const setOf = (what, near = null) => ({ what: what.map(add).filter(Boolean), near, ring: outline.ring === null ? null : add(outline.notes[outline.ring]), end: new THREE.Vector3(), toward: new THREE.Vector3(), of: null, from: null, laid: 0, laying: null, plates: [], against: "", nowhere: new Set() });
      if (outline.ring !== null) outline.notes[outline.ring].text = this.ofRing(stop);
      const notes = outline.notes.filter((_, i) => i !== outline.ring);
      stop.said = { outline: setOf(notes, notes[0]?.anchor.toArray()), figure: stop.own && this.figure && words ? setOf([words]) : null };
    }
    this.words();
  }

  /**
   * The place a stop looks from (`view`: its own) such that what it is of stands whole between the page's cards: as much farther back, and as much to the side, as that takes, and
   * where it stands clear of them as it is, its own. What lies round an organ runs on under the cards, and so does a drawing that runs out of the window at its own place (a flatworm's nerve cords).
   */
  between(id, view) {
    const stop = this.stops.find(({ name }) => name === id), { width, height, camera, insets, cardsLeft = 0 } = this.lens.stage;
    if (!stop || !isWide(width)) return view;
    const { right = 0, left = 0 } = insets ?? {}, room = [Math.max(left, cardsLeft) + CLEAR, width - (right || LIST) - CLEAR], of = [width, height, insets?.bottom, right, left, cardsLeft, view.distance].join();
    if (stop.between?.of !== of) {
      const own = stop.outline.sketch.filter(({ lines, weight }) => lines && weight === UNDER);
      let { distance } = view, target = view.target, ends = null;
      const most = Math.max(distance, Math.min(BACK[id] * distance, this.lens.ranges[id].out?.[0] ?? Infinity)), wide = room[1] - room[0], look = (taken = insets ?? undefined) => {
        const { seen } = viewOf({ ...view, target, distance }, camera.fov, width, height, taken);
        ends = [Infinity, -Infinity];
        for (const { lines, by } of own) for (let i = 0; i < lines.length; i += 3) {
          const [x] = seen([lines[i] + by[0], lines[i + 1] + by[1], lines[i + 2] + by[2]]);
          ends = [Math.min(ends[0], x), Math.max(ends[1], x)];
        }
        return ends[1] > ends[0];
      }, whole = look({}) && ends[0] >= 0 && ends[1] <= width;
      // What is nearer than the middle grows less slowly than the distance: a second look, and a third, come close enough.
      for (let k = 0; k < 6 && whole && wide > 200 && look(); k++) {
        const much = (ends[1] - ends[0]) / wide, aside = much > 1 ? (room[0] + room[1] - ends[0] - ends[1]) / 2 : ends[0] < room[0] ? room[0] - ends[0] : Math.min(0, room[1] - ends[1]);
        if (much > 1 && distance < most) distance = Math.min(most, distance * 1.01 * much);
        else if (Math.abs(aside) > 0.5) target = target.clone().add(new THREE.Vector3(Math.cos(view.azimuth), 0, -Math.sin(view.azimuth)).multiplyScalar(-aside * this.perPixel(distance)));
        else break;
      }
      stop.between = { of, distance, target };
    }
    return { ...view, distance: stop.between.distance, target: stop.between.target.clone() };
  }

  viewAt({ name }) {
    const { lens } = this;
    return lens.stopView(lens.currentStops.find((one) => one.id === name));
  }

  /** The set of words of a stop that shows: the figure's once that is what is seen, and else the outline's. */
  shownOf({ said }) {
    return (this.stands && this.here > 0.5 && said?.figure) || said?.outline || null;
  }

  /** The sets of a stop that are to have places: the one that shows, and the figure's as soon as that stands. */
  wordsOf(stop) {
    const shown = this.shownOf(stop), next = this.stands ? stop.said?.figure : null;
    return [shown, next !== shown && next].filter(Boolean);
  }

  /** What is true of the ring as a stop draws it now. */
  ofRing(stop) {
    return ringSays(stop.level.sheet_mark.note, this.lens.sheet.reach * this.lens.u, this.perPixel(this.viewAt(stop).distance));
  }

  /** What the places of words hold for: the window, what panels take of it, what they stand beside and how wide they are. */
  roomOf({ said: { figure }, pressed }, said) {
    const { width, height, cardsLeft } = this.lens.stage, insets = this.lens.stage.insets ?? {}, room = [width, height, insets.right, cardsLeft].join();
    // Beside an open panel the long ones have more lines (styles.js, .label-beside): measured again as it opens or shuts.
    if (this.room !== room) {
      this.room = room;
      // And the ring may be drawn to scale no longer, or again: a stop stands farther back in a small room.
      for (const stop of this.stops) for (const { ring } of [stop.said.outline, stop.said.figure].filter(Boolean)) if (ring && ring.text !== this.ofRing(stop)) this.lens.labels?.setText?.(ring, this.ofRing(stop));
      this.lens.labels?.measure?.(this.stops.flatMap(({ said }) => [said.outline, said.figure].filter(Boolean).flatMap(labelsOf)));
    }
    return [width, height, insets.right, insets.bottom, insets.left, this.lens.stage.cardsLeft, said === figure ? pressed.shape.file.grain : "outline", ...labelsOf(said).map((label) => label.width)].join();
  }

  /** What the page has over the picture now that a stop's words are to stand clear of: its cards, the lines at its head and foot, and what the picture says of a layer. */
  taken({ zone }) {
    const { labels } = this.lens, says = (labels.labels ?? []).filter((label) => label.boost >= 1000 && !label.hidden && label.shown && !zone.labels.includes(label));
    return [...(labels.blocked?.() ?? []), ...(labels.under?.() ?? []), ...says.map(({ x, y, width, height }) => ({ left: x - width / 2, right: x + width / 2, top: y - height, bottom: y }))];
  }

  /** Whether something of the page has come over words since they were given their places, or has moved since there was no room for one. */
  covered(stop, said) {
    const taken = this.taken(stop);
    return said.against !== keyOf(taken) && (said.nowhere.size > 0 || said.plates.some((plate) => taken.some((box) => !apart(plate, box, 0))));
  }

  /** Whether a stop is near enough for a set of its words to need places, and they have none: it was just come to, or the window, the figure or the words have changed. */
  unplaced(stop, said) {
    const { fade } = stop.zone;
    if (fade < 0.05) Object.assign(said, { of: null, from: null, laying: null });
    if (fade < 0.2 || (said === stop.said.figure && !stop.pressed)) return false;
    return said.of !== this.roomOf(stop, said);
  }

  /**
   * A set of a stop's words given its places, off the drawing and clear of the page's cards (body_words.js), as pieces of work. `from`: the view it is seen in, where it has been
   * turned to another than its own.
   */
  *placing(stop, said, from = null) {
    const { zone } = stop, { stage, labels } = this.lens, { width, height, camera, insets } = stage;
    const of = this.roomOf(stop, said), own = this.viewAt(stop), seenFrom = from ?? said.from ?? own;
    const view = viewOf(seenFrom, camera.fov, width, height, insets ?? undefined), drawn = yield* drawnOn(said === stop.said.figure ? this.pressedOf(stop) : stop.outline.sketch, view.seen, width, height);
    const free = { left: 12, right: width - 12, top: (labels.keepClear?.top ?? 56) + 10, bottom: height - 10 }, laid = [], plates = [], nowhere = new Set(), taken = this.taken(stop);
    // Lines of words that belong together stand under one another, `LINE_GAP` apart, on one plate.
    const wideOf = (label) => label.width || 7.2 * label.text.length, tallOf = (label) => label.height || 18;
    const sizeOf = (list) => ({ wide: Math.max(...list.map(wideOf)) + 8, tall: list.reduce((sum, label) => sum + tallOf(label) + LINE_GAP, 8 - LINE_GAP) }), clear = [...taken];
    const put = (list, x, top) => { let foot = top - LINE_GAP; for (const label of list) laid.push([label.anchor, view.at([x, (foot += tallOf(label) + LINE_GAP)])]); };
    const place = function* (list, more) {
      const box = yield* placeFor({ ...sizeOf(list), drawn, free, clear, ...more });
      // Where there is no room for them they are not said; nor on a narrow screen across the drawing, where they could not be read (its edge under a corner of them is no matter).
      if (!box || (width < 600 && drawn.own(box) > 3)) return void list.forEach((label) => nowhere.add(label));
      clear.push(box);
      plates.push(box);
      put(list, (box.left + box.right) / 2, box.top + 4);
      return box;
    };
    // The stop's own name stands where its species has it, seen from the stop's own view; from another it too finds a place.
    for (const label of zone.labels) if (label.kind === "scale") {
      label.at ??= label.anchor.clone();
      const [x, y] = view.seen(label.at.toArray()), { wide, tall } = sizeOf([label]);
      if (seenFrom !== own && (yield* place([label], { near: [x, y] }))) continue;
      laid.push([label.anchor, label.at.toArray()]);
      clear.push({ left: x - wide / 2, right: x + wide / 2, top: y - tall - 4, bottom: y });
    }
    // The ring's words choose first: they are to stand near it.
    if (said.ring) {
      const [x, y] = view.seen([0, 0, 0]), perPixel = this.perPixel(seenFrom.distance), r = ringOn(this.lens.sheet.reach * this.lens.u, perPixel) / perPixel, box = yield* place([said.ring], { to: { x, y, r } });
      if (box) {
        const end = [Math.min(Math.max(x, box.left + 12), box.right - 12), y > (box.top + box.bottom) / 2 ? box.bottom - 2 : box.top + 2];
        laid.push([said.end, view.at(end)], [said.toward, view.toward]);
        for (let k = 0; k <= 12; k++) { const at = [x + ((end[0] - x) * k) / 12, y + ((end[1] - y) * k) / 12]; clear.push({ left: at[0], right: at[0], top: at[1], bottom: at[1] }); }
      }
      clear.push({ left: x - r, right: x + r, top: y - r, bottom: y + r }); // nothing is written over the line, or over the ring
    }
    // The outline's stand near where its species' file has them, the figure's under it.
    if (said.what.length) yield* place(said.what, { near: said.near ? view.seen(said.near) : [view.middle[0], 0.88 * height] });
    for (const [to, at] of laid) to.set(...at);
    Object.assign(said, { of, from: from ?? said.from, laid: 0, laying: null, plates, nowhere, against: keyOf(taken) });
    this.words();
    stage.invalidate();
  }

  /** The figure's coarse shapes as a drawing on paper: at the organ's stop what lies round the organ counts for less. */
  pressedOf({ pressed, name }) {
    const { scale, position: by } = this.figure.group;
    return pressed.shape.file.press.map(({ of, position, index }) => ({ position, index, scale: scale.x, by: by.toArray(), weight: of === "organ" || name === "organism" ? 1 : 0.4 }));
  }

  /** The camera stands still: words that a turn or a step nearer has brought over the drawing, or that the page has since covered, are given other places, and the line to the ring goes or comes with its words. */
  stilled() {
    clearTimeout(this.still);
    this.still = null;
    const { lens, leader } = this, { stage } = lens, { rig } = stage;
    if (!lens.active || stage.disposed || !this.group.visible) return;
    if (rig.flight) return void this.stillSoon();
    let again = leader?.visible !== Boolean(this.saying());
    for (const stop of this.stops) {
      const said = this.shownOf(stop);
      if (!said?.of || said.laying) continue;
      const last = said.from ?? this.viewAt(stop), turned = Math.max(Math.abs(rig.azimuth - last.azimuth), Math.abs(rig.polar - last.polar)), nearer = Math.abs(Math.log(rig.distance / last.distance));
      const moved = turned >= 0.15 || nearer >= 0.15;
      if (!moved && (stop.zone.fade < 0.55 || !this.covered(stop, said))) continue;
      said.laying = this.placing(stop, said, moved ? rig.view() : null);
      this.wake();
    }
    if (again) stage.invalidate();
  }

  /** Looks again in a moment, and once more for as long as the camera moves; what else moves in the picture (a flux) does not put it off. */
  stillSoon() {
    if (this.still) return;
    const { rig } = this.lens.stage, pose = () => [rig.azimuth, rig.polar, rig.distance].join(), was = pose();
    this.still = setTimeout(() => {
      this.still = null;
      if (pose() === was) this.stilled();
      else this.stillSoon();
    }, 220);
  }

  /** Whether words of the stop come to are still on their way to where they will stand, or into view (what a check waits for: core/busy.js). */
  get laying() {
    if (!this.group.visible) return false;
    if (this.leader.visible !== Boolean(this.saying())) return true;
    const coming = ({ element }) => element?.getAnimations?.().some(({ playState }) => playState === "running");
    return this.stops.some((stop) => this.wordsOf(stop).some((said) => Boolean(said.laying) || this.unplaced(stop, said)) || (stop.zone.fade > 0.55 && labelsOf(this.shownOf(stop)).some(coming)));
  }

  /** The words now shown that a line leads to. */
  saying() {
    return this.stops.filter(({ zone }) => zone.fade > 0.55).map((stop) => this.shownOf(stop)).find((said) => said?.ring && said.of && !said.ring.hidden && said.ring.shown !== false);
  }

  /** Which of the two sets of words shows: none before it has its places. */
  words() {
    for (const stop of this.stops) for (const said of Object.values(stop.said ?? {})) for (const label of labelsOf(said)) label.hidden = stop.zone.fade < 0.55 || !said.of || said.nowhere.has(label) || said !== this.shownOf(stop);
  }

  /** Whether the figure is what is seen at the stop the camera is nearest to, for the words beside the look's switch; and what the bar of scale calls what is drawn out here. */
  get seen() {
    return this.stands && this.here > 0.5 && this.stops.some(({ name }) => name === this.lens.activeStop);
  }
  get called() {
    return this.stands && this.here > 0.5 ? "shape" : "outline";
  }

  // ------------------------------------------------------------ the way there

  /** The camera stands elsewhere: how much of the figure there is, and how near the organ's stop it is seen. */
  fades() {
    const { lens } = this, { distance } = lens.stage.rig, at = (name) => lens.currentStops.find((stop) => stop.id === name), [organ, body] = [at("organ"), at("organism")].map((stop) => stop && Math.log(lens.stopView(stop).distance));
    this.there = this.figure ? smooth(...this.range, distance) * (lens.pictureWeight ?? 1) : 0;
    this.near = organ === undefined ? 0 : body === undefined ? 1 : 1 - smooth(organ + 0.1 * (body - organ), body - 0.1 * (body - organ), Math.log(distance));
    this.words();
    this.wake();
  }

  /** The figure comes, over the outline. Returns whether frames must go on for it. */
  update(real) {
    if (!this.stands || this.here >= 1) return this.stands && Boolean(this.figure.redrawn);
    this.here = this.there < 0.01 || this.lens.stage.rig.instant || this.lens.stage.reducedMotion ? 1 : Math.min(1, this.here + real / COMES);
    this.lens.finery.ground();
    this.words();
    if (this.here >= 1) this.lens.onChrome?.();
    return true;
  }

  /** How much of the figure is in the picture, 0 to 1: as deep is the ground behind it. */
  depth() {
    return this.stands ? this.there * this.here : 0;
  }

  /** What the level gives the figure that stands (`FINISH`, body_finish.js). */
  get finish() {
    return this.stands ? this.figure.worn.finish : null;
  }

  /** Whether something of it takes contact shade: above Standard, where its light has shadows. */
  get solid() {
    return this.lens.stage.level !== "standard" && this.depth() > 0.02;
  }

  /** The page has nothing else to do, and its first picture stands: what lies ahead may be fetched. */
  rest() {
    if (this.idle || this.resting) return;
    this.resting = true;
    const later = (callback) => (globalThis.requestIdleCallback ? requestIdleCallback(callback, { timeout: MOVES_ON }) : setTimeout(callback, 300)), look = () => {
      const { stage, active } = this.lens;
      if (!active || stage.disposed) return void (this.resting = false);
      if (waits.waiting || !stage.quality?.met || stage.waiting || stage.rig.flight) return void setTimeout(() => later(look), 400);
      Object.assign(this, { idle: true, resting: false });
      this.wake();
    };
    setTimeout(() => later(look), 600);
  }

  // ------------------------------------------------------------ drawn

  layRing(sheet) {
    const { lens, group } = this;
    for (const line of group.children.splice(0)) (line.geometry.dispose(), line.material.dispose());
    this.ring = this.leader = null;
    group.visible = false;
    if (!lens.sheet || !this.stops.length || !sheet) return;
    const nothing = new Array(6 * RING.points).fill(0), make = (width, order, points) => {
      const line = broadLines(points, { width, depthTest: false });
      line.renderOrder = order;
      line.frustumCulled = false;
      group.add(line);
      return line;
    };
    this.ring = { casing: make(RING.casing, 20, nothing), ink: make(RING.ink, 21, nothing), radius: 0, shape: null, range: [0.55 * sheet[0], 0.95 * sheet[0]] };
    this.leader = make(1.2, 19, new Array(6).fill(0));
    this.leader.casing = make(3, 18, new Array(6).fill(0)); // it is read on what is pale and on what is dark
  }

  /** How many micrometres a pixel of the page is, seen from so far. */
  perPixel(distance) {
    const { camera, height } = this.lens.stage;
    return (2 * distance * Math.tan((camera.fov * Math.PI) / 360)) / height;
  }

  /** The ring laid against the skin, as large as it is to be seen from here. */
  ringNow(shape) {
    const { ring, lens } = this, radius = ringOn(lens.sheet.reach * lens.u, this.perPixel(lens.stage.rig.distance));
    if (shape === ring.shape && Math.abs(radius - ring.radius) < 0.003 * radius) return;
    Object.assign(ring, { shape, radius });
    const { file } = shape ?? {}, u = file?.unit_um;
    ring.points = roundOn((turn) => (file ? heightRound(file, radius / u, turn) * u - this.clearance : 0), radius);
    const { points } = ring;
    for (const line of [ring.casing, ring.ink]) lay(line, points.flatMap((point, i) => [...point, ...points[(i + 1) % RING.points]]));
  }

  /** Before each picture. */
  follow() {
    const { lens, figure, ring, leader } = this, { stage } = lens;
    if (!lens.active) return;
    const { palette, rig } = stage, stands = this.stands, much = this.depth(), out = stands ? 1 - this.here : 1;
    for (const stop of this.stops) {
      const own = stop.own ? out : 1;
      stop.outline.much.value = own;
      for (const object of stop.outline.drawn) object.visible = own > (object.isLineSegments2 ? 0.01 : 0.5);
      if (stop.pressed) stop.pressed.group.visible = own < 0.5;
    }
    if (figure) {
      const [organ, body] = ["organ", "organism"].map((name) => this.stops.find((stop) => stop.name === name)?.zone.parts[0]), dim = (this.near > 0.5 ? organ : body)?.dim ? 0.4 : 1;
      if (stands) figure.before(stage.camera, { much: much * dim, clear: 1 - (lens.living?.field.weight ?? 0), back: lens.living?.field.back ?? 0, near: this.near, sky: stage.sky.intensity, hot: [body?.hot ? 1 : 0, organ?.hot && this.near > 0.5 ? 1 : 0] });
      else figure.group.visible = false;
    }
    if (!ring) return;
    const seen = smooth(...ring.range, rig.distance) * (lens.pictureWeight ?? 1) * (1 - (lens.machine?.fade ?? 0)), inks = INKS[palette.dark ? "dark" : "light"];
    this.group.visible = seen > 0.01;
    if (!this.group.visible) return;
    this.ringNow(stands && this.here > 0.5 ? figure.worn.shape : null);
    if (!this.work && this.stops.some((stop) => this.wordsOf(stop).some((said) => this.unplaced(stop, said)))) this.wake();
    this.stillSoon();
    const said = this.saying();
    leader.visible = leader.casing.visible = Boolean(said);
    if (said && (leader.of !== said || said.laid !== ring.radius)) {
      Object.assign(said, { laid: ring.radius });
      leader.of = said;
      // From the place of the ring that lies toward the words, as the stop sees it.
      const { end, toward } = said, way = end.clone().normalize(), from = ring.points.map((point) => new THREE.Vector3(...point)).map((point) => ({ point, flat: point.clone().addScaledVector(toward, -point.dot(toward)) })).reduce((best, one) => (one.flat.dot(way) / one.flat.length() > best.flat.dot(way) / best.flat.length() ? one : best));
      for (const line of [leader, leader.casing]) lay(line, [...from.point.toArray(), ...end.toArray()]);
    }
    const lead = this.finish?.ground ? INKS.dark : inks;
    for (const [line, colour, share = 1] of [[ring.casing, inks.casing], [ring.ink, inks.ink], [leader, lead.leader], [leader.casing, lead.casing, 0.45]]) {
      line.material.color.set(colour);
      line.material.opacity = seen * share;
    }
  }

  tint(dark) {
    for (const figure of this.kept.values()) figure.tint(dark);
  }

  /** The view is left: nothing more is made, and of what was made for the levels above Standard the figure shown keeps its own for the way back. */
  leave() {
    clearTimeout(this.still);
    this.work?.();
    Object.assign(this, { still: null, work: null });
    for (const figure of this.kept.values()) if (figure !== this.figure) figure.letGo((made) => made.level === "standard");
    this.figure?.leave();
    for (const { job } of this.files.values()) job?.end();
  }

  /** What was made for the levels above Standard, let go. */
  letGo() {
    for (const figure of this.kept.values()) figure.letGo((made) => made.level === "standard");
  }

  dispose() {
    this.leave();
    this.lens.stage.beforeDraw?.delete(this.drawing);
    for (const figure of this.kept.values()) figure.dispose();
    this.kept.clear();
    for (const { shape } of this.files.values()) {
      shape?.dispose();
      for (const { geometry } of shape?.file.press ?? []) geometry?.dispose();
    }
    this.files.clear();
  }
}

/** The words of a set, what the ring says last. */
function labelsOf(said) {
  return said ? [...said.what, said.ring].filter(Boolean) : [];
}

/** Boxes of the page, to tell whether they are the same. */
function keyOf(boxes) {
  return boxes.map(({ left, top, right, bottom }) => [left, top, right, bottom].map(Math.round).join()).join(" ");
}

/** Other points for lines that have as many. */
function lay({ geometry }, points) {
  const { data } = geometry.attributes.instanceStart;
  data.array.set(points);
  data.needsUpdate = true;
}
