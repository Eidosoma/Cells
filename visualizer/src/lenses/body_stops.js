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
import { LATER, shadersOf } from "../core/making.js";
import { RULES } from "../core/quality.js";
import { CURVES } from "../core/stage.js";
import { waits } from "../core/waits.js";
import { GRAINS, bodyPath, fetchBody, grainOf, heightRound, readBody } from "./body_file.js";
import { BodyShape, Figure } from "./body_parts.js";
import { drawnOn, placeFor, viewOf } from "./body_words.js";
import { quiet } from "./cell_levels.js";
import { broadLines } from "./outline_parts.js";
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
    this.stops = names.map((name) => ({ name, level: levels[name], outline: outlines[name], zone: zones.find((zone) => zone.name === name), own: levels[name].shape.ref === ref, labels: { outline: [], figure: [] } }));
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
    if (needed) file.job?.wanted();
    return file;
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
    if (!this.figure) return null;
    const stop = this.stands && this.stops.find((one) => one.said?.laying || this.unplaced(one));
    if (stop) return (stop.said.laying ??= this.placing(stop));
    if (this.ring && !this.ring.ready) {
      this.ring.ready = true;
      return shadersOf(this.lens.stage.renderer, this.group.children, this.how());
    }
    const one = this.next();
    return one && this.shaping(one);
  }

  *shaping({ file, level }) {
    const { figure } = this, began = performance.now();
    try {
      yield* this.reading(file);
      yield* figure.making(file.shape, level, this.how());
    } catch (error) {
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

  /** The words beside the figure: what it is, and what the ring is. Where they stand is found as a stop is come to (`placeWords`). */
  label(labels, note) {
    for (const stop of this.stops) {
      const { outline, zone } = stop, words = WORDS[this.ref]?.[stop.name], before = zone.labels.length, add = (item) => {
        const had = zone.labels.length, anchor = new THREE.Vector3();
        note(stop.name, { ...item, anchor, lift: 0 });
        return zone.labels[had] ?? null;
      };
      if (outline.ring !== null) outline.notes[outline.ring].text = ringSays(stop.level.sheet_mark.note, this.lens.sheet.reach * this.lens.u, this.perPixel(this.viewAt(stop).distance));
      for (const item of outline.notes) note(stop.name, item);
      stop.labels.outline = zone.labels.slice(before);
      const from = zone.labels.length, named = stop.own && this.figure && words;
      stop.said = named ? { what: add(words), ring: outline.ring === null ? null : add(outline.notes[outline.ring]), end: new THREE.Vector3(), toward: new THREE.Vector3(), of: null, laid: 0 } : null;
      stop.labels.figure = zone.labels.slice(from);
    }
    this.words();
  }

  viewAt({ name }) {
    const { lens } = this;
    return lens.stopView(lens.currentStops.find((one) => one.id === name));
  }

  /** What the places of a stop's words hold for: the window, what panels take of it, the shape and how wide the words are. */
  roomOf({ said, pressed }) {
    const { width, height } = this.lens.stage, insets = this.lens.stage.insets ?? {};
    return [width, height, insets.right, insets.bottom, insets.left, pressed.shape.file.grain, said.what?.width, said.ring?.width].join();
  }

  /** Whether a stop is near enough for its words to need places, and they have none: it was just come to, or the window, the figure or the words have changed. */
  unplaced(stop) {
    const { said, pressed, zone } = stop;
    if (!said) return false;
    if (zone.fade < 0.05) Object.assign(said, { of: null, from: null, laying: null });
    if (!pressed || zone.fade < 0.2) return false;
    return said.of !== this.roomOf(stop);
  }

  /**
   * The words of a stop given their places, off the drawing and clear of the page's cards (body_words.js), as pieces of work. `from`: the view it is seen in, where it has been
   * turned to another than its own.
   */
  *placing(stop, from = null) {
    const { said, pressed, zone, name } = stop, { stage, labels } = this.lens, { width, height, camera, insets } = stage;
    const of = this.roomOf(stop), own = this.viewAt(stop), seenFrom = from ?? said.from ?? own;
    const view = viewOf(seenFrom, camera.fov, width, height, insets ?? undefined), { scale: { x: scale }, position: by } = this.figure.group;
    const drawn = yield* drawnOn(pressed.shape.file.press.map(({ of: part, position, index }) => ({ position, index, scale, by: by.toArray(), weight: part === "organ" || name === "organism" ? 1 : 0.4 })), view.seen, width, height);
    const free = { left: 12, right: width - 12, top: (labels.keepClear?.top ?? 56) + 10, bottom: height - 10 }, laid = [];
    const sizeOf = (label) => ({ wide: (label.width || 7.2 * label.text.length) + 8, tall: (label.height || 18) + 8 }), clear = [...(labels.blocked?.() ?? []), ...(labels.under?.() ?? [])];
    const put = (label, ...at) => laid.push([label.anchor, view.at(at)]);
    const place = function* (label, more) {
      const box = yield* placeFor({ ...sizeOf(label), drawn, free, clear, ...more });
      if (!box) return null;
      clear.push(box);
      put(label, (box.left + box.right) / 2, box.bottom - 4);
      return box;
    };
    // The stop's own name stands where its species has it, seen from the stop's own view; from another it too finds a place.
    for (const label of zone.labels) if (label.kind === "scale") {
      label.at ??= label.anchor.clone();
      const [x, y] = view.seen(label.at.toArray()), { wide, tall } = sizeOf(label);
      if (seenFrom !== own && (yield* place(label, { near: [x, y] }))) continue;
      laid.push([label.anchor, label.at.toArray()]);
      clear.push({ left: x - wide / 2, right: x + wide / 2, top: y - tall - 4, bottom: y });
    }
    // The ring's words choose first: they are to stand near it.
    if (said.ring) {
      const [x, y] = view.seen([0, 0, 0]), perPixel = this.perPixel(seenFrom.distance), box = yield* place(said.ring, { to: { x, y, r: ringOn(this.lens.sheet.reach * this.lens.u, perPixel) / perPixel } });
      if (!box) put(said.ring, view.middle[0], 100);
      const end = box ? [Math.min(Math.max(x, box.left + 12), box.right - 12), y > (box.top + box.bottom) / 2 ? box.bottom - 2 : box.top + 2] : [view.middle[0], 100];
      laid.push([said.end, view.at(end)], [said.toward, view.toward]);
      for (let k = 0; k <= 12; k++) { const at = [x + ((end[0] - x) * k) / 12, y + ((end[1] - y) * k) / 12]; clear.push({ left: at[0], right: at[0], top: at[1], bottom: at[1] }); } // and nothing is written over the line
    }
    if (said.what && !(yield* place(said.what, { near: [view.middle[0], 0.88 * height] }))) put(said.what, view.middle[0], 0.86 * height);
    for (const [to, at] of laid) to.set(...at);
    Object.assign(said, { of, from: from ?? said.from, laid: 0, laying: null });
    this.words();
    stage.invalidate();
  }

  /** The picture stands still: words that a turn or a step nearer has brought over the drawing are given other places, and the line to the ring goes or comes with its words. */
  stilled() {
    this.still = null;
    const { lens, leader } = this, { stage } = lens, { rig } = stage;
    if (!lens.active || stage.disposed || !this.group.visible) return;
    if (stage.moving || rig.flight) return void this.stillSoon();
    let again = leader?.visible !== Boolean(this.saying());
    for (const stop of this.stops) if (stop.said?.of) {
      const last = stop.said.from ?? this.viewAt(stop), turned = Math.max(Math.abs(rig.azimuth - last.azimuth), Math.abs(rig.polar - last.polar)), nearer = Math.abs(Math.log(rig.distance / last.distance));
      if (turned < 0.15 && nearer < 0.15) continue;
      stop.said.laying = this.placing(stop, rig.view());
      this.wake();
    }
    if (again) stage.invalidate();
  }

  stillSoon() {
    clearTimeout(this.still);
    this.still = setTimeout(() => this.stilled(), 220);
  }

  /** Whether words of the stop come to are still on their way to where they will stand, or into view (what a check waits for: core/busy.js). */
  get laying() {
    return this.group.visible && this.stands && (this.leader?.visible !== Boolean(this.saying()) || this.stops.some((stop) => Boolean(stop.said?.laying) || this.unplaced(stop) || (stop.zone.fade > 0.55 && stop.labels.figure.some(({ element }) => element?.getAnimations?.().some(({ playState }) => playState === "running")))));
  }

  /** The words now shown that a line leads to. */
  saying() {
    return this.stops.find(({ zone, said }) => said?.ring && said.of && zone.fade > 0.55 && !said.ring.hidden && said.ring.shown !== false)?.said;
  }

  /** Which of the two sets of words shows. */
  words() {
    const figure = this.stands && this.here > 0.5;
    for (const { zone, labels, said } of this.stops) for (const [of, list] of Object.entries(labels)) for (const label of list) label.hidden = zone.fade < 0.55 || (of === "figure" && !said?.of) || (labels.figure.length > 0 && (of === "figure") !== figure);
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
    if (this.figure) this.wake();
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
      if (stands) figure.before(stage.camera, { much: much * dim, near: this.near, sky: stage.sky.intensity, hot: [body?.hot ? 1 : 0, organ?.hot && this.near > 0.5 ? 1 : 0] });
      else figure.group.visible = false;
    }
    if (!ring) return;
    const seen = smooth(...ring.range, rig.distance) * (lens.pictureWeight ?? 1) * (1 - (lens.machine?.fade ?? 0)), inks = INKS[palette.dark ? "dark" : "light"];
    this.group.visible = seen > 0.01;
    if (!this.group.visible) return;
    this.ringNow(stands && this.here > 0.5 ? figure.worn.shape : null);
    if (stands && !this.work && this.stops.some((stop) => this.unplaced(stop))) this.wake();
    if (this.stands) this.stillSoon();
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

  /** The view is left: what was made for the levels above Standard goes, and nothing more is made. */
  strip() {
    clearTimeout(this.still);
    this.work?.();
    Object.assign(this, { still: null, work: null });
    for (const figure of this.kept.values()) figure.letGo((made) => made.level === "standard");
    for (const { job } of this.files.values()) job?.end();
  }

  dispose() {
    this.strip();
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

/** Other points for lines that have as many. */
function lay({ geometry }, points) {
  const { data } = geometry.attributes.instanceStart;
  data.array.set(points);
  data.needsUpdate = true;
}
