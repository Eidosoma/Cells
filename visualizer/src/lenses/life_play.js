// The frog's life as one changing form: from the egg to the adult's own figure, played, or drawn along by the strip. Asked for by Play on the strip of stages
// (cell.js, `film`; viewer.js, `showLife`) or by the address word `life=1`; until then nothing of it is made.
//
// An illustration: nothing here is a run, and every outline between is the picture's choice (docs/XENOPUS.md). At its two ends stand the page's own pictures, the
// egg's cell and the adult's body: the cell comes as the eye goes into the egg, and the body takes the figure's place where that has become it. Between them one
// figure is the whole picture (life_egg.js to the hollow ball, life_figure.js from there), and the lens draws nothing of its own.
//
// It has a clock of its own (life_stages.js, `lifeClock`), so that it is never taken for a saved run: that is the lens's `stagePlayer`, and `quiet` (cell_levels.js) asks only it.

import * as THREE from "../three.js";
import { readFiles } from "../core/files.js";
import { PIECES_MS } from "../core/making.js";
import { CURVES } from "../core/stage.js";
import { waits } from "../core/waits.js";
import { Player, SPEEDS } from "../replay/player.js";
import { drawnLife, lifeAsked, lifeClock } from "../scene/life_stages.js";
import { grainOf } from "./body_file.js";
import { sparing } from "./body_stops.js";
import { quiet } from "./cell_levels.js";
import { LifeEgg } from "./life_egg.js";
import { LifeFigure, shapeOf } from "./life_figure.js";
import { toldOf } from "./life_file.js";
import { cutsTexture } from "./life_skin.js";
import { loadBeside } from "./protein_shelves.js";
import { isPhone, isWide } from "../core/border.js";

const GRAINS = ["standard", "fine"];
const lifePath = (species, grain) => { const path = `bodies/${species}-life.${grain}.bin`; return readFiles(globalThis.document).files?.has(path) ? path : null; };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

/** The seconds of it: how long it is, where the ball gives way to the net that follows it, and when the quarter opens and shuts. */
export const LASTS = 60, BALL_ENDS = 20, OPENS = [15.6, 17.0, 18.2, 19.4];
/** Until here only the egg is needed, whole and uncut; from here to the ball's end its cuts too, and then the nets. */
const UNCUT = 2.3;
const CLEARS = [28.4, 32.4], EMPTIES = [48, 51.5];
/** How long a way along the strip takes: so many seconds at least, and more for a long way, but never long. */
const WAY = { least: 1.1, each: 0.07, most: 4.6 };
/** What the eye keeps of a visitor's own zoom while the life plays: between these; beyond them it comes back, by half in so many seconds. */
const KEEPS = [0.5, 2.2], HALF = 0.28;
/** How long the egg is waited for, in milliseconds, where the frog is chosen. */
const WAITS = 1500;
/** What the page's bar says while its shapes are waited for. */
const WAIT = "the shapes of a life";
/** How near the egg gives way to its cell, in shares of the way it is seen from. */
const INTO = [0.5, 0.78];
/** How far the fertilised egg lies over at first, and how the ball stands with its dark half up. */
const LAID = 0.38, UPRIGHT = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -Math.PI / 2);
/** Where it is seen from: seconds, turned so far round, tilted so far from above (radians), and how much of the room it takes. Where the last falls or rises beside its size, the eye stands still and the animal grows. */
const SEEN = [
  [0, 1.28, 1.36, 0.62], [2.3, 1.28, 1.2, 0.62], [4.4, 1.2, 1.04, 0.62], [7.2, 0.78, 0.84, 0.64], [11, 0.46, 0.96, 0.66], [15, 0.36, 1.06, 0.68], [17.6, 0.3, 1.12, 0.72], [20, 0.26, 1.0, 0.66], [23, 0.2, 0.72, 0.62], [25.6, 0.16, 0.74, 0.62],
  [27.5, 0.2, 1.12, 0.64], [29.5, 0.24, 1.3, 0.66], [34, 0.26, 1.34, 0.68], [36, 0.24, 1.32, 0.42], [38.8, 0.2, 1.24, 0.72], [42.5, 0.14, 1.0, 0.7], [45.2, 0.08, 0.76, 0.66], [48, 0.02, 0.56, 0.66], [51, 0, 0.5, 0.64], [54, 0, 0.5, 0.62], [55.4, 0, 0.5, 0.26], [60, 0, 0.5, 0.66],
];
const slopes = SEEN.map((row, i) => row.map((v, c) => { if (!i || i === SEEN.length - 1) return 0; const [a, b] = [SEEN[i - 1], SEEN[i + 1]]; return (v - a[c]) * (b[c] - v) <= 0 ? 0 : (b[c] - a[c]) / (b[0] - a[0]); }));
/** The way of looking at a second: a smooth curve through the rows that never goes past one. */
function seenAt(s) {
  const i = clamp(SEEN.findLastIndex((row) => row[0] <= s), 0, SEEN.length - 2), a = SEEN[i], b = SEEN[i + 1], h = b[0] - a[0], t = clamp((s - a[0]) / h, 0, 1), t2 = t * t, t3 = t2 * t;
  const [, azimuth, polar, share] = a.map((v, c) => (2 * t3 - 3 * t2 + 1) * v + (t3 - 2 * t2 + t) * h * slopes[i][c] + (3 * t2 - 2 * t3) * b[c] + (t3 - t2) * h * slopes[i + 1][c]);
  return { azimuth, polar, share };
}

/** The strip's clock: a step along it, by the keys, goes the whole way through as a press on a stop does. */
class LifePlayer extends Player {
  step(direction) { const next = this.run?.beside(this.time, direction); if (next !== undefined) this.goes(next); }
}

const Z = new THREE.Vector3(0, 0, 1);

/** The life of a lens's species, where the address the page opened with asks for one (`life=1`); null without the word, and then the lens makes it at the first press (`setLife`). */
export const lifetimeOf = (lens) => (lifeAsked() ? new Lifetime(lens) : null);

/** Whether a species has a life to draw and the page its shapes, asked for or not. */
export const hasLife = (file) => Boolean(file && drawnLife(file, true) && GRAINS.some((grain) => lifePath(file.id, grain)));

export class Lifetime {
  constructor(lens) {
    Object.assign(this, { lens, species: null, clock: null, shapes: new Map(), figure: null, egg: null, work: null, state: null, way: null, hand: null, last: null, come: 0, weight: 1, said: "" });
    this.home = new THREE.Vector3(); this.aim = new THREE.Vector3(); this.side = new THREE.Vector3();
    this.player = new LifePlayer();
    this.player.goes = (s) => this.go(s);
    this.player.addEventListener("time", () => { if (!this.moving) this.way = null; this.stage.invalidate(); });
    this.player.addEventListener("state", () => { if (this.player.playing) { if (this.at === 0 && this.state !== "egg") this.fresh(); else this.start(); } this.stage.invalidate(); });
    this.drawing = () => this.before();
    lens.stage.beforeDraw?.add(this.drawing);
    this.back = () => this.anew();
    lens.stage.canvas?.addEventListener("webglcontextrestored", this.back);
    this.speaks();
  }

  /** What the lens is asked that the life may know better: its answer comes first, and where it has none (undefined, null, false) the lens answers as ever.
   *  Four things more the lens asks of itself (cell.js): `update` each frame, `chrome` for the page's words, `dispose`, and this object at all. */
  speaks() {
    const { lens } = this, first = (on, name, answer) => { const own = on[name]; on[name] = (...asked) => answer(...asked) || own.apply(on, asked); };
    first(lens, "setStage", (id) => this.put(id)); // its own stops
    first(lens, "stagePanel", (id) => this.panel(id));
    first(lens, "scaleInfo", () => this.scale());
    first(lens, "goToScale", (id) => this.frame(id));
    first(lens.finery, "ground", () => this.ground());
    const { get } = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(lens), "stageShown");
    Object.defineProperty(lens, "stageShown", { configurable: true, get: () => this.stop ?? get.call(lens) });
  }

  get stage() { return this.lens.stage; }
  get at() { return this.player.time; }

  // ------------------------------------------------------------ which species, and where in its life

  /** Whether the life is asked for, the species shown has one to draw, and the page its shapes. A species chosen anew begins where the lens has put it. */
  get on() {
    const { file } = this.lens, word = lifeAsked();
    if (file !== this.species || word !== this.word) {
      Object.assign(this, { species: file, word, begins: null, hand: null, last: null, ends: null, own: null });
      this.home.set(0, 0, 0);
      this.unasked();
      const told = file && drawnLife(file), there = told && hasLife(file);
      this.clock = there ? lifeClock(told) : null;
      this.state = null;
      this.way = null;
      this.chosen = performance.now();
      this.placed = false; this.stood = null;
      this.come = 0;
      this.hidden();
      // The speeds offered are one list for every Player (src/replay/player.js): loading this one leaves another view's as it was.
      const kept = [...SPEEDS];
      this.player.load(this.clock);
      if (!this.lens.active) SPEEDS.splice(0, SPEEDS.length, ...kept);
      if (this.clock) { this.player.seek(this.clock.placeOf(this.lens.stageId) ?? 0); this.state = this.lens.stageId; }
    }
    return Boolean(this.clock);
  }

  /** The stop it stands at, or is on its way to: the page's address names it. */
  get stop() { return this.on ? this.clock.stopAt(this.way?.to ?? this.at)?.id ?? this.stopped ?? null : null; }

  get still() { const { stage } = this; return Boolean(stage.rig.instant || stage.reducedMotion || globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches); }
  get moves() { return this.player.playing || Boolean(this.way); }

  /** Put at a stop by its name, at once (an address, a link). False for a name that is none of its stops. */
  put(id) {
    const s = this.on ? this.clock.placeOf(id) : null;
    if (s === null) return false;
    this.stopped = id;
    // An address, before anything is drawn: at its two ends the lens opens there by itself, as it does without a life.
    if (!this.lens.built && ["egg", "adult"].includes(id)) { this.player.seek(s); this.state = id; return false; }
    if (s === this.at && !this.way) return true;
    this.player.pause();
    this.way = null;
    this.leave();
    this.free = false; // nobody has turned this view: the eye stands at once where it stands at that moment
    this.last = null;
    this.hand = { azimuth: 0, polar: 0, near: 1, off: new THREE.Vector3() };
    this.player.seek(s);
    this.lens.onStage?.(id);
    return true;
  }

  /** Go to a second of it, through all that lies between: quickly, and a long way faster. */
  go(s) {
    if (!this.on || s === this.at) return;
    this.player.pause();
    this.stopped = this.clock.stopAt(s)?.id ?? null;
    if (this.still) { this.leave(); this.player.seek(s); } else { this.way = { from: this.at, to: s, t: 0, lasts: Math.min(WAY.most, WAY.least + WAY.each * Math.abs(s - this.at)) }; this.start(); }
    this.lens.onStage?.(this.stopped);
    this.stage.invalidate();
  }

  // ------------------------------------------------------------ begun and left on the page

  /** Shown at one of its stops, a second of it, or its egg, where another picture stands: `play`, and it plays from there. */
  begin(at = null, play = false) {
    if (!this.on) return;
    const { lens } = this, s = typeof at === "number" ? at : (this.clock.placeOf(at) ?? 0);
    if (!play && (s === 0 || s === LASTS)) return void this.dissolve(() => { // as its address opens there
      lens.setPlace({ stage: s ? "adult" : "egg", stop: s ? "organism" : "cell" });
      this.species = null;
      if (this.on && !s && lens.active) { this.placed = true; this.come = this.egg?.worn ? 1 : 0; this.stage.rig.setView((this.stood = this.base(0))); }
      this.tell();
    });
    this.stopped = this.clock.stopAt(s)?.id ?? null;
    this.fresh();
    this.player.seek(s);
    if (play) this.player.play();
    this.tell();
  }

  /** What stands stays until the life can be drawn where its strip is, and then gives way to it (`update`): today's picture, or the grown frog where it plays again. */
  fresh() {
    if (this.begins) return;
    this.begins = { held: this.state === "between" ? LASTS : null, over: false };
    if (this.state !== "between") this.state = "waits";
    this.lens.change = null; // one stage was giving way to another: it stops where it is
  }

  /** The life's own first picture, under the copy of the one before it. */
  first() {
    const { lens, stage: { rig } } = this;
    if (lens.machine?.open) lens.machine.leave(null);
    if (lens.flux.on) lens.flux.setOn(false); // a flux is the cell's, and the cell is left
    Object.assign(this, { state: "between", stood: null, ends: null, own: null, free: false, placed: true, come: 1, last: null, hand: { azimuth: 0, polar: 0, near: 1, off: new THREE.Vector3() } });
    this.begins.over = true;
    this.home.set(0, 0, 0);
    this.shown();
    const view = this.base(this.at);
    this.rein(view);
    rig.setView(view);
    this.tell();
  }

  /** Given up for the lens's own picture, as it stood at `place` (cell.js). The grown frog's own picture is that already, where it rests there. */
  leaveFor(place) {
    const { lens } = this, stays = this.state === "adult" && !place;
    this.player.pause();
    const change = () => { this.on; if (!stays) lens.setPlace(place ?? this.from ?? {}); lens.onChrome?.(); };
    if (stays) change(); else this.dissolve(change);
  }

  /** From the picture that stands to another, the eye elsewhere too: the stage takes the copy off where the eye moves without a flight, so it has one, to where it is. */
  dissolve(change) {
    const { stage } = this, { rig } = stage;
    if (!this.lens.active) return void change(); // another view is shown
    stage.fadeOver(() => { change(); if (!this.still) rig.flyTo(rig.view(), 300); });
  }

  /** It is to move. From deep in the adult's body, or in the egg's cell, the eye goes out to the whole of it first. */
  start() {
    const { rig } = this.stage;
    if (!["egg", "adult"].includes(this.state)) return;
    const { lens } = this, stop = this.state === "adult" ? lens.currentStops.at(-1) : lens.currentStops.find(({ id }) => id === "cell"), view = this.state === "adult" ? lens.stopView(stop) : this.base(0);
    this.free = !this.untouched;
    if (rig.distance < 0.72 * view.distance && !this.still) { rig.flyTo(view, 900); this.out = true; this.free = false; }
    lens.setSelection?.(null);
  }

  /** Whether the eye stands where the page put it. A view nobody has turned goes over to the life's own; a turned one stays turned. */
  get untouched() {
    const { rig } = this.stage;
    return this.isAt(this.lens.stood?.view) || (this.state === "egg" && (this.isAt(this.stood) || this.isAt(this.base(0)))) // the page's cards may have changed their width since it was put there
      || Boolean(this.own && this.own === rig.flight);
  }

  isAt(view) { const { rig } = this.stage; return Boolean(view && Math.abs(view.distance / rig.distance - 1) < 0.01 && Math.abs(view.azimuth - rig.azimuth) + Math.abs(view.polar - rig.polar) < 0.02); }

  /** The lens's own picture gives way to the life's figure, which stands where it stood. */
  leave() {
    if (this.state === "between") return;
    const { rig } = this.stage;
    if (!this.moves) this.free = !this.untouched; // drawn along by the strip
    if (this.own && this.own === rig.flight) rig.setView(rig.view()); // the life's own way home is broken off where it is
    this.own = null;
    if (this.lens.flux.on) this.lens.flux.setOn(false); // a flux is the cell's, and the cell is left
    if (this.state === "adult") this.home.copy(this.adultAt() ?? this.home); else this.home.set(0, 0, 0);
    // What the hand had done is measured where it was done: beside the end's own view, before the strip has gone on.
    const end = this.state === "adult" ? LASTS : 0;
    this.hand = this.ready(end) ? this.held(this.base(end)) : null;
    this.state = "between";
    this.tell();
  }

  /** The page's words are to be read again: once there is a picture for them. */
  tell() { if (this.lens.stops) this.lens.onChrome?.(); }

  /** The middle of the adult's own figure in the world, where that stands. */
  adultAt() {
    const { figure } = this.lens.bodies;
    if (!figure?.worn) return null;
    figure.group.updateMatrixWorld(true);
    const { middle } = this.sizeAt(LASTS);
    return new THREE.Vector3(...middle).applyMatrix4(figure.group.matrixWorld);
  }

  /** At rest at an end of the strip, the page's own picture is made ready behind the figure and then takes its place. */
  arrive() {
    const { lens, stage, state } = this, { rig } = stage, end = this.at === 0 ? "egg" : this.at === LASTS ? "adult" : null;
    if (state !== "between" || !end || this.moves || rig.flight) return;
    if (lens.stageId !== end) {
      const view = rig.view(), { limits } = rig;
      if (end === "adult") lens.activeStop = "organism";
      lens.enterStage(end, { seek: true });
      if (end === "adult" && lens.activeStop !== "organism") lens.goToScale("organism", true);
      this.shown();
      rig.limits = limits;
      rig.setView(view);
      return;
    }
    const to = end === "egg" ? new THREE.Vector3() : lens.bodies.stands && lens.bodies.here >= 0.999 ? this.adultAt() : null;
    if (!to && quiet(lens)) return void lens.bodies.wake();
    const view = rig.view(), at = end === "egg" ? this.base(0, new THREE.Vector3()) : lens.stopView(lens.currentStops.at(-1));
    this.state = end;
    this.home.copy(to ?? this.home);
    lens.enter();
    // The world is another, the picture the same: the eye is moved as the animal is, and goes to the stop's own place from there.
    if (end === "egg") this.stood = at;
    if (to) { view.target.add(to).sub(this.was ?? to); rig.setView(view); if (this.still || !this.free || this.neutral) { if (this.still) rig.setView(at); else { rig.flyTo(at, 700); this.own = rig.flight; } this.ends = at; } }
    this.hidden();
    this.tell();
  }

  /** Home. A flight ends a last digit beside its aim: the page's own place is taken itself. And the page's ring, which keeps the size it had on the way while that is near enough, is laid for it. */
  settle() {
    const { ends, lens, stage: { rig } } = this;
    if (!ends || rig.flight) return;
    this.ends = null;
    if (Math.abs(rig.distance / ends.distance - 1) + Math.abs(rig.azimuth - ends.azimuth) + Math.abs(rig.polar - ends.polar) > 1e-9 || rig.target.distanceTo(ends.target) > 1e-9 * ends.distance) return; // a hand broke the flight off
    rig.setView(ends);
    if (lens.bodies.ring) lens.bodies.ring.shape = undefined;
  }

  /** Whether the eye is where the life put it, and not where a hand did. */
  get neutral() { const { hand } = this; return !hand || (Math.abs(hand.azimuth) < 0.03 && Math.abs(hand.polar) < 0.03 && Math.abs(Math.log(hand.near)) < 0.05 && hand.off.length() < 1e-3); }

  // ------------------------------------------------------------ fetched and made

  /** Fetch what the level is drawn with: ahead, once the page has nothing else to do, or at once where it is waited for. */
  fetch(wanted) {
    // Before the page has looked at the machine it stands at Standard, whatever was asked for: the smaller shapes would be fetched for nothing.
    const { stage, lens } = this, { met, choice } = stage.quality, grain = [grainOf(stage.waiting ?? (met || choice === "auto" ? stage.level : choice)), ...GRAINS].find((one) => lifePath(lens.file.id, one)), key = `${lens.file.id} ${grain}`;
    let file = this.shapes.get(key);
    // Lost on the way: asked for again where somebody waits for it, after a while and not for ever.
    if (file?.failed && wanted && this.lost < 5 && performance.now() - file.failed > 3000 * this.lost) { this.shapes.delete(key); file = null; }
    if (!file && (wanted || (this.idle && !(this.spare ??= sparing())))) {
      this.shapes.set(key, (file = { shape: null, bytes: null, failed: false, job: waits.begin(WAIT, { ahead: !wanted }) }));
      loadBeside(lifePath(lens.file.id, grain), { as: "bytes", job: file.job }).then((bytes) => { file.bytes = bytes; }, (error) => { file.failed = performance.now(); this.lost = (this.lost ?? 0) + 1; file.job = file.job?.end() ?? null; console.warn("the shapes of a life could not be read:", error?.message ?? error); }).then(() => this.make());
    }
    if (wanted && file && !file.shape && !file.failed) (file.job ??= waits.begin(WAIT)).wanted();
    this.unasked(file);
    return file;
  }

  /** A file nobody waits for any more is no wait: the level went on to the other one, or the species or the view was left, before it was made. The page's bar would else stand for good. */
  unasked(but = null) { for (const file of this.shapes.values()) if (file !== but) file.job = file.job?.end() ?? null; }

  /** What there is to make for the level shown, in the page's own time. */
  make() {
    const { stage, lens } = this;
    if (this.work?.gone) this.work = null;
    if (this.work || !lens.active || !this.on || stage.disposed) return;
    const { level } = stage, file = this.fetch(this.needs);
    if (!this.figure) { this.figure = new LifeFigure(stage.renderer); this.egg = new LifeEgg(stage.renderer, this.figure.skin); lens.root.add(this.figure.group, this.egg.group); this.hidden(); }
    if (this.egg.worn?.level !== level) this.work = stage.meanwhile(this.making(level, null));
    else if (this.levelComes && !this.figure.worn && (this.begins || this.moves) && this.at <= UNCUT) return; // the film stands on its whole egg: what follows is made once, for the level that comes
    else if (file && (file.shape || file.bytes) && (this.figure.worn?.level !== level || this.figure.worn.shape !== file.shape)) this.work = stage.meanwhile(this.making(level, file));
    if ((this.begins || this.moves) && (!this.levelComes || stage.quality.choice === "auto")) this.work?.first(PIECES_MS); // somebody waits for it: before what the page makes ahead
  }

  /** The card was lost and is back. The shapes live on the card alone and went with it: they are fetched and made again, as when the page opened. */
  anew() {
    const made = [...this.shapes].filter(([, { shape }]) => shape);
    if (!made.length) return;
    this.work?.();
    for (const [key, { job }] of made) { job?.end(); this.shapes.delete(key); }
    this.egg?.dispose(); this.figure?.dispose();
    this.egg = this.figure = this.work = this.dark = null;
  }

  how() { const { stage, lens } = this; return { plain: !quiet(lens), scene: stage.scene, camera: stage.camera, dark: stage.palette.dark, toneMapping: CURVES[stage.look.on("filmic") && lens.colourBy === "biology" ? "filmic" : "plain"] }; }

  *making(level, file) {
    const { stage, figure, egg } = this;
    if (!file) { egg.wear(yield* egg.making(level, this.how())); stage.invalidate(); yield* egg.after(egg.worn, this.how()); }
    else {
      const cut = (tree) => { figure.skin.uCuts.value = this.cuts ??= cutsTexture(tree); stage.invalidate(); };
      if (!file.shape) { file.shape = yield* shapeOf(stage.renderer, file.bytes, toldOf(file.bytes).told, cut); file.bytes = null; }
      cut(file.shape.cuts);
      yield;
      figure.wear(yield* figure.making(file.shape, level, this.how()));
      file.job = file.job?.end() ?? null;
    }
    this.work = null;
    stage.invalidate();
    this.make();
  }

  /** Whether the moment can be drawn: whole, the egg needs nothing but itself, and divided, no more than its cuts, which are there before the nets that follow it are dressed. */
  ready(s) { return Boolean(this.egg?.worn && (s <= UNCUT || this.figure.worn || (s < BALL_ENDS && this.figure.skin.uCuts.value))); }
  /**
   * A level is on its way that the film stands still for. It comes only to a picture that rests (core/stage.js, `watchLevel`), and the film would play to its end without it:
   * one the visitor chose, and the page's own first step up from Standard, also while the page has yet to look at the machine. That one comes once, as the page opens: who presses
   * Play at once has the egg before them a little longer. A step the page takes later by itself, to Film, waits for the end.
   */
  get levelComes() { const { waiting, quality, level, levels } = this.stage; return quality.choice !== "auto" ? Boolean(waiting) : level === "standard" && Boolean(waiting || (levels && quality.wondering)); }
  get needs() { return this.moves || Boolean(this.begins) || (this.state === "between" && this.at > UNCUT); }

  // ------------------------------------------------------------ frame by frame

  update(real) {
    const { lens, stage } = this, { rig } = stage;
    if (!this.on || !lens.active) return false;
    // The egg is first seen from where its two halves show, unless the address or a hand has the eye elsewhere.
    if (!this.placed && this.state === "egg" && this.egg?.worn) { this.placed = true; if (!rig.flight && this.untouched) rig.setView((this.stood = this.base(0))); }
    // On a phone a card that opens or shuts leaves the resting egg another room: it goes with it, unless a hand has the eye.
    else if (this.state === "egg" && this.stood && isPhone(stage.width) && !rig.flight && this.isAt(this.stood)) { const next = this.base(0); if (!this.isAt(next) || next.target.distanceTo(this.stood.target) > 1e-3 * next.distance) (rig.limits.maxDistance = Math.max(rig.limits.maxDistance, next.distance)), rig.setView((this.stood = next)); }
    if (!this.idle && !this.asked) { this.asked = true; const later = globalThis.requestIdleCallback ?? ((done) => setTimeout(done, 400)); later(() => { this.idle = true; this.make(); }, { timeout: 2500 }); }
    if (!this.work || this.work.gone) this.make(); // gone: the card was lost under it, and it is begun anew
    if (this.begins) {
      if (stage.cover || stage.warming) return true;
      if (!this.begins.over) { if (this.ready(this.at)) this.dissolve(() => this.first()); return true; }
      this.begins = null;
    }
    this.settle();
    if (this.moves) {
      if (this.out && rig.flight) return true;
      this.out = false;
      this.leave();
      if (!this.levelComes && this.ready(this.next(0.05))) {
        this.moving = true;
        if (this.way) this.along(real / 1000); else this.player.tick(real);
        this.moving = false;
        if (!this.moves) this.tell();
      }
    } else if (this.state !== "between" && this.at !== this.clock.placeOf(this.state)) this.leave(); // the strip was drawn along
    this.arrive();
    if (this.state === "between") this.camera(real / 1000);
    const says = `${this.here} ${this.state === "between" ? this.clock.phaseAt(this.at).now : ""} ${this.swims() > 0}`;
    if (says !== this.said) (this.said = says), this.tell();
    return this.shows(real) || this.moves || this.swims() > 0 || (this.state === "between" && !this.free && !this.neutral); // the eye is still going over to its place
  }

  next(by) { const { way, at } = this; return way ? at + Math.sign(way.to - way.from) * by : at + by; }

  along(seconds) {
    const { way } = this;
    way.t = Math.min(1, way.t + seconds / way.lasts);
    const t = way.t, eased = t * t * t * (t * (6 * t - 15) + 10);
    this.player.seek(t >= 1 ? way.to : way.from + (way.to - way.from) * eased);
    if (t >= 1) this.way = null;
  }

  /** Whether what shows of it is still changing, and how much of the lens's own picture shows beside it. */
  shows(real) {
    const { lens, stage: { rig } } = this, was = this.weight, chosen = lens.selected && !/^(species|stage):/.test(lens.selected);
    let there = this.state === "between" ? 1 : 0;
    // The egg is waited for a moment before its cell shows, so that the first picture is the egg's and no other.
    if (this.state === "egg" && quiet(lens) && !chosen && (this.egg?.worn || performance.now() - this.chosen < WAITS)) there = smooth(...INTO, rig.distance / Math.min(this.base(0).distance, lens.stopView(lens.currentStops.find(({ id }) => id === "cell")).distance));
    const came = this.come; this.come = clamp(came + (this.egg?.worn ? real / 350 : 0), 0, 1);
    this.weight = 1 - there;
    if (Math.abs(was - this.weight) < 1e-4) return this.come !== came || (there > 0 && !this.egg?.worn);
    lens.pictureWeight = this.weight;
    lens.fades(true);
    return true;
  }

  shown() { this.weight = this.lens.pictureWeight = 0; if (this.lens.stops) this.lens.fades(true); }
  /** Nothing of it is drawn, and the lens's own picture is whole. */
  hidden() { if (this.figure) this.figure.group.visible = this.egg.group.visible = false; if (this.weight !== 1) { this.weight = this.lens.pictureWeight = 1; if (this.lens.stops) this.lens.fades(true); } }

  /** The ground behind it: the one the page's own bodies stand on at a level. Whether it said one. */
  ground() {
    if (!this.clock || this.weight > 0.5 || !quiet(this.lens)) return false;
    this.stage.setGround?.({ standard: "figure", high: "deep", film: "deeper" }[this.stage.level] ?? null, 1);
    return true;
  }

  /** The animal's middle and how large it is at a second, in micrometres. */
  sizeAt(s) {
    const shape = this.figure?.worn?.shape;
    if (s <= BALL_ENDS || !shape) return { u: 1200 / 121, long: 1200, tall: 1200, middle: [60.5, 12.5, 0] };
    const { mm, whole } = shape.sizeAt(s), u = (mm * 1000) / 121, wide = smooth(39, 47, s), drawn = smooth(BALL_ENDS, 25, s); // the net begins where the ball was, to a hair
    return { u, long: whole * u, tall: u * (121 * (1 - smooth(20, 29, s)) + 90 * smooth(20, 29, s) + 60 * wide), middle: [60.5 + (whole / 2 - 60.5) * drawn, 12.5 - 0.5 * drawn - 4 * smooth(27, 32, s) * (1 - wide), 0] };
  }

  /** The part of the window that the page's cards leave the picture, in pixels: how wide and tall, and how far its middle lies to the right of the window's and above it. */
  room() {
    const { width, height, insets, cardsLeft = 0 } = this.stage, wide = isWide(width), { right: beside = 0, bottom: under = 0, left: held = 0 } = insets ?? {};
    let left = 10, right = 10, top = 250, low = 320; // on a phone below the species' card and above the foot
    if (wide) (left = Math.max(cardsLeft, held) + 16), (right = Math.max(beside, 178) + 12), (top = 70), (low = Math.max(under, 150));
    else if (beside || under) (right += beside), (top = 112), (low = under + top); // a card is open: the middle is the page's own, between the folded card's button and what stands over the strip (viewer.js, `setInsets`)
    else if (height <= 540) (right = 202), (top = 60), (low = 118); // held sideways: under the bar, over the strip, and left of the look's switch
    // The stage has moved its picture for an open card already (core/stage.js, `applyInsets`): that much is not moved again.
    return { wide: Math.max(120, width - left - right), tall: Math.max(!wide && (beside || under) ? 64 : 120, height - top - low), x: (left - right - held + beside) / 2, y: (low - top - under) / 2 };
  }

  /** The place the eye has of itself at a second. */
  base(s, home = this.home) {
    const { camera, height } = this.stage, { azimuth, polar, share } = seenAt(s), { long, tall } = this.sizeAt(s), half = Math.tan((camera.fov * Math.PI) / 360), room = this.room();
    const distance = (height / (2 * half)) * Math.max(tall / (room.tall * Math.min(0.94, share * 1.25)), long / (room.wide * Math.min(0.9, share * 1.28)));
    return { azimuth, polar, distance, target: this.aside(home, azimuth, polar, distance, room, half) };
  }

  /** The place to look at, so that `home` stands in the middle of the picture's room. */
  aside(home, azimuth, polar, distance, room, half) {
    const unit = (2 * distance * half) / this.stage.height, { sin, cos } = Math;
    return new THREE.Vector3(cos(azimuth), 0, -sin(azimuth)).multiplyScalar(-room.x * unit).add(this.side.set(-cos(polar) * sin(azimuth), sin(polar), -cos(polar) * cos(azimuth)).multiplyScalar(-room.y * unit)).add(home);
  }

  /** The eye goes with it, by its own way of looking at each second; what the visitor has turned, moved aside and how near they have come is kept on top. */
  camera(seconds) {
    const { rig } = this.stage, base = this.base(this.at), hand = (this.hand ??= this.held(base)), had = this.last;
    if (rig.flight) return void (this.last = null);
    if (had && Math.abs(rig.azimuth - had.azimuth) + Math.abs(rig.polar - had.polar) + Math.abs(rig.distance / had.distance - 1) + rig.target.distanceTo(had.target) / had.distance > 1e-4) this.free = true; // a hand was at it
    if (had) { hand.azimuth += rig.azimuth - had.azimuth; hand.polar += rig.polar - had.polar; hand.near *= rig.distance / had.distance; hand.off.add(this.side.copy(rig.target).sub(had.target).divideScalar(had.distance)); }
    const back = this.still ? 0 : 0.5 ** (seconds / HALF);
    if (!this.free) { hand.azimuth *= back; hand.polar *= back; hand.near **= back; hand.off.multiplyScalar(back); }
    else if (this.moves) { const near = clamp(hand.near, ...KEEPS); hand.near = near * (hand.near / near) ** back; hand.off.multiplyScalar(back); }
    this.rein(base);
    const azimuth = base.azimuth + hand.azimuth, polar = clamp(base.polar + hand.polar, 0.1, 2.6), distance = base.distance * hand.near, half = Math.tan((this.stage.camera.fov * Math.PI) / 360);
    const target = this.aside(this.home, azimuth, polar, distance, this.room(), half).addScaledVector(hand.off, distance), next = { azimuth, polar, distance, target };
    const same = had && Math.abs(azimuth - rig.azimuth) + Math.abs(polar - rig.polar) + Math.abs(distance / rig.distance - 1) < 1e-6 && target.distanceTo(rig.target) < 1e-6 * distance;
    if (!same) { const { velocity } = rig, kept = { ...velocity }; rig.setView(next); if (!this.moves) Object.assign(velocity, kept); }
    this.last = rig.view();
  }

  rein({ distance }) { this.stage.rig.limits = { minDistance: 0.12 * distance, maxDistance: 6 * distance, minPolar: 0.1, maxPolar: 2.6 }; }

  /** How the eye stands now beside where it would stand of itself. */
  held(base) {
    const { rig } = this.stage, turn = (a) => Math.atan2(Math.sin(a), Math.cos(a)), azimuth = turn(rig.azimuth - base.azimuth), polar = rig.polar - base.polar, half = Math.tan((this.stage.camera.fov * Math.PI) / 360);
    this.last = null;
    return { azimuth, polar, near: rig.distance / base.distance, off: rig.target.clone().sub(this.aside(this.home, rig.azimuth, rig.polar, rig.distance, this.room(), half)).divideScalar(rig.distance) };
  }

  /** How much its tail beats: a swimmer's, from when it is one until its legs carry it. */
  swims() { return this.state === "between" && !this.still && quiet(this.lens) && this.figure?.worn && !this.stage.decoration?.still ? smooth(30.5, 33, this.at) * (1 - smooth(47, 50.5, this.at)) : 0; }

  before() {
    const { figure, egg, stage, lens } = this, s = this.begins?.held ?? this.at;
    if (!lens.active) this.unasked(); // another view is shown
    if (!figure) return;
    const drawn = this.weight < 0.999 && lens.active && Boolean(this.clock), ball = s <= BALL_ENDS;
    figure.group.visible = drawn && !ball && Boolean(figure.worn); egg.group.visible = drawn && Boolean(egg.worn) && (ball || !figure.worn);
    if (!drawn) return;
    stage.camera.updateMatrixWorld(); // the eye may have been moved since the last picture, and the lamps stand by it
    if (this.dark !== stage.palette.dark) this.tint((this.dark = stage.palette.dark));
    const skin = figure.skin, view = stage.rig.view(), sky = stage.sky.intensity, plain = quiet(lens) ? null : stage.palette; // a status, a flux or a run: the form alone
    if (egg.group.visible) {
      const at = this.ready(s) ? s : Math.min(s, UNCUT), open = smooth(OPENS[0], OPENS[1], at) * (1 - smooth(OPENS[2], OPENS[3], at));
      skin.uAge.value = at; skin.uSunk.value = 1;
      skin.uStand.value = 1 - smooth(18.4, BALL_ENDS, at); // its furrows are only light by the time the net, which has none in its form, takes over
      egg.group.scale.setScalar(600); egg.group.position.copy(this.home);
      // Laid aslant, its pale half toward the eye; it turns upright before it divides, as a fertilised egg does within minutes.
      const { azimuth } = seenAt(0); egg.group.quaternion.setFromAxisAngle(this.side.set(Math.cos(azimuth), 0, -Math.sin(azimuth)), -LAID * (1 - smooth(0.2, 2.1, at))).multiply(UPRIGHT);
      skin.uWedge.value = 0.86 * open; skin.uTurn.value = Math.PI / 2 - (seenAt(17.6).azimuth + 0.12); // toward the eye
      egg.before(stage.camera, { sky, view, open, much: (1 - this.weight) * this.come, plain, size: stage });
      return;
    }
    if (!figure.worn) return; // neither is made yet: the hand came before the first of them
    const { shape } = figure.worn, { u, long, middle } = this.sizeAt(s), spun = -(Math.PI / 2) * (1 - smooth(BALL_ENDS, 24.4, s)), swims = this.swims();
    this.beat = ((this.beat ?? 0) + clamp((performance.now() - (this.drew ?? 0)) / 1000, 0, 0.05) * 7) % (2 * Math.PI);
    this.drew = performance.now();
    shape.lay(s, swims > 0 ? [swims * 3.2e-4, 0.030, this.beat, 84] : null);
    skin.uAge.value = s; skin.uSunk.value = 1 - 0.86 * smooth(BALL_ENDS, 22.6, s) - 0.14 * smooth(22.6, 25.2, s); // its cells grow too small to be seen
    figure.whole = shape.sizeAt(s).whole;
    figure.moment(s, { clear: smooth(...CLEARS, s), larva: 1 - smooth(...EMPTIES, s), plain, size: stage });
    figure.group.scale.setScalar(u); figure.group.rotation.z = spun;
    figure.group.position.set(...middle).multiplyScalar(-u).applyAxisAngle(Z, spun).add(this.home);
    figure.size = long; figure.middle.copy(this.home);
    figure.before(stage.camera, { sky, view, shadows: smooth(37, 41, s) }); // what is to cast one lies within the body before, and would cast it from there
    this.was = this.home.clone();
  }

  // ------------------------------------------------------------ what the page says of it

  /** Whether the picture is the life's and not the page's own: then these words stand on it. */
  get here() { return this.on && (this.state === "between" || this.weight < 0.5); }

  strip() {
    const { clock, player } = this;
    return { player, eventWord: "stage", stops: true, named: isWide(this.stage.width), label: "Life stage", play: true, read: (time) => clock.read(time), onStop: (event) => this.go(event.time), onRead: () => this.lens.onShown?.(`stage:${this.lens.file.id}.${clock.nearest(this.at).id}`), onLeave: this.lens.onLife && (() => this.lens.onLife(false)) };
  }

  /** The card of a stop (`stage:<species>.<stop>`): what is known of it, each with its paper, and what of the picture is only the picture's. Null for any other. */
  panel(id) {
    if (!this.on || typeof id !== "string") return null;
    const { file } = this.lens, { told } = this.clock, stop = told.stops.find((one) => id === `stage:${file.id}.${one.id}`);
    if (!stop) return null;
    const papers = { ...file.sources, ...told.sources }, system = file.stages.system, links = (keys) => (keys ?? []).map((key) => papers[key]).filter(Boolean).map((paper) => ({ text: paper.text, url: paper.doi ? `https://doi.org/${paper.doi}` : paper.url }));
    return {
      id, kind: "stage", group: "biology", label: stop.label, eyebrow: `A moment of the ${file.label.toLowerCase()}'s life`,
      chips: [...(stop.index ? [{ label: `NF ${stop.index}`, title: system?.label ?? "" }] : []), { label: "Illustration" }],
      plain: stop.known[0], note: told.says, doors: this.lens.onLife ? [{ label: "Back to stages", life: false }] : [],
      sections: [
        { title: "What is known of it", items: [...(stop.age ? [{ label: "Age", detail: stop.age }] : []), { label: "From the papers", lines: stop.known.slice(1), links: links(stop.sources) }, ...(stop.index ? [{ label: system.label, detail: stop.index, links: links(system.sources) }] : [])] },
        { title: "What is the picture's", items: [{ label: "Drawn, not measured", lines: [stop.drawn ?? "Its outline, its colours and how it comes to look like this are drawn after published descriptions."] }] },
      ],
    };
  }

  /** What the page says: the lens's own words (`said`) with the life's strip, and between its ends the life's in place of what the lens says of its own picture. Null without a life. */
  chrome(said) {
    if (!this.on) return null;
    said = { ...said, timeline: this.strip(), caveat: this.here ? this.clock.told.says : said.caveat };
    if (this.state !== "between") return said;
    const { view } = said, scenery = [this.at > CLEARS[0] ? "the glass" : null, "the light", this.swims() > 0 ? "the beat of its tail" : null].filter(Boolean), list = scenery.length > 1 ? `${scenery.slice(0, -1).join(", ")} and ${scenery.at(-1)} are` : `${scenery[0]} is`;
    return {
      ...said, rail: [{ id: "life", label: "The animal", title: "Bring the whole animal into the picture" }], railActive: "life", railNote: this.clock.told.ends, flux: null,
      view: {
        ...view, look: { ...view.look, notes: [`${list[0].toUpperCase()}${list.slice(1)} scenery.`] }, sizeNote: { text: "The whole animal is drawn at its size, by the bar below. Its shapes are the picture's." },
        species: view.species && { ...view.species, modelled: { state: "Drawn, not modelled", text: this.clock.told.modelled } },
      },
    };
  }

  /** The whole animal in the picture again: what a hand has done to the view is undone. */
  frame(id) {
    if (id !== "life" || this.state !== "between") return false;
    const { rig } = this.stage;
    rig.flyTo(this.base(this.at), 700);
    this.hand = null;
    return true;
  }

  scale() { return this.on && this.state === "between" ? { micronsPerUnit: 1, note: "an illustration" } : this.here ? { micronsPerUnit: 1 } : null; }

  tint(dark) { this.figure?.tint(dark); this.egg?.tint(dark); }

  dispose() { this.unasked(); this.stage.beforeDraw?.delete(this.drawing); this.stage.canvas?.removeEventListener("webglcontextrestored", this.back); this.egg?.dispose(); this.figure?.dispose(); for (const { shape } of this.shapes.values()) shape?.dispose(); }
}
