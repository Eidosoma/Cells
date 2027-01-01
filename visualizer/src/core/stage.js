// The stage: one renderer, camera and light rig shared by every lens. It draws only
// when something changed or a lens is animating, and it owns picking.

import * as THREE from "../three.js";
import { OrbitRig } from "./controls.js";
import { readPalette, watchTheme } from "./theme.js";
import { Look, Decoration } from "./look.js";
import { Finish } from "./passes.js";
import { lookNumbers } from "./materials.js";
import { ShadowPatches } from "./shadow_patches.js";
import { Quality, LEVELS, GRADES, GROUNDS, RULES, pixelsFor, contactFor } from "./quality.js";
import { GpuTimer } from "./gpu_timer.js";
import { coverOf } from "./cover.js";
import { asIf, LATER, PIECES_MS, shadersOf } from "./making.js";
import { drawGuarded } from "./frame_guard.js";
import { Partly } from "./partly.js";
import { waits } from "./waits.js";

/**
 * What a level asks of contact shade, as the passes take it: its samples (core/quality.js, GRADES), and whether neighbours work it out between them
 * (core/fine_shade.js). They do where the view's level has lamps that cast shadows, as things on a table have: solid things fill the picture there, and
 * the shade was most of what it cost. Elsewhere it stays as it was. (Nothing glows in a view with such lamps.)
 */
const asked = (level, levels) => ({ samples: GRADES[level].contact.samples, shared: Boolean(levels?.[level]?.shadow) });

// What a view that asks for nothing gets of the look at rest: nothing (see dress()).
const FIT = { rich: false, filmic: true, exposure: 1.08, contact: true, reach: 1, shade: 0.6 };

/** The curve that light is brought to the screen by: three.js's neutral one, or none. It is part of every lit surface's shader. */
export const CURVES = { filmic: THREE.NeutralToneMapping, plain: THREE.NoToneMapping };

/**
 * The least share of the whole window's size a picture is drawn at into the room the page's cards leave (setDrawInto): a
 * fifth. Below it a picture is too small to read, and a room that narrow (a part's panel and the charts side by side on a
 * laptop's window, 0.13 at 1280 by 720) has the picture drawn at a fifth, its ends under the cards.
 */
export const LEAST_DRAWN = 0.2;

/** A gap between two frames longer than this, in milliseconds, is no frame but a pause: the window was hidden, the machine slept. */
export const PAUSE_MS = 2000;

/**
 * The two times of a frame, from the gap since the frame before, in milliseconds. `dt` is a
 * step for what glides (the camera, a look that settles): never more than a tenth of a
 * second, so that a hitch is no jump. `real` is the time that really passed, for what keeps a
 * stated clock (a replay's playhead says its speed): the long frames of a slow device count
 * in full, up to two seconds. A longer gap is a pause and counts as one step, as it always
 * did. (Half a second was tried first: the checks' own browser, which draws in software and
 * at times leaves more than half a second between frames, then ran a replay at a fifth of
 * the speed it stated.)
 */
export function frameTimes(gap) {
  const passed = Math.max(0, gap), dt = Math.min(100, passed);
  return { dt, real: passed > PAUSE_MS ? dt : passed };
}

/**
 * The order solid things are drawn in: by surface, and the things of one surface from near to far. three.js's own puts copies (instances) after
 * single things of the same surface before it looks at how near they are; where two lie equally deep, that changes which of them is seen.
 */
const inOrder = (a, b) => a.groupOrder - b.groupOrder || a.renderOrder - b.renderOrder || a.material.id - b.material.id || a.z - b.z || a.id - b.id;

export class Stage {
  /** `keeps`: the canvas keeps its picture, so that the next may be drawn partly (core/partly.js). That costs a copy of the canvas for each picture shown, so it is asked for only where a view may use it. */
  constructor({ canvas, host, keeps = false }) {
    this.canvas = canvas;
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance", preserveDrawingBuffer: keeps });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.localClippingEnabled = true;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.BasicShadowMap; // the edge is drawn by core/settled/light.js
    this.renderer.setOpaqueSort(inOrder);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.1, 5000);
    this.rig = new OrbitRig(this.camera, canvas, () => this.invalidate());

    this.sky = new THREE.HemisphereLight(0xffffff, 0x8899aa, 2.1);
    this.sun = new THREE.DirectionalLight(0xffffff, 1.5);
    this.sun.position.set(40, 90, 55);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.bias = -0.0006;
    this.sun.shadow.normalBias = 0.05;
    this.scene.add(this.sky, this.sun, this.sun.target);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.listeners = new Set();
    // What draws a picture of its own before each picture, from the camera as it then stands (after every tick has
    // moved it): a field's cloud draws the depth of what it stops at (lenses/spatial_cloud.js).
    this.beforeDraw = new Set();
    this.afterRender = new Set();
    this.paletteListeners = new Set();
    this.palette = readPalette(host);
    this.motion = matchMedia("(prefers-reduced-motion: reduce)");
    this.reducedMotion = this.motion.matches;
    // The look at rest (core/look.js): which effects are drawn, the clock of what moves only for
    // decoration, the numbers every enriched material shares, and what the view shown asks for.
    this.look = new Look();
    this.decoration = new Decoration({ still: this.reducedMotion });
    this.numbers = lookNumbers();
    this.fit = { ...FIT };
    // The quality levels (core/quality.js): the level reached, the shown view's own table of them (null for a view
    // that has Standard alone), and the level its picture is drawn at now.
    this.quality = new Quality();
    this.levels = null;
    this.level = "standard";
    this.levelListeners = new Set();
    this.waiting = null; // the level the picture changes to once the view is still and what it needs is made, or null
    this.asked = null; // a view's own change of its picture, made once what it needs is (`changeWhenMade`), or null
    this.maker = null; // what the shown view makes beforehand for its picture at a level: a list of pieces (core/making.js)
    this.making = null; // the pieces under way for the change that waits, or null
    this.aside = new Set(); // what the shown view makes in the page's own time, while nobody waits for it (`meanwhile`)
    this.busy = false; // whether the frame before made some of what is made beforehand
    this.stillFor = 0; // and how long it has been, in milliseconds
    this.cover = null; // the picture as it stood, fading over the new one (core/cover.js)
    this.warming = null; // while the new picture's shaders are made ready: how to end the wait
    this.shownAbove = new WeakSet(); // the views' tables already drawn above Standard in this page
    this.quality.onChange(() => this.applyLook());
    this.finish = null; // the finishing passes (core/passes.js), made when first asked for
    this.patches = new ShadowPatches(this.renderer); // what one look tells of a lamp's shadow (core/shadow_patches.js)
    this.names = null; // a view's own: gives the things that move in the picture shown, where nothing else does, or null (core/partly.js)
    this.shimmerStands = null; // and for how many milliseconds the look's shimmer may stand meanwhile
    this.partly = keeps ? new Partly(this) : null;
    this.moving = false;
    this.look.onChange(() => this.applyLook());
    // A visitor may ask for less motion while the page is open: what the page says of the look follows.
    this.onMotion = () => {
      this.reducedMotion = this.decoration.still = this.motion.matches;
      this.look.changed();
    };
    this.motion.addEventListener("change", this.onMotion);
    this.width = 1;
    this.height = 1;
    this.needsRender = true;
    this.running = false;
    this.last = 0;

    this.stopWatching = watchTheme(() => this.refreshPalette());
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(host);
    this.onVisibility = () => this.invalidate();
    document.addEventListener("visibilitychange", this.onVisibility);
    // A lost context that has come back: three.js sets itself up again and core/environment.js makes its
    // surroundings again, each in its own listener; the picture is then drawn again.
    this.onRestored = () => this.invalidate();
    canvas.addEventListener("webglcontextrestored", this.onRestored);
    // And what holds the page to Standard from then on (core/quality.js): a card that was lost once was asked for too much.
    this.onLost = () => {
      this.uncover();
      this.partly?.forget();
      this.timer = this.making = null;
      this.aside.clear(); // whoever had it made begins anew once the card is back (`gone`)
      this.quality.lost();
    };
    canvas.addEventListener("webglcontextlost", this.onLost);
    this.resize();
    this.applyPalette();
  }

  // ------------------------------------------------------------ drawing

  /** Ask for a frame. Cheap to call often. */
  invalidate() {
    if (this.disposed) return;
    this.needsRender = true;
    if (!this.running) {
      this.running = true;
      this.last = performance.now();
      this.frameRequest = requestAnimationFrame((time) => this.frame(time));
    }
  }

  /**
   * "frames=1" in the address: a small readout at the foot of the picture of the frames this
   * device really draws, as the mean time between the frames drawn in the last second and the
   * frames a second that makes. The server that checks the page draws in software, so the figure
   * that counts is the one read on the visitor's own device. Absent, nothing is shown and
   * nothing is measured. It only watches frames as they are drawn: it asks for none, and the
   * clock the views keep (frameTimes) is not touched.
   */
  showFrames(parent) {
    if (this.frames) return;
    const box = document.createElement("div");
    box.className = "frame-readout";
    box.setAttribute("role", "status");
    Object.assign(box.style, { position: "absolute", left: "max(16px, env(safe-area-inset-left, 0px))", bottom: "4px", zIndex: "6", padding: "1px 6px", borderRadius: "6px", border: "1px solid var(--line)", background: "var(--bg-raised)", color: "var(--muted)", font: "12px/1.3 var(--font-body, system-ui, sans-serif)", fontVariantNumeric: "tabular-nums", pointerEvents: "none" });
    (parent || this.canvas.parentNode || this.host).append(box);
    const drawn = [];
    const watch = () => drawn.push(performance.now());
    const write = () => {
      const now = performance.now();
      // The frames of the last second; where a frame takes longer than that, the last two. It says
      // what was measured: a picture that stands and a device that stalls both draw no frame.
      while (drawn.length > 2 && drawn[0] < now - 1000) drawn.shift();
      if (drawn.length < 2) box.textContent = "Frames: fewer than two drawn yet";
      else if (drawn.at(-1) < now - 4000) box.textContent = "Frames: none drawn in the last 4 seconds";
      else {
        const mean = (drawn.at(-1) - drawn[0]) / (drawn.length - 1);
        box.textContent = `Frames: ${mean.toFixed(1)} ms · ${(1000 / mean).toFixed(mean > 100 ? 1 : 0)} a second, over the last ${mean > 1000 ? "two frames" : "second"}`;
      }
    };
    this.afterRender.add(watch);
    const timer = setInterval(write, 500);
    write();
    this.frames = { box, stop: () => (this.afterRender.delete(watch), clearInterval(timer), box.remove()) };
  }

  /** A lens registers a tick(dt, time, real) that returns true while it is animating (frameTimes says what dt and real are). */
  onTick(callback) {
    this.listeners.add(callback);
    return () => this.listeners.delete(callback);
  }

  /**
   * One frame, and the next one asked for where there is to be one. An error thrown in it goes on to the browser as it is, and no frame
   * follows it by itself; but none runs then, and `running` says so, so that the next `invalidate` (a drag, a press, a new size) draws again.
   */
  frame(time) {
    if (this.disposed) return;
    let more = false;
    try {
      // A frame's timestamp can be a little earlier than the clock read when it was asked for.
      const gap = time - this.last;
      const { dt, real } = frameTimes(gap);
      this.last = time;
      const { level, partial } = this;
      let animating = this.rig.update(dt);
      if (document.visibilityState === "visible") {
        for (const tick of this.listeners) animating = tick(dt, time, real) || animating;
      }
      // What moves for decoration only keeps no frame coming by itself: it moves while a view does.
      const ticks = animating && this.decoration.tick(dt), some = Boolean(this.partly?.may(animating));
      if (ticks && !some) this.numbers.time.value = this.decoration.time; // in a picture drawn partly it stands: elsewhere on the canvas it stands too
      if (this.needsRender || animating) {
        // A frame drawn into a context just lost fails inside three.js; the frames go on, and the restore draws again (core/frame_guard.js).
        // While a new picture's shaders are made ready the old one's copy stands (fadeOver), and nothing is drawn under it.
        if (!this.warming) drawGuarded(() => (this.timed ? this.timed(some) : this.draw()), () => this.renderer.getContext().isContextLost());
        for (const callback of this.afterRender) callback();
        this.needsRender = false;
        // A device that cannot keep a moving picture smooth gives up part of the rich look. The look is told the
        // whole time since the frame before, not dt, which stops at a tenth of a second: it judges how slow.
        // Above Standard the quality level is judged first; only at Standard does the look give up effects of its own.
        // A frame that follows on some making of what the next picture needs says nothing of how this one moves.
        // Nor does one that follows on a picture drawn partly, whose time this is: whole ones are what is drawn as soon as the eye moves.
        if (animating && this.moving && !this.busy && !partial) (this.quality && this.level !== "standard" ? !this.look.held && !this.cover && this.quality.frame(gap) : this.look.frame(gap));
      }
      this.moving = animating;
      animating = this.watchLevel?.(gap) || animating;
      // A level taken after the draw gave the canvas other pixels and so emptied it: drawn again before the browser shows it, or in the next
      // frame where the old picture's copy lies over it.
      if (this.level !== level && !this.warming && !this.cover) drawGuarded(() => this.draw(), () => this.renderer.getContext().isContextLost());
      if (!this.warming && this.patches?.owes()) this.needsRender = true; // one more, also at rest: the first turn then finds all of it made
      // A frame asked for within this one, after its picture was drawn (a level taken, the old picture let go), is given too: `invalidate`
      // asks the browser for none while a frame runs, so it would be owed for good.
      more = !this.disposed && (animating || this.needsRender) && document.visibilityState === "visible";
      if (more) this.frameRequest = requestAnimationFrame((next) => this.frame(next));
    } finally {
      if (!more) this.running = false;
    }
  }

  /** One picture: the scene as it always was drawn, with the finishing passes over it where a view asked for them. `some`: it may be drawn into the last one, where something moved (core/partly.js). */
  draw(some = false) {
    if (this.beforeDraw) for (const callback of this.beforeDraw) callback();
    this.patches?.update(this.scene, this.camera);
    const { partly } = this;
    if (!partly) return drawWhole(this);
    try {
      const as = partly.look();
      this.partial = some && as && partly.time === this.numbers.time.value;
      if (this.partial) return counted(this.renderer, () => partly.draw());
      drawWhole(this);
      partly.drawnWhole(as);
    } finally {
      this.scene.matrixWorldAutoUpdate = true;
    }
  }

  // ------------------------------------------------------------ the look at rest

  /**
   * A view asks for the rich look while it is shown, and says what of it fits now:
   *   rich      whether it wants the look at all (a view that never asks keeps the look it had);
   *   filmic    false while its colours carry a meaning (status colours): those stay as their legend shows them;
   *   exposure  how much light filmic light lets in: a little over 1 keeps the middle tones where they were;
   *   contact   false while nothing solid is near enough for contact shade to show;
   *   reach     how far one part closes another in, in the scene's units; shade  how dark, 0 to 1.
   * `levels` is the view's own table of what it has above Standard (core/quality.js), or null; and `maker(level)` gives the pieces in which
   * what its picture at a level needs is made beforehand (core/making.js), where it has any.
   */
  dress(fit = {}, levels = null, maker = null) {
    this.fit = { ...FIT, ...fit };
    if (levels !== this.levels && this.uncover) this.uncover();
    this.levels = levels;
    if (maker !== this.maker) this.making = null;
    this.maker = maker;
    this.dressing = true; // a view that dresses sees to its own part of a level: it is not called back
    this.look.want(this.fit.rich);
    this.applyLook();
    this.dressing = false;
  }

  /** The level the picture is to be drawn at: the one reached, where the view shown has it and the look is Rich; else Standard. */
  levelNow() {
    if (!this.look.rich || !this.levels) return "standard";
    // A view without the level reached is drawn at the highest it has below it.
    return LEVELS.slice(0, LEVELS.indexOf(this.quality.level) + 1).reverse().find((level) => level === "standard" || this.levels[level]);
  }

  /**
   * Brings the picture to its level. Down, where the device could not keep up, at once. Up, and at the visitor's own
   * choice, once the view is still (`watchLevel`). A view opened is drawn at Standard first, so that it never waits;
   * one already drawn above it in this page opens there.
   */
  applyLevel() {
    const level = this.levelNow();
    if (level === this.level) {
      if (!this.waiting) return;
      this.waiting = this.making = null; // what was made for the one that waited is not wanted: the view lets go of it
      this.tellWait();
      if (!this.dressing) for (const callback of this.levelListeners) callback(level);
      return;
    }
    const down = LEVELS.indexOf(level) < LEVELS.indexOf(this.level);
    const now = this.dressing ? down || this.shownAbove.has(this.levels) : down && (this.quality.choice === "auto" || this.quality.out === "lost" || !this.look.rich);
    if (now) this.takeLevel(level);
    else if (this.waiting !== level) {
      this.waiting = level;
      this.making = null;
      this.stillFor = 0;
      this.tellWait();
      this.invalidate();
    }
  }

  /** The level taken: the pixels the picture is drawn with, and the view's own dress (`onLevel`). */
  takeLevel(level) {
    this.uncover();
    this.level = level;
    this.waiting = this.making = null;
    if (level !== "standard") this.shownAbove.add(this.levels);
    this.applyPixels();
    this.quality.restart();
    this.look.restart();
    if (!this.dressing) for (const callback of this.levelListeners) callback(level);
    this.invalidate();
  }

  /** Calls back when the level the shown view is drawn at has changed under it. Returns how to stop it. */
  onLevel(callback) {
    this.levelListeners.add(callback);
    return () => this.levelListeners.delete(callback);
  }

  /**
   * After each frame: the machine is looked at once the first picture of a view with levels stands and the page is idle; what a change
   * that waits needs is made, a little in each frame; and the change is made once all of it is there, a level's once the camera has been still
   * for a while too. Returns whether frames must go on for it.
   */
  watchLevel(gap) {
    this.busy = false;
    this.tellWait();
    if (this.levels && !this.quality.met && !this.meeting) {
      this.meeting = true;
      const idle = globalThis.requestIdleCallback ?? ((callback) => setTimeout(callback, 200));
      idle(() => {
        this.meeting = false;
        if (this.disposed) return;
        const { wondering } = this.quality, facts = wondering ? this.facts() : null;
        if (facts || !wondering) this.quality.meet(facts); // else the card is lost just now: it is asked after a frame drawn once it is back
      }, { timeout: 3000 });
    }
    const { camera, rig } = this, e = camera.projectionMatrix.elements;
    const place = [...camera.position, ...camera.quaternion, e[0], e[5], e[8], e[9]].join();
    const still = place === this.place && !rig.pointers?.size;
    this.place = place;
    // The first touch ends the fade: the new picture stands. A flight the page itself flies goes on under it.
    if (!still && this.cover && !rig.flight) this.uncover();
    // What the visitor asked for and waits for comes before what is made ahead; a level the page goes to by itself, after it. A list with a share of its own is waited for too, and longest.
    if (this.aside?.size && this.renderer.getContext().isContextLost()) return false; // nothing can be made: its coming back asks for a frame (`onRestored`)
    const [aside] = this.aside ?? [], ahead = aside && (aside.share || (!this.asked && !(this.waiting && this.quality.choice !== "auto")));
    if (ahead && !this.warming && this.work(aside, aside.share)) this.aside.delete(aside);
    if (!this.waiting && !this.asked) return Boolean(this.aside?.size);
    if (this.warming) return true; // one change stands before the next is begun
    this.stillFor = still ? this.stillFor + gap : 0;
    if (ahead && !rig.instant) return true; // one thing at a time
    if (!rig.instant) {
      if (!still && !this.asked) return true; // while the camera is moved the frames are all its own
      if (!this.make() || (this.waiting && this.stillFor < RULES.stillMs)) return true;
    }
    this.changeOver(still || Boolean(rig.flight));
    return false;
  }

  /** Tells the page's bar (core/waits.js) of a picture the visitor asked for and waits for. A level the page goes to by itself is no wait. */
  tellWait() {
    const on = !this.disposed && Boolean(this.asked || (this.waiting && this.quality.choice !== "auto") || (this.warming && this.wait));
    if (on) this.wait ??= waits.begin("the picture");
    else this.wait = this.wait?.end() ?? null;
  }

  /**
   * A view's own change of its picture that asks for other surfaces (its colours, say): made once what the new picture needs is, from one picture
   * to the other. Until then the old one stands, moves and answers. One asked for before gives way to it; null: none is to be made after all.
   */
  changeWhenMade(change) {
    const at = change && this.rig.instant; // transitions off: there is no picture between, and no wait
    this.asked = at ? null : change;
    this.making = null;
    this.tellWait();
    if (at) this.fadeOver(change);
    else this.invalidate();
  }

  /** What the next picture needs is another thing now (another cell, another size): its pieces are begun anew. What was made is kept by whoever made it. */
  remake() {
    this.making = null;
  }

  /**
   * Has `pieces` (core/making.js) made in the page's own time: what a later picture of the shown view needs, while nobody waits for it. Lists are taken one
   * at a time, in the order they came, and however many there are a frame has the same few milliseconds for them, also while the camera moves. A list may
   * wait for the card (LATER), and the others wait with it: one that needs a file is handed over once the file is there. Returns how to call it off;
   * and, as that function's `first`, how to have it go before the others where it is needed soon, and with more milliseconds of each frame (`share`) where somebody
   * has come to wait for it. Either does nothing once it is made.
   * `gone` tells that it is no longer on the list: where that was not the caller's doing the card was lost, and what is still needed is to be asked for again.
   */
  meanwhile(pieces) {
    const list = (function* () {
      yield LATER;
      yield* pieces;
    })();
    this.aside.add(list);
    this.invalidate();
    const off = Object.assign(() => this.aside.delete(list), { first: (share) => this.aside.has(list) && ((list.share = share), (this.aside = new Set([list, ...this.aside]))) });
    return Object.defineProperty(off, "gone", { get: () => !this.aside.has(list) });
  }

  /** As many of the pieces as one frame has room for. Returns whether the last of them is made. */
  work(pieces, share = PIECES_MS) {
    let made = false;
    this.busy = true;
    drawGuarded(() => {
      const until = performance.now() + share;
      do {
        const { done, value } = pieces.next();
        if (done) made = true;
        if (done || value === LATER) return;
      } while (performance.now() < until);
    }, () => this.renderer.getContext().isContextLost());
    return made;
  }

  /** What the change that waits needs, a piece or a few of it. Returns whether all of it is made. */
  make() {
    this.making ??= this.pieces(this.levelNow());
    return this.work(this.making);
  }

  *pieces(level) {
    if (this.maker) yield* this.maker(level);
    if (this.levels?.[level]?.shadow) yield* this.patches.making(this.camera);
    if (this.finish) yield* this.finish.making(this.scene, this.camera, { ...asked(level, this.levels), corners: level !== "standard", shadows: this.levels?.[level]?.shadow?.kind });
  }

  /** Whether the picture stands at the level reached, with nothing on its way (what a check waits for). */
  get settled() {
    return this.quality.met && !this.waiting && !this.asked && !this.warming && !this.cover && !waits.waiting;
  }

  /** The change that waits, made: the view's own, the level's, or both; from one picture to the other (`fadeOver`), or at once while the visitor moves the camera, which would end a fade anyway. */
  changeOver(fades = true) {
    const change = () => {
      const { asked, waiting } = this;
      this.asked = this.making = null;
      asked?.();
      if (!waiting) return;
      this.takeLevel(this.levelNow());
      this.applyLook();
    };
    if (fades) this.fadeOver(change, true);
    else change();
  }

  /**
   * From one picture to the other: the old one is drawn and copied over the canvas in one go, `change` made and the new
   * one's shaders made ready beneath, then the copy fades. Nothing moves for it: camera, places and sizes are the same in both.
   * With less motion asked for, or transitions off, the new picture simply stands. A copy that is fading already goes on over the new one.
   * `parted`: the copy is one piece of work and the change the next, so that the page answers between them; should the copy be taken off there
   * (a touch), the change is not made, and it is the caller's to ask again.
   */
  fadeOver(change, parted = false) {
    const plainly = this.reducedMotion || this.rig.instant, before = this.warming ? null : this.cover;
    let cover = null;
    if (!plainly && !this.disposed) {
      drawGuarded(() => this.draw(), () => this.renderer.getContext().isContextLost());
      cover = coverOf(this.canvas);
    }
    const turn = () => {
      if (cover) this.cover = null;
      change();
      if (!cover) return;
      if (this.cover) this.uncover();
      this.cover = cover;
      this.warming = setTimeout(ready, RULES.warmMs);
      this.warm(() => this.cover === cover && this.warming, ready);
    };
    const ready = () => {
      if (this.cover !== cover || !this.warming) return;
      clearTimeout(this.warming);
      this.warming = null;
      // The next frame draws the new picture; the old one fades over it.
      const drawn = () => {
        this.afterRender.delete(drawn);
        if (this.cover === cover) cover.fade(RULES.fadeMs, () => this.cover === cover && (this.cover = null));
      };
      this.afterRender.add(drawn);
      this.invalidate();
    };
    if (cover) cover.before = before;
    if (!cover || !parted) return turn();
    this.cover = cover;
    this.warming = setTimeout(turn, 0);
  }

  /**
   * Has the shaders of what is shown made, those that were not made beforehand, and calls back once they stand. (three.js's own `compileAsync`
   * does this for the whole scene, the views not shown included, and fails where a material is let go while it waits.)
   */
  warm(waiting, ready) {
    const { renderer, scene, camera } = this, shown = [];
    scene.traverseVisible((object) => {
      for (const material of [object.material].flat()) if (material) shown.push(asIf(object, material));
    });
    const pieces = shadersOf(renderer, shown, { scene, camera });
    const look = () => {
      if (!waiting()) return;
      let left = true;
      drawGuarded(() => {
        for (const until = performance.now() + PIECES_MS; left && performance.now() < until; ) {
          const { done, value } = pieces.next();
          left = !done;
          if (value === LATER) break;
        }
      }, () => renderer.getContext().isContextLost());
      if (left) setTimeout(look, 4);
      else ready();
    };
    look();
  }

  /** The old picture taken off, wherever its change stands. */
  uncover() {
    if (this.warming) clearTimeout(this.warming);
    this.warming = null;
    for (let { cover } = this; cover; cover = cover.before) cover.drop();
    this.cover = null;
    this.invalidate();
  }

  /**
   * What the browser says of the machine (core/quality.js, ruledOut). Asked once, after the first picture, and only where the page is left to choose.
   * Null where the card is lost: what it says then (nothing, of its samples or its name) would be taken for a machine that lacks them.
   */
  facts() {
    const gl = this.renderer.getContext();
    if (gl.isContextLost()) return null;
    const names = gl.getExtension("WEBGL_debug_renderer_info");
    // The browser's own word that WebGL would be slow here: it refuses a surface asked for on that condition.
    const trial = document.createElement("canvas").getContext("webgl2", { failIfMajorPerformanceCaveat: true });
    trial?.getExtension("WEBGL_lose_context")?.loseContext();
    if (gl.isContextLost()) return null; // lost while it was asked
    return {
      renderer: String(gl.getParameter(names ? names.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || ""),
      slow: !trial,
      floats: Boolean(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float")),
      samples: gl.getParameter(gl.MAX_SAMPLES),
      touch: matchMedia("(pointer: coarse)").matches,
      side: Math.min(screen.width, screen.height),
      saveData: navigator.connection?.saveData === true,
    };
  }

  /** One picture, with the card's own time for it asked where that could show room to spare for Film: of a whole one, which is what the level has to have room for. */
  timed(some = false) {
    const timer = !some && this.quality.timing && this.level !== "standard" ? (this.timer ??= new GpuTimer(this.renderer.getContext())) : null;
    if (timer) this.quality.timer = timer.available;
    const took = timer?.read();
    if (took) this.quality.drew(took);
    timer?.begin();
    try {
      this.draw(some);
    } finally {
      timer?.end();
    }
  }

  /** The picture's own pixels for each of the page's, by its level. */
  applyPixels() {
    const ratio = pixelsFor(this.level, window.devicePixelRatio, this.width, this.height);
    if (ratio !== this.renderer.getPixelRatio()) this.renderer.setPixelRatio(ratio);
  }

  /**
   * The ground behind the picture, where a level asks for one (`null`: the page's own), and how much of it there is, for one
   * that gives way as the camera moves (`depth`, 0 to 1). The address may name another (`groundAsked`, GROUNDS); who draws it
   * listens (`onGround`: the page, whose colour it is).
   */
  setGround(name, depth = 1) {
    const ground = name && GROUNDS.includes(this.groundAsked) ? this.groundAsked : name, much = Math.round(depth * 100) / 100;
    if (ground === this.ground && much === this.groundDepth) return;
    Object.assign(this, { ground, groundDepth: much });
    this.onGround?.(ground, much);
  }

  /** How many pixels of the level shown stand where Standard has one, side by side: 1 at Standard. */
  get finerBy() {
    const ratio = window.devicePixelRatio;
    return this.level === "standard" ? 1 : pixelsFor(this.level, ratio, this.width, this.height) / pixelsFor("standard", ratio, this.width, this.height);
  }

  /** Bring the renderer, the shared numbers and the passes in line with the look as it now is. */
  applyLook() {
    this.applyLevel?.(); // the levels are the Rich look's: Plain is always Standard
    const { look, fit, numbers } = this, filmic = look.on("filmic") && fit.filmic;
    numbers.translucency.value = look.on("translucency") ? 1 : 0;
    numbers.texture.value = look.on("texture") ? 1 : 0;
    numbers.shimmer.value = look.on("shimmer") ? 1 : 0;
    numbers.drift.value = look.on("drift") ? 1 : 0;
    // Filmic light: highlights roll off instead of clipping (three.js's "neutral" curve, the
    // Khronos one made to keep colours true). A mark whose colour carries a meaning stays out
    // of it by its own material (toneMapped false).
    this.renderer.toneMapping = CURVES[filmic ? "filmic" : "plain"];
    this.renderer.toneMappingExposure = filmic ? fit.exposure : 1;
    const size = fit.contact ? look.contact : 0;
    if (size > 0 || this.finish) {
      this.finish ??= new Finish(this.renderer);
      const { level = "standard" } = this;
      // The bloom takes its pictures' size from contact shade's, and glows wider or narrower with it: with flux on, Standard's size.
      const drawn = this.finish.bloom.strength > 0 ? size : contactFor(level, size, this.width, this.height);
      this.finish.setContact(drawn, { reach: fit.reach, strength: fit.shade, ...asked(level, this.levels), corners: level !== "standard" });
    }
    this.invalidate();
  }

  /**
   * Bloom, for flux: on at this strength, off at 0. Only what was marked with glow() shines.
   * `radius` is how wide the glow spreads (0 to 1); `floor` how bright a marked thing must be.
   */
  setBloom(strength = 0, options = {}) {
    if (!(strength > 0) && !this.finish) return;
    this.finish ??= new Finish(this.renderer);
    this.finish.setBloom(strength, options);
    if (this.level && this.level !== "standard") this.applyLook(); // the contact pictures' size, which the bloom shares
    this.invalidate();
  }

  /** Mark an object, with all it holds, as something the bloom shines from; glow(object, false) unmarks it. */
  glow(object, on = true) {
    this.finish ??= new Finish(this.renderer);
    this.finish.glow(object, on);
    this.invalidate();
  }

  resize() {
    const width = this.host.clientWidth;
    const height = this.host.clientHeight;
    if (!width || !height) return;
    this.width = width;
    this.height = height;
    this.renderer.setPixelRatio(pixelsFor(this.level, window.devicePixelRatio, width, height));
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    // A tall, narrow screen needs a wider field of view to keep the subject in frame.
    this.camera.fov = width < height ? 46 : 34;
    this.applyInsets();
    this.uncover(); // the old picture was of another size
    if (this.level !== "standard") this.applyLook(); // contact shade's own pictures follow the window above Standard
    this.invalidate();
  }

  /**
   * Pixels covered by panels on the right and bottom, and by cards on the left (asked for by a
   * view that wants its room clear of them: the Laws library); the view shifts to stay centred
   * in what they leave.
   */
  setInsets({ right = 0, bottom = 0, left = 0 } = {}) {
    this.insets = left ? { right, bottom, left } : { right, bottom };
    this.applyInsets();
    this.invalidate();
  }

  applyInsets() {
    const { right = 0, bottom = 0, left = 0 } = this.insets || {};
    if (this.drawInto && (right || left)) {
      // The whole window's picture drawn smaller into the room (setDrawInto): the camera stands where it stood, and its
      // picture of the whole window, `whole` times its size, is centred in the room the cards leave. The view offset's
      // whole is that smaller picture and the window a view about it, from its corner at (-x, -y): a whole smaller than the
      // view widens the frustum (a larger whole would narrow it, a part of the picture made larger). Never smaller than
      // LEAST_DRAWN: where the room is narrower than that (a part's panel and the charts side by side on a laptop's window,
      // or no room at all between them and the card), the picture is drawn at that share, centred where the room is, its
      // ends under the cards, rather than shrunk to nothing.
      const width = this.width, height = this.height, across = Math.max(0, width - left - right), tall = Math.max(1, height - bottom);
      const whole = Math.max(LEAST_DRAWN, Math.min(1, across / width, tall / height));
      const x = left + across / 2 - (whole * width) / 2, y = tall / 2 - (whole * height) / 2;
      this.camera.setViewOffset(whole * width, whole * height, -x, -y, width, height);
      this.drawn = whole;
    } else if (right || bottom || left) {
      this.camera.setViewOffset(this.width, this.height, (right - left) / 2, bottom / 2, this.width, this.height);
      this.drawn = 1;
    } else {
      this.camera.clearViewOffset();
      this.drawn = 1;
    }
    this.camera.updateProjectionMatrix();
  }

  /**
   * Whether the whole window's picture is drawn smaller into the room the insets leave (on), or moved to the room's middle
   * at its size (off: as the stage has always drawn it, and as every view but a camera preset's has it). Asked for by the
   * experiments view while a package's camera preset places the camera (src/lenses/spatial_presets.js): a preset says
   * where the camera stands, and what it frames across the window is then all in view beside the page's cards, never under
   * them. Only where cards stand at the picture's side (a wide window): a sheet along a phone's foot moves the picture up as
   * before. `drawn` is how large the picture is drawn: 1, or less while it is drawn into the room, never less than
   * LEAST_DRAWN. What measures by the picture reads its projection (core/focal.js), which says it.
   */
  setDrawInto(on) {
    if (Boolean(on) === Boolean(this.drawInto)) return;
    this.drawInto = Boolean(on);
    this.applyInsets();
    this.invalidate();
  }

  // ------------------------------------------------------------ theme

  onPalette(callback) {
    this.paletteListeners.add(callback);
    return () => this.paletteListeners.delete(callback);
  }

  refreshPalette() {
    const next = readPalette(this.host);
    if (JSON.stringify(next) === JSON.stringify(this.palette)) return;
    this.palette = next;
    this.applyPalette();
    for (const callback of this.paletteListeners) callback(next);
    this.invalidate();
  }

  applyPalette() {
    this.sky.intensity = this.palette.dark ? 1.5 : 2.1;
    this.sky.groundColor.set(this.palette.dark ? 0x1b2a3a : 0x9fb0c0);
    this.sun.intensity = this.palette.dark ? 1.9 : 1.5;
  }

  // ------------------------------------------------------------ picking

  /** The nearest pickable object under a client point, among the given roots. */
  pick(clientX, clientY, roots) {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = metBy(this.raycaster, roots);
    let sketch = null;
    for (const hit of hits) {
      // pickFilter lets a shape ignore hits on parts of it that are clipped away.
      if (hit.object.userData.pickFilter && !hit.object.userData.pickFilter(hit)) continue;
      let id = null, shown = true, passThrough = false, blocker = false, seeThrough = false;
      for (let node = hit.object; node; node = node.parent) {
        if (!node.visible) shown = false;
        if (node.userData.unpickable) passThrough = true;
        if (node.userData.blocker) blocker = true;
        if (node.userData.seeThrough) seeThrough = true;
        // One mesh may hold many parts: its pick is then a function of what was hit.
        if (id === null && node.userData.pick) id = typeof node.userData.pick === "function" ? node.userData.pick(hit) : node.userData.pick;
      }
      if (!shown || passThrough) continue; // hidden things and illustrations do not stop a click (metBy asks few of them)
      if (blocker) break; // a solid surface such as a plate does
      if (!id) continue;
      if (seeThrough) {
        // A sketched part is picked only if nothing solid is seen through it.
        sketch ??= { id, object: hit.object, point: hit.point };
        continue;
      }
      return { id, object: hit.object, point: hit.point };
    }
    return sketch;
  }

  /** Project a world point to pixel coordinates; z > 1 means behind the camera or beyond. */
  project(point, out) {
    out.copy(point).project(this.camera);
    out.x = (out.x * 0.5 + 0.5) * this.width;
    out.y = (-out.y * 0.5 + 0.5) * this.height;
    return out;
  }

  dispose() {
    this.disposed = true;
    this.waiting = this.asked = this.making = this.maker = null;
    this.tellWait();
    cancelAnimationFrame(this.frameRequest);
    this.listeners.clear();
    this.aside.clear();
    this.beforeDraw.clear();
    this.afterRender.clear();
    this.paletteListeners.clear();
    this.levelListeners.clear();
    this.frames?.stop();
    this.stopWatching();
    this.observer.disconnect();
    document.removeEventListener("visibilitychange", this.onVisibility);
    this.canvas.removeEventListener("webglcontextrestored", this.onRestored);
    this.canvas.removeEventListener("webglcontextlost", this.onLost);
    this.uncover();
    this.motion.removeEventListener("change", this.onMotion);
    this.finish?.dispose();
    this.partly?.dispose();
    this.patches.dispose();
    this.rig.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
  }
}

/** All of the picture. */
function drawWhole({ renderer, scene, camera, finish, width, height }) {
  if (!finish?.active) return renderer.render(scene, camera);
  counted(renderer, () => {
    finish.setSize(width, height);
    finish.before(scene, camera);
    renderer.render(scene, camera);
    finish.after();
  });
}

/** The counts of what `draw` draws are of the whole frame, not of its last pass. */
function counted({ info }, draw) {
  info.autoReset = false;
  info.reset();
  try {
    draw();
  } finally {
    info.autoReset = true; // also where a pass failed (a context lost within the frame)
  }
}

/** Whether a pick passes through this object whatever a ray meets of it, and with it through all it holds. */
const passed = (object) => !object.visible || Boolean(object.userData.unpickable);

/**
 * What a ray meets of the roots and all they hold, nearest first: three.js's own Raycaster.intersectObjects, but that a
 * thing hidden or passed through, itself or by what holds it, is not asked by three.js's own test, which looks at every
 * triangle of a form near the ray and at every copy of an instanced one. Stage.pick drops every such hit, so its answer
 * is the same. A thing that answers a ray in its own way (a `raycast` of its own) is asked wherever it stands, since it
 * may keep what it met, or that it met nothing, for another (src/bodies/rod_bacterium.js, ownRaycast). `visible` is the
 * object's: a press-only form is hidden by its material alone, and is asked.
 */
export function metBy(raycaster, roots) {
  const hits = [];
  const ask = (object, through) => {
    through = through || passed(object);
    if ((!through || Object.hasOwn(object, "raycast")) && object.layers.test(raycaster.layers) && object.raycast(raycaster, hits) === false) return;
    for (const child of object.children) ask(child, through);
  };
  for (const root of roots) {
    let through = false;
    for (let node = root.parent; node; node = node.parent) through = through || passed(node);
    ask(root, through);
  }
  return hits.sort((a, b) => a.distance - b.distance);
}

/** Free the GPU resources of a lens's objects. */
export function disposeTree(root) {
  root.traverse((object) => {
    object.geometry?.dispose?.();
    // Where its copies stand and their colours are its own, not its geometry's. (Whatever else still draws with them, as what casts the key light's shadow
    // does, core/key_shade.js, shares its geometry too, which was let go just now: three.js sends the card both again.)
    if (object.isInstancedMesh) object.dispose();
    const materials = Array.isArray(object.material) ? object.material : object.material ? [object.material] : [];
    for (const material of materials) {
      material.map?.dispose?.();
      material.dispose?.();
    }
  });
}
