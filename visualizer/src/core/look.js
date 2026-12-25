// The look of a scene at rest: which of the seven effects are drawn, what a device that
// cannot keep up gives up, and the clock of what moves only for decoration.
//
// The user chose the effects on 15 November 2026, from a page of options
// (docs/FLUX_AND_LOOK.md): studio reflections, filmic light, soft translucency, contact
// shade, crowd drift, surface texture and membrane shimmer. Bloom is kept for flux.
//
// Nothing here draws. The stage owns one Look and one Decoration; a lens that wants the
// rich look says so while it is shown (the Cell view does), and reads from the Look which
// effects are on. The other views never ask, so they keep the look they had.
//
// For whoever builds flux (schema/QUANTITY_LAYERS.md, rule 12: decoration never moves with
// a direction, and stops while a layer on the motion channel shows):
//   stage.decoration.pause("flux")    the drift and the shimmer hold still
//   stage.decoration.resume("flux")   and move again, unless something else holds them
//   stage.setBloom(0.6)               bloom on, at that strength; stage.setBloom(0) is off
//                                     (options: { radius: 0 to 1, how wide; floor: how bright a thing must be })
//   stage.glow(object)                what the bloom shines from, with all it holds (core/passes.js);
//   stage.glow(object, false)         and no longer. Nothing shines that was not marked.
// A mark that carries data stays out of the look by its own material:
//   material.toneMapped = false            filmic light leaves its colour as its legend shows it
//   material.userData.noContact = true     it casts no contact shade and is not shaded as a surface
// One limit: contact shade is laid over the finished picture, so where a mark lies in front
// of a shaded crease of solid parts, the crease's shade dims the mark's pixels too (by a few
// parts in a hundred; never where nothing solid lies behind it). A layer whose colour is a
// quantity can ask the view to leave contact shade out while it shows (the `contact` word of
// stage.dress), or the marks can be drawn after the passes: that hook is not built yet.

/** The effects, in the order the page lists them. `cost` says what a frame pays for one. */
export const EFFECTS = [
  { id: "reflections", label: "Studio reflections", cost: "none in a frame: the surroundings are prepared once" },
  { id: "filmic", label: "Filmic light", cost: "a few lines in each lit surface's shader" },
  { id: "translucency", label: "Soft translucency", cost: "a few lines in the shader of the parts it is on" },
  { id: "contact", label: "Contact shade", cost: "the solid parts drawn once more, two passes at the shade's own size, and one over the screen" },
  { id: "texture", label: "Surface texture", cost: "four samples of a noise in the shader of the parts it is on" },
  { id: "drift", label: "Crowd drift", cost: "six sines for each point of the crowd" },
  { id: "shimmer", label: "Membrane shimmer", cost: "three samples of a noise over the membrane" },
];
const IDS = EFFECTS.map((effect) => effect.id);

/**
 * What a device that cannot keep the picture moving gives up, a step at a time: contact
 * shade at half size, then off; then the rest of what costs something in each frame.
 * Studio reflections and filmic light cost nothing to speak of, so they stay. `contact`
 * is the size of the contact shade's pictures, in screen pixels of the page for each of
 * theirs; `says` is what the page says while the step holds. `gain` is the most a step
 * can make a frame faster than the step above it, where anything bounds that: contact shade
 * at half size works on a quarter of the pixels, so a frame drawn with it is at best four
 * times as fast, were contact shade all of the frame. Nothing bounds what giving up a whole
 * effect saves (null).
 */
export const STEPS = [
  { id: "all", contact: 1, off: [], gain: null, says: null },
  { id: "contact at half size", contact: 0.5, off: [], gain: 4, says: "Contact shade is drawn at half size: this device could not keep the picture moving smoothly with all of it." },
  { id: "no contact shade", contact: 0, off: ["contact"], gain: null, says: "Contact shade is off: this device could not keep the picture moving smoothly with it." },
  { id: "light", contact: 0, off: ["contact", "texture", "translucency", "shimmer", "drift"], gain: null, says: "Only studio reflections and filmic light are on: this device could not keep the picture moving smoothly with the rest." },
];

// The rule. While the picture moves, the stage tells the look how long each frame took: the
// whole time from the frame before, however long. After a change (and when a view first asks),
// frames are let pass, for shaders compile; then a window of frames is taken, and its middle
// frame is judged against SLOW_MS. Where it is slower, the look steps down to the first step
// that could bring it under SLOW_MS, passing over a step whose gain (STEPS) is too small for
// that; then frames are let pass again. Both the frames let pass and the window end at a
// number of frames or at a time, whichever comes first, and never before a least number of
// frames:
//   let pass   SETTLE frames, or SETTLE_MS of frames, and at least SETTLE_LEAST;
//   judge      WINDOW frames, or WINDOW_MS of frames, and at least WINDOW_LEAST.
// On a device near SLOW_MS the frames come first, and the judgement is what it always was
// (a frame of 60 ms: 30 let pass, 45 judged, one step at a time). The times come first only
// for a device slower than ten frames a second while it lets frames pass, and than five while
// it judges; for a device that takes seconds a frame the least numbers come first, and a
// judgement takes five or six frames. A page drawn in software on one core took 3.1 s a frame
// of the spatial replay's view in the whole look, 3.0 s of it contact shade (3 and 5 December
// 2026). There, in most openings, contact shade goes at the first judgement, 10 to 15 s after
// the first moving frame, where frames alone took four minutes, and half size, which could not
// help, is passed over: so in ten of eleven openings (nine recorded with the look held and
// replayed through this rule; tests/look.test.mjs plays them). In one, whose input was not
// recorded, half size was tried first (judged 10 s after the first moving frame) and contact
// shade went at 31 s: most likely its first window's middle frame was one of the short gaps of
// frames handed over together (SETTLE_LEAST). Of the ten recorded, none fed the look a frame
// from before its picture was built.
// The look only ever steps down: a slow device is not made to try again until the visitor
// chooses the look anew.

// Where the middle frame of a window is slower than this, the picture is not moving
// smoothly: under 25 frames a second. The middle one, not the mean: a few long frames
// while shaders compile or a part is built say nothing of the device. And 25, not 30: a
// browser that saves power may hold a page to 30 frames a second, which is no fault to answer.
export const SLOW_MS = 40;
// The window: 45 frames, under two seconds of a picture that keeps up.
export const WINDOW = 45;
// Or nine seconds of frames, where 45 take longer: a device under five frames a second is
// judged in that while. Hitches must fill it, in more than half its frames, to be taken for the
// device: two stalls in a row that last nine seconds together are no hitch.
export const WINDOW_MS = 9000;
// And never fewer than three frames: the middle of three, so that one hitch decides nothing,
// nor a frame that the stage drew after a pause (a window hidden; the time it was away is
// one frame's).
export const WINDOW_LEAST = 3;
// After a change, this many frames are let pass before the next judgement: shaders compile.
export const SETTLE = 30;
// Or three seconds of frames, where 30 take longer: a compile on a device that keeps up is
// over well within that.
export const SETTLE_MS = 3000;
// And never fewer than two: the frames on their way when the change came, and the first drawn
// with it, which compiles what the change needs. Drawn in software, the browser lets the page
// hand over two or three frames before it has drawn the first, so the gaps come as a few short
// ones and one long one that pays for them; after a step one to three frames were still on
// their way, each at the old cost (3.0 to 3.2 s, 5 December 2026). Those beyond the two let
// pass fall in the window, fewer than its middle.
export const SETTLE_LEAST = 2;

/** Whether frames let pass, or a window, have ended: at `most` frames, or at `mostMs` of them and `least` frames. */
export const ended = (count, ms, most, mostMs, least) => count >= most || (count >= least && ms >= mostMs);

/**
 * The step a device whose middle frame took `middle` milliseconds goes down to from `step`:
 * the first below it that could bring the frame under SLOW_MS, or the last.
 */
export function stepFor(step, middle) {
  const needed = middle / SLOW_MS;
  let gain = 1;
  for (let next = step + 1; next < STEPS.length; next++) {
    gain *= STEPS[next].gain ?? Infinity;
    if (gain >= needed) return next;
  }
  return STEPS.length - 1;
}

export class Look {
  constructor() {
    this.choice = "rich"; // what the visitor chose: "rich" or "plain"
    this.held = false; // every chosen effect stays on whatever the frame rate
    this.step = 0; // how far down STEPS the device has gone
    this.manual = new Map(); // an effect switched by hand in the trial: id -> on
    this.trial = false; // whether the trial's readout is asked for
    this.wanted = false; // whether the view now shown wants the rich look at all
    this.listeners = new Set();
    this.times = []; // the window's frames, in milliseconds
    this.windowMs = 0; // and their sum
    this.settling = { frames: 0, ms: 0 }; // the frames let pass since the last change, or null once they have been
  }

  /** Calls back whenever what is drawn may have changed. Returns how to stop it. */
  onChange(callback) {
    this.listeners.add(callback);
    return () => this.listeners.delete(callback);
  }

  /** The frames judged so far let go: a window begins afresh. */
  restart() {
    this.times.length = 0;
    this.windowMs = 0;
    this.settling = { frames: 0, ms: 0 };
  }

  changed() {
    this.restart();
    for (const callback of this.listeners) callback(this);
  }

  /**
   * The visitor's choice. "plain" is the look as it was; "rich" is the seven effects, with
   * the device's fallback; "full" is rich and held: every effect stays on whatever the
   * frame rate, for pictures and for judging on a device. Choosing again starts afresh:
   * a device that had stepped down tries all of it once more.
   */
  choose(word) {
    if (!["rich", "plain", "full"].includes(word)) return false;
    this.choice = word === "plain" ? "plain" : "rich";
    this.held = word === "full";
    this.step = 0;
    this.manual.clear();
    this.changed();
    return true;
  }

  /** A view says whether it wants the rich look while it is shown. */
  want(wanted) {
    if (this.wanted === Boolean(wanted)) return;
    this.wanted = Boolean(wanted);
    this.changed();
  }

  /** Switch one effect by hand (the trial). From then on the device's fallback rests: the visitor is judging. */
  set(effect, on) {
    if (!IDS.includes(effect)) return;
    this.manual.set(effect, Boolean(on));
    this.held = true;
    this.changed();
  }

  get rich() {
    return this.wanted && this.choice === "rich";
  }

  /** Whether an effect is drawn now. */
  on(effect) {
    if (!this.rich) return false;
    if (this.manual.has(effect)) return this.manual.get(effect);
    return !STEPS[this.step].off.includes(effect);
  }

  /** The size of the contact shade's pictures: 1, 0.5, or 0 where it is off. */
  get contact() {
    if (!this.on("contact")) return 0;
    return STEPS[this.step].contact || 1;
  }

  /** What the page must say of the look as it now is, or null where all that was chosen is drawn. */
  says() {
    if (!this.rich || this.held) return null;
    return STEPS[this.step].says;
  }

  /** The effects drawn now, by id. */
  drawn() {
    return IDS.filter((id) => this.on(id));
  }

  /**
   * One frame took this long, in milliseconds (the whole time from the frame before), while
   * the picture was moving. Returns true where the device has just stepped down, by the rule
   * above (SLOW_MS and the constants after it).
   */
  frame(milliseconds) {
    if (!this.rich || this.held || this.step >= STEPS.length - 1) return false;
    if (!(milliseconds > 0)) return false;
    const settling = this.settling;
    if (settling) {
      settling.frames += 1;
      settling.ms += milliseconds;
      if (ended(settling.frames, settling.ms, SETTLE, SETTLE_MS, SETTLE_LEAST)) this.settling = null;
      return false;
    }
    this.times.push(milliseconds);
    this.windowMs += milliseconds;
    if (!ended(this.times.length, this.windowMs, WINDOW, WINDOW_MS, WINDOW_LEAST)) return false;
    const middle = this.times.sort((a, b) => a - b)[Math.floor(this.times.length / 2)];
    this.times.length = 0;
    this.windowMs = 0;
    if (middle <= SLOW_MS) return false;
    this.step = stepFor(this.step, middle);
    this.changed();
    return true;
  }
}

/**
 * The clock of what moves for decoration only (a drifting crowd, a shimmering membrane).
 * It stands still for a visitor who asks for less motion, and while anything holds it:
 * flux holds it for as long as flux shows, so that only data moves then.
 */
export class Decoration {
  constructor({ still = false } = {}) {
    this.time = 0; // seconds of decoration shown so far
    this.still = still; // the visitor asks for less motion
    this.holds = new Set();
  }

  pause(reason = "paused") {
    this.holds.add(reason);
  }

  resume(reason = "paused") {
    this.holds.delete(reason);
  }

  get moving() {
    return !this.still && this.holds.size === 0;
  }

  /** Advance by a frame of dt milliseconds. Returns whether decoration is moving. */
  tick(dt) {
    if (!this.moving) return false;
    this.time += dt / 1000;
    return true;
  }
}
