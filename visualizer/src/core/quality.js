// The quality levels: how richly a view that has more than one level is drawn, and how the page finds which.
//
// Standard is the picture the page has always drawn, and the only one a view without a table of
// levels has. High and Film are drawn over the same scene: what stands where, how large it is and
// what a colour says never change with the level (docs/FLUX_AND_LOOK.md, "Quality levels").
//
// How the level is found, where the visitor leaves it to the page ("auto"):
//   1. the first picture is Standard, whatever the machine or the choice, and waits for nothing;
//   2. once the page is idle after it, what cannot draw more is ruled out (`ruledOut`): a browser
//      that draws without a graphics card, one that lacks what a level needs, a phone's screen, one
//      that asks to save data, and one that a program drives (a check's);
//   3. everything else goes to High, while the view is still;
//   4. from then on the visitor's own moves are judged: frames must come slowly AND the graphics card's own
//      timer must say that the card is what they wait for (`burdened`). Frames also come slowly where the
//      processor is busy with something else, and a level lower would not help there. A card that cannot
//      keep up goes down a level, at once and for good: the page never tries again by itself, and the
//      browser remembers for RULES.rememberDays. Where the browser has no such timer, or it answers nothing,
//      the time between frames is all there is, and it alone decides: there a busy processor can still do it;
//   5. Film is reached only where the graphics card's own timer shows room to spare. The time between
//      frames cannot show it: a screen of 60 frames a second gives 16.7 ms whether the card is idle or
//      nearly full. Where the browser has no such timer the page stays at High, and Film is chosen by
//      hand. It climbs once a page at most, and never after a step down: it does not swing.
// A level chosen by hand holds whatever the frames take, with a note where they are slow, and is
// kept for the next visit. A word in the address (`quality=`) wins over it and is not kept.
//
// No three.js in here, so that the rules can be tested alone and kept if the renderer changes.

import { ended } from "./look.js";

/** The levels, from the lightest up. */
export const LEVELS = ["standard", "high", "film"];
/** Their names on the page, with the choice that leaves it to the page. */
export const CHOICES = [["auto", "Auto"], ["standard", "Standard"], ["high", "High"], ["film", "Film"]];
const NAMES = Object.fromEntries(CHOICES);

/**
 * What each level asks of the stage, for any view (what a view adds of its own stands in the view's own
 * table, e.g. src/lenses/machines_levels.js).
 *   pixels   the picture's own pixels for each of the page's: at least, at most, and how many in all at most
 *            (a very large window is drawn a little coarser rather than slower). More of them is also what
 *            smooths edges further: how many samples the browser's own antialiasing takes is fixed when the
 *            page's drawing surface is made and cannot be asked for in three.js without another pass;
 *   shadow   the shadow map's side, in texels, for each lamp a view makes its sun of (Film's are several);
 *   contact  contact shade: how many pixels the solid parts' picture has for each of the page's (against the look's own), its samples, and
 *            how many pixels in all at most. Above Standard also `points`: for how many places the
 *            shade is worked out, for each of the page's pixels, as many as at Standard; each pixel of the picture then has it from those round
 *            it on its own surface (core/fine_shade.js). Until 30 December 2026 it was worked out for every one of the pixels;
 *   budget   the most a view's table may let a frame draw at this level.
 */
export const GRADES = {
  standard: { pixels: { least: 0, most: 2, total: Infinity }, shadow: 2048, contact: { size: 1, samples: 12, total: Infinity }, budget: { draws: 64, triangles: 240_000 } },
  high: { pixels: { least: 1.5, most: 2.5, total: 12e6 }, shadow: 4096, contact: { size: 1.5, points: 1, samples: 16, total: 5e6 }, budget: { draws: 96, triangles: 500_000 } },
  film: { pixels: { least: 2, most: 3, total: 20e6 }, shadow: 2048, contact: { size: 2, points: 1, samples: 24, total: 8e6 }, budget: { draws: 200, triangles: 1_500_000 } },
};

/**
 * Every threshold of the rules above, in one place. The three that rest on the graphics card's own time (`slowCardMs`, `cardShare`,
 * `roomMs`) are set from what was measured on one strong card, on a machine whose processors were busy (docs/FLUX_AND_LOOK.md, section
 * 13, has the table); the rest are arithmetic and judgement. An ordinary laptop has not been measured. Where a number here
 * changes, say so with the date and where.
 */
export const RULES = {
  measured: "24 December 2026, on one strong card of a server, in a browser with no window",
  // Going down: the middle frame of a window slower than this, under 40 frames a second (Standard's own rule, look.js, says
  // 40 ms). A screen of 50 Hz (20 ms) is no fault, nor, by the card's rule below, a browser that holds the page to 30 frames a second.
  slowMs: 25,
  // And the card's own time for a frame, the middle of the same window's, over this (what a 60 Hz screen leaves it), and at least
  // this share of the time between frames: a card asked for little runs slowly to save power, and its frame then takes longer than
  // it need, with the card idle most of the time. Measured: with the processors busy, frames came 26 to 200 ms apart at every level, and the
  // card's own time was never more than 0.27 of that, though at a tenth of its full clock one frame took it up to 51 ms.
  // `cardLeast` answers are waited for, over `cardWindows` windows at most.
  slowCardMs: 16.7, cardShare: 0.5, cardLeast: 2, cardWindows: 3,
  // The frames let pass after a change, and the window judged: each ends at a number of frames or at a time, and never before the least.
  settle: 20, settleMs: 2000, settleLeast: 2,
  window: 30, windowMs: 3000, windowLeast: 3,
  // Going up: the card's own time for a frame at High, the middle of so many, under this. Measured, and brought to one clock where it
  // had risen: a frame at Film takes the card 1.8 to 2.3 times as long as at High in the Cell view and 3.7 to 4.6 times on the shelves, so 3.5 ms becomes
  // 16 at the worst, inside a 60 Hz screen's 16.7. (A card that dozes gives longer times, and the page then stays at High.)
  roomMs: 3.5, roomFrames: 40,
  // How long this browser remembers that the device went down.
  rememberDays: 30,
  // The change to a better picture: the camera still this long, then the old picture fades over the new one.
  stillMs: 200, fadeMs: 300,
  // How long the new picture's shaders may take to be ready before it is shown all the same.
  warmMs: 2500,
  // A phone: a screen pressed with a finger whose short side is under this, in the page's pixels.
  phoneSide: 600,
  // What a level needs: samples of antialiasing in a drawn picture.
  samples: 4,
};

/** Names a browser gives a renderer that draws without a graphics card. */
export const SOFTWARE = /swiftshader|llvmpipe|softpipe|lavapipe|software|basic render|gdi generic|mesa offscreen/i;

/** How many of the picture's pixels stand for one of the page's, on a screen of `ratio`, in a window of `width` by `height`. */
export function pixelsFor(level, ratio, width, height) {
  const { least, most, total } = (GRADES[level] || GRADES.standard).pixels;
  const wanted = Math.min(Math.max(ratio || 1, least), most);
  return Math.min(wanted, Math.max(1, Math.sqrt(total / Math.max(1, width * height))));
}

/** The size of the picture contact shade is worked out from at a level, where the look asks for `size` (1, 0.5, or 0 for off). */
export function contactFor(level, size, width, height) {
  const { size: more, total } = (GRADES[level] || GRADES.standard).contact;
  return size * Math.min(more, Math.max(1, Math.sqrt(total / Math.max(1, width * height))));
}

/**
 * Why the page stays at Standard by itself, or null where nothing speaks against more. `facts` is what the browser said
 * (stage.js, `facts`): the renderer's name, whether it says WebGL would be slow, what it can draw into, the screen, and
 * whether a program drives it.
 */
export function ruledOut({ driven = false, renderer = "", slow = false, floats = true, samples = 16, touch = false, side = Infinity, saveData = false } = {}) {
  if (driven) return "driven";
  if (slow || SOFTWARE.test(renderer || "")) return "software";
  if (!floats || samples < RULES.samples) return "lacking";
  if (touch && side < RULES.phoneSide) return "phone";
  if (saveData) return "saving";
  return null;
}

/** What the page says of each reason; a browser driven by a program is told nothing. */
const WHY = {
  driven: null,
  software: "Drawn at Standard: this browser draws without a graphics card.",
  lacking: "Drawn at Standard: this browser cannot draw what the higher levels need.",
  phone: "Drawn at Standard on a small screen.",
  saving: "Drawn at Standard: this browser asks to save data. A higher level can be chosen.",
  lost: "Drawn at Standard: the graphics card was lost for a moment. A higher level can be chosen again.",
};

/**
 * The grounds a level may stand on, a little darker each (page.css, --ground-<name>), for the owner to choose from by the
 * address (`ground=`); "plain" is the page's own ground, as at Standard. The ground is the room's and stands for nothing.
 */
export const GROUNDS = ["plain", "mist", "slate", "dusk"];

const KEY = "cells-quality";
const DAY = 86_400_000;
const middleOf = (list) => [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)];
const below = (level) => LEVELS[Math.max(0, LEVELS.indexOf(level) - 1)];

export class Quality {
  /** `store` gives the browser's storage, which may be refused; `now` the time of day in milliseconds; `driven` whether a program drives the browser. */
  constructor({ store = () => globalThis.localStorage, now = () => Date.now(), driven = globalThis.navigator?.webdriver === true } = {}) {
    Object.assign(this, { store, now, driven });
    this.choice = "auto"; // what the visitor, or the address, chose
    this.named = false; // the address chose it: it is not kept
    this.level = "standard"; // the level reached
    this.met = false; // whether the first picture is over and the machine was looked at
    this.out = null; // why the page stays at Standard by itself, or null
    this.top = "film"; // the highest level the page may go to by itself, lowered by a step down
    this.climbed = false; // whether it has gone up to Film by itself
    this.stepped = null; // the level it stepped down from in this page, or null
    this.slow = false; // whether a level chosen by hand draws slowly
    this.timer = false; // whether the browser tells the card's own time for a frame (the stage says)
    this.listeners = new Set();
    this.restart();
  }

  /** Calls back whenever the level reached, the choice or what is said of them may have changed. Returns how to stop it. */
  onChange(callback) {
    this.listeners.add(callback);
    return () => this.listeners.delete(callback);
  }

  changed() {
    for (const callback of this.listeners) callback(this);
  }

  /** The frames judged so far let go: a window begins afresh. */
  restart() {
    this.settling = { frames: 0, ms: 0 };
    this.times = [];
    this.windowMs = 0;
    this.smooth = false; // whether a window at this level has been judged fast enough
    this.card = []; // the card's own time for each frame it was asked about at this level, the last RULES.roomFrames
    this.taken = []; // and since the window judged began
    this.silent = 0; // windows of slow frames in a row in which it answered too little
  }

  // ------------------------------------------------------------ what is kept between visits

  read() {
    try {
      const kept = JSON.parse(this.store()?.getItem(KEY) || "null");
      return kept && typeof kept === "object" ? kept : {};
    } catch {
      return {}; // refused, or not this page's writing
    }
  }

  /** Keeps `change` with what was kept; false where the browser keeps nothing (the choice then holds while the page is open). */
  keep(change) {
    try {
      const storage = this.store();
      if (!storage) return false;
      storage.setItem(KEY, JSON.stringify({ ...this.read(), ...change }));
      return true;
    } catch {
      return false;
    }
  }

  /**
   * As the page opens: the address's word, else what this browser kept. A browser driven by a program reads only the
   * address: a check's picture never hangs on who holds the graphics card, nor on what another page of its profile chose.
   */
  open(word = null) {
    const kept = this.driven ? {} : this.read();
    if (NAMES[word]) Object.assign(this, { choice: word, named: true });
    else if (NAMES[kept.choice]) this.choice = kept.choice;
    const down = kept.down;
    if (LEVELS.includes(down?.to) && this.now() - down.at >= 0 && this.now() - down.at < RULES.rememberDays * DAY) this.top = down.to;
  }

  // ------------------------------------------------------------ the level

  /** Whether a program drives the browser and its address asked for nothing: Standard, whatever the machine. */
  get pinned() {
    return this.driven && !this.named && this.choice === "auto";
  }

  /** Whether the page must look at the machine before it knows the level (a level chosen by name needs no look). */
  get wondering() {
    return !this.met && this.choice === "auto" && !this.pinned;
  }

  /** The first picture is over: `facts` says what the machine is (read only where the page is left to choose). */
  meet(facts = null) {
    if (this.met) return;
    this.met = true;
    this.facts = facts;
    // The address's own "auto" asks to see what the page would do for a visitor: driving the browser is then no reason.
    this.out = this.pinned || facts ? ruledOut({ ...facts, driven: this.pinned }) : null;
    this.reach(this.wanted());
  }

  /** The level the choice asks for now. */
  wanted() {
    if (!this.met) return "standard";
    if (this.choice !== "auto") return this.choice;
    if (this.out) return "standard";
    return LEVELS.indexOf(this.top) < LEVELS.indexOf("high") ? this.top : "high";
  }

  reach(level) {
    this.level = level;
    this.restart();
    this.changed();
  }

  /**
   * The visitor's choice: a level by name, or "auto". Kept for the next visit, but not a word of the address's. Choosing
   * starts afresh: what the page had stepped down from may be tried again.
   */
  choose(word) {
    if (!NAMES[word]) return false;
    Object.assign(this, { choice: word, named: false, top: "film", climbed: false, stepped: null, slow: false });
    if (this.out === "lost") this.out = null;
    if (word === "auto" && this.met && !this.facts) this.met = false; // never looked at the machine: the stage does so now
    this.keep({ choice: word, down: null });
    this.reach(this.wanted());
    return true;
  }

  /** The graphics context was lost: Standard, and no more by itself. */
  lost() {
    if (this.level === "standard") return;
    this.out = "lost";
    this.slow = false;
    this.reach("standard");
  }

  /** Whether the card's own time is worth asking for: at every level above Standard, since it is what a level is judged by. */
  get timing() {
    return this.level !== "standard";
  }

  /**
   * Whether the machine has room to fetch and make things before anybody asks for them: one that is drawn above Standard, whoever chose that,
   * in a browser that does not ask to save data. Elsewhere a thing is fetched when it is needed.
   */
  get ahead() {
    return this.met && this.level !== "standard" && !this.facts?.saveData && !this.slow;
  }

  /** Whether the page may still go up to Film by itself. */
  get climbing() {
    return this.choice === "auto" && this.level === "high" && this.top === "film" && !this.climbed && !this.stepped;
  }

  /**
   * Whether slow frames are the card's doing: true or false by its own timer, or null while too little has been heard from it.
   * Without a timer (`timer` false, set by the stage), or with one that stays silent, the slow frames alone say so.
   */
  burdened(gap) {
    if (!this.timer) return true;
    if (this.taken.length >= RULES.cardLeast) {
      const card = middleOf(this.taken);
      return card > RULES.slowCardMs && card >= RULES.cardShare * gap;
    }
    this.silent += 1;
    return this.silent >= RULES.cardWindows ? true : null;
  }

  /**
   * One frame took this long, in milliseconds (the whole time from the frame before), while the picture was moving at a
   * level above Standard. Returns true where the page has just gone down a level.
   */
  frame(milliseconds) {
    if (this.level === "standard" || !(milliseconds > 0)) return false;
    const { settling } = this;
    if (settling) {
      settling.frames += 1;
      settling.ms += milliseconds;
      if (ended(settling.frames, settling.ms, RULES.settle, RULES.settleMs, RULES.settleLeast)) Object.assign(this, { settling: null, taken: [] });
      return false;
    }
    this.times.push(milliseconds);
    this.windowMs += milliseconds;
    if (!ended(this.times.length, this.windowMs, RULES.window, RULES.windowMs, RULES.windowLeast)) return false;
    const gap = middleOf(this.times), late = gap > RULES.slowMs, slow = late && this.burdened(gap);
    this.times = [];
    this.windowMs = 0;
    this.smooth = !late;
    if (slow === null) return false; // too little heard from the card: its answers are kept, and the next window decides
    this.taken = [];
    this.silent = 0;
    if (this.choice !== "auto") {
      // Chosen by hand it holds; the page says where it is slow, and stops saying so where it no longer is.
      if (slow !== this.slow) {
        this.slow = slow;
        this.changed();
      }
      return false;
    }
    if (!slow) {
      this.climb();
      return false;
    }
    this.stepped = this.level;
    this.top = below(this.level);
    if (!this.named) this.keep({ down: { to: this.top, at: this.now() } });
    this.reach(this.top);
    return true;
  }

  /** The card's own time for one frame, in milliseconds, where the browser tells it. Nothing, or nought, is no answer. */
  drew(milliseconds) {
    if (!this.timing || !(milliseconds > 0)) return;
    this.taken.push(milliseconds);
    this.card.push(milliseconds);
    if (this.card.length > RULES.roomFrames) this.card.shift();
    this.climb();
  }

  /** Up to Film, once: where the frames of a window kept up and the card's own time shows room to spare. */
  climb() {
    if (!this.climbing || !this.smooth || this.card.length < RULES.roomFrames || middleOf(this.card) > RULES.roomMs) return;
    this.climbed = true;
    this.reach("film");
  }

  // ------------------------------------------------------------ what the page says

  /** What the page says beside the switch, or null. */
  says() {
    if (this.choice !== "auto") {
      if (this.out === "lost") return WHY.lost;
      return this.slow ? `The picture moves slowly at ${NAMES[this.level]} on this device.` : null;
    }
    if (!this.met) return null;
    if (this.stepped) return `Drawn at ${NAMES[this.level]}: this device could not keep the picture moving smoothly at ${NAMES[this.stepped]}.`;
    if (this.out) return WHY[this.out];
    if (this.top === "standard") return "Drawn at Standard: this device could not keep a richer picture moving smoothly on an earlier visit.";
    return `Drawn at ${NAMES[this.level]}.`;
  }

  /** The same in the two words that stand on the folded switch: what is chosen, and the level the page found for it or that it is slow ("" for neither). */
  short() {
    const chosen = CHOICES.find(([word]) => word === this.choice)[1], said = this.says();
    return [chosen, !said ? "" : this.choice === "auto" ? NAMES[this.level] : this.slow ? "slow" : ""];
  }

  /** Whether what the page says is more than the level's name: a picture that moves slowly, or a level this machine is kept from. */
  get noted() {
    const said = this.says();
    return said !== null && said !== `Drawn at ${NAMES[this.level]}.`;
  }
}
