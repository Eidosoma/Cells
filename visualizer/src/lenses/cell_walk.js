// Brownian motion, as its law has it: what is loose in a fluid goes, in a time dt, a way that chance alone gives, on each axis with a mean of nothing and a
// variance of 2 D dt, where D (its diffusion coefficient) is what was measured for a thing like it. Steps follow one another and remember nothing, so its mean square way
// grows as 2 D t on each axis, and there is no place it is drawn back to. What turns, turns by the same law, a small turn at a time.
//
// It is that and no more: no forces between the walkers, no crowding, no flow. A way that would lead through a wall (`room`) is not taken, and the walker waits for
// its next step. Since a way there is as likely as the way back, a crowd that fills a room evenly goes on filling it evenly. That holds at any length of step, if two things do: whatever a step
// could lead through is asked for (`room.crosses`), and the length is the same for all in one room, near a wall and far from it. So steps are long, and no shorter than the ways between the walls ask.
//
// Nothing here knows of the page, of three.js or of cells: lengths are in what the caller counts in, times in seconds of the thing shown. A living cell's
// motion is made with it (cell_living.js), in the rooms of cell_rooms.js.

/** Chance in steps of a normal law: its middles of equal parts, so that their mean is nothing and their mean square is one, to the last figure. None is larger than about 4, so no step is a great leap. */
const PARTS = 1 << 12;
const NORMAL = (() => {
  // The normal law's own scale turned about (by fractions of polynomials, 1.15e-9 of itself off at most), then set to a mean square of one.
  const lower = (p) => { const q = Math.sqrt(-2 * Math.log(p)); return (((((-7.784894002430293e-3 * q - 3.223964580411365e-1) * q - 2.400758277161838) * q - 2.549732539343734) * q + 4.374664141464968) * q + 2.938163982698783) / ((((7.784695709041462e-3 * q + 3.224671290700398e-1) * q + 2.445134137142996) * q + 3.754408661907416) * q + 1); };
  const middle = (p) => { const q = p - 0.5, r = q * q; return ((((((-3.969683028665376e1 * r + 2.209460984245205e2) * r - 2.759285104469687e2) * r + 1.38357751867269e2) * r - 3.066479806614716e1) * r + 2.506628277459239) * q) / (((((-5.447609879822406e1 * r + 1.615858368580409e2) * r - 1.556989798598866e2) * r + 6.680131188771972e1) * r - 1.328068155288572e1) * r + 1); };
  const at = (p) => (p < 0.02425 ? lower(p) : p > 0.97575 ? -lower(1 - p) : middle(p)), all = Float64Array.from({ length: PARTS }, (_, k) => at((k + 0.5) / PARTS));
  for (let k = 0; k < PARTS / 2; k++) all[PARTS - 1 - k] = -all[k];
  const one = Math.sqrt(all.reduce((sum, x) => sum + x * x, 0) / PARTS);
  return Float32Array.from(all, (x) => x / one);
})();

/** A stream of chance of its own: `next()` a step of the normal law, `even()` a number from 0 to 1. The same from the same seed. */
export function chanceOf(seed) {
  // sfc32: 128 bits of state, and passes the usual tests of chance. They stand in an array of whole numbers: in a variable a browser makes a new thing of each that is a large one, three times the time of a step.
  const state = Int32Array.of(seed, 0x9e3779b9, 0x243f6a88, 1);
  const draw = () => { const a = state[0], b = state[1], c = state[2], d = state[3], t = (((a + b) | 0) + d) | 0; state[3] = d + 1; state[0] = b ^ (b >>> 9); state[1] = c + (c << 3); state[2] = ((c << 21) | (c >>> 11)) + t; return t; };
  for (let k = 0; k < 15; k++) draw();
  return { next: () => NORMAL[draw() >>> 20], even: () => (draw() >>> 0) / 4294967296 };
}

/** How many walkers' first steps are taken in one piece (core/making.js), where walls are looked for the first time. */
const AT_ONCE = 400;
/** The most steps one call takes for one walker: with fewer, longer steps the law still holds, only walls are met more coarsely. */
const MOST_STEPS = 24;
/** The same of a large crowd while the eye is on its way from one stop to another: fewer of them go in a picture then, for it is to come quickly, and each by so much the longer a time. In a picture longer than a thirtieth of a second
 * up to twice as many, and never more: a long picture would else make the next one longer. */
const MOST_HURRIED = 16;
/** And in a room so small that its steps are shorter than elsewhere: after so many it is anywhere in there. */
const MOST_TIGHT = 4;

/**
 * Some walkers of one kind.
 *   places   their places at the start, as x, y, z after one another
 *   pace     D, in the caller's lengths squared a second
 *   turns    how fast they turn: the same for turning, in radians squared a second (0: they do not)
 *   reach    how long a step may be on an axis at most (its standard deviation): found by trying, as long as they still go as far as in fine steps between the walls there are
 *   tight    the same in the rooms whose names are `room.small` or more, narrower ones
 *   most     the most steps one call takes for one of them: where it asks for more, they are longer
 *   room     what they walk in: `at(x, y, z, k)` names the room of a place for walker k, 0 where it cannot be; `crosses(x, y, z, x2, y2, z2)`, where there is one, whether
 *            something thin lies between two places; `taken(k, x, y, z)`, where there is one, is told of each step taken; `among(far, way, many)`, where walkers turn one another back, how long their steps of `far` are for that, `way` being how far one alone goes while somebody looks on, `many` how many it takes at a time. `flat`: the heights of a floor and a lid that turn back as mirrors do (one may be infinitely far). `small`: from which name on its rooms are narrow. A walker stays in the room it began in. None: they walk free
 *   faces    which way each is turned at the start, as quaternions
 */
export class Walkers {
  constructor(places, { pace, turns = 0, reach = Infinity, tight = reach, most = MOST_STEPS, room = null, seed = 1, faces = null }) {
    Object.assign(this, { pace, turns, reach, tight, most, room, faces, count: places.length / 3, chance: chanceOf(seed) });
    this.home = Float64Array.from(places);
    this.at = Float64Array.from(places);
    this.own = null; // which room each is in, once it has been looked for (`settle`)
    this.watched = Infinity; // how much of their time goes by while somebody looks on
    this.only = null; // which of them go on now, where the rest are out of sight; null: all
    this.held = -1; // one that somebody follows and that goes by itself (`Alone`): the rest go on without it
    this.turn = turns ? Float64Array.from(faces ?? { length: 4 * this.count }, (own, k) => (faces ? own : k % 4 === 3 ? 1 : 0)) : null; // quaternions
  }

  /** Looks for the room each begins in, in pieces. Gives how many begin where nothing can be: there should be none, and such a one stands. */
  *settle() {
    const { room, at, count } = this, own = new Int32Array(count);
    let lost = 0;
    if (!room) own.fill(1);
    else for (let k = 0; k < count; k++) {
      if (!(own[k] = room.at(at[3 * k], at[3 * k + 1], at[3 * k + 2], k))) lost++;
      if (k % AT_ONCE === AT_ONCE - 1) yield;
    }
    this.own = own;
    return (this.lost = lost);
  }

  /** `dt` seconds of their time go by: for all of them, or for every `each`th from the `first` on. */
  step(dt, first = 0, each = 1, most = this.most) {
    const { at, own, room, pace, chance, only, held } = this, count = only ? only.length : this.count;
    if (!own || !(dt > 0)) return;
    const wide = 2 * pace * dt, many = Math.min(most, Math.max(1, Math.ceil(wide / this.reach ** 2))), bare = Math.sqrt(wide / many), long = room?.among ? room.among(bare, Math.sqrt(2 * pace * this.watched), many) : bare, told = Boolean(room?.taken), flat = room?.flat ?? null;
    const small = room?.small ?? Infinity, more = Math.max(many, Math.min(most, MOST_TIGHT, Math.ceil(wide / this.tight ** 2))), short = Math.sqrt(wide / more);
    for (let m = first; m < count; m += each) {
      const k = only ? only[m] : m, i = 3 * k;
      if (!own[k] || k === held) continue;
      const steps = own[k] < small ? many : more, far = own[k] < small ? long : short;
      for (let n = 0; n < steps; n++) {
        const x = at[i] + far * chance.next(), up = at[i + 1] + far * chance.next(), y = flat ? mirrored(up, flat[0], flat[1]) : up, z = at[i + 2] + far * chance.next();
        if (room && (room.at(x, y, z, k) !== own[k] || room.crosses?.(at[i], at[i + 1], at[i + 2], x, y, z))) continue;
        at[i] = x;
        at[i + 1] = y;
        at[i + 2] = z;
        if (told) room.taken(k, x, y, z);
      }
    }
    if (this.turn) this.spin(dt, first, each);
  }

  /**
   * Walks them once before anybody looks on, half of them and then a few alone, in pieces, and puts them back. A browser goes through such a loop slowly until it has met all that
   * comes in it, and anew at each thing it has not met yet: on the way in that made single pictures some tens of milliseconds longer.
   */
  *tried() {
    const once = this.reach ** 2 / (2 * this.pace), few = Int32Array.from({ length: Math.min(this.count, 256) }, (_, k) => k);
    for (const only of [null, few]) for (let part = 0; part < (only ? EIGHTHS : EIGHTHS / 2); part++) {
      this.only = only;
      this.step(once, part, EIGHTHS);
      if (this.count > LARGE) yield;
    }
    this.only = null;
    this.reset();
  }

  /** Their turning: each a small turn about an axis that chance gives, after the turns before it. */
  spin(dt, first = 0, each = 1) {
    const { turn, turns, chance, own, only } = this, count = only ? only.length : this.count, steps = Math.min(4, Math.max(1, Math.ceil((2 * turns * dt) / 0.16))), half = 0.5 * Math.sqrt((2 * turns * dt) / steps);
    for (let m = first; m < count; m += each) {
      const k = only ? only[m] : m, i = 4 * k;
      if (!own[k]) continue;
      for (let n = 0; n < steps; n++) {
        const a = half * chance.next(), b = half * chance.next(), c = half * chance.next(), x = turn[i], y = turn[i + 1], z = turn[i + 2], w = turn[i + 3];
        const X = x + a * w + b * z - c * y, Y = y + b * w + c * x - a * z, Z = z + c * w + a * y - b * x, W = w - a * x - b * y - c * z, one = 1 / Math.sqrt(X * X + Y * Y + Z * Z + W * W);
        turn[i] = X * one;
        turn[i + 1] = Y * one;
        turn[i + 2] = Z * one;
        turn[i + 3] = W * one;
      }
    }
  }

  /** Back to where they began: the places themselves, not a way back to them. */
  reset() {
    this.at.set(this.home);
    if (this.turn) for (let k = 0; k < this.turn.length; k++) this.turn[k] = this.faces ? this.faces[k] : k % 4 === 3 ? 1 : 0;
    if (this.room?.taken) for (let k = 0; k < this.count; k++) this.room.taken(k, this.at[3 * k], this.at[3 * k + 1], this.at[3 * k + 2]);
  }
}

const BACK = [0, 0];
/**
 * Walkers between upright walls, whose room is the same at every height from a floor to a lid (`between`, for each room its two heights). What they go up and down and what they go to their sides are then two
 * ways that know nothing of one another: the first is one step however long the time, its floor and lid mirrors; only the second is taken in short ones.
 * `room.across`: how wide the widest of its rooms is; a step longer than that would be in another one of the same name.
 */
export class UprightWalkers extends Walkers {
  step(dt, first = 0, each = 1, most = this.most) {
    const { at, own, room, pace, chance, count, held } = this;
    if (!own || !(dt > 0)) return;
    const all = Math.sqrt(2 * pace * dt), steps = Math.min(most, Math.max(1, Math.ceil((all / this.reach) ** 2))), far = all / Math.sqrt(steps), across = (room.across ?? Infinity) ** 2;
    for (let k = first; k < count; k += each) {
      const i = 3 * k, name = own[k];
      if (!name || k === held) continue;
      const [low, high] = room.between[name], up = mirrored(at[i + 1] + all * chance.next(), low, high);
      if (room.at(at[i], up, at[i + 2], k) === name) at[i + 1] = up;
      const y = at[i + 1];
      for (let n = 0; n < steps; n++) {
        let x = at[i] + far * chance.next(), z = at[i + 2] + far * chance.next();
        if ((x - at[i]) ** 2 + (z - at[i + 2]) ** 2 > across) continue;
        if (room.at(x, y, z, k) !== name) {
          if (!room.back?.(x, z, BACK)) continue;
          [x, z] = BACK;
          if (room.at(x, y, z, k) !== name) continue;
        }
        at[i] = x;
        at[i + 2] = z;
      }
    }
  }
}

/**
 * Walkers in a room so narrow that every step of theirs meets its walls: the cleft between two cells, which a step crosses many times over. Their places are told along
 * the cleft (`s`, closed on itself or not), and in its height and its width, and what a step takes beyond a wall comes back from it as from a mirror. For walls that far apart and that
 * flat this is the law itself at any length of step.
 *   places   s, height and width after one another
 *   spans    from where to where the height and the width go; and along it, `at(s)` names the stretch of the cleft a place is in, 0 where it cannot be
 */
export class LaneWalkers extends Walkers {
  constructor(places, { spans, stretch, ...more }) {
    super(places, { ...more, room: { at: (s) => stretch(s) } });
    this.spans = spans;
  }

  step(dt, first = 0, each = 1, most = MOST_STEPS) {
    const { at, own, room, pace, chance, count, held, spans: [low, side] } = this;
    if (!own || !(dt > 0)) return;
    const steps = Math.min(most, Math.max(1, Math.ceil((2 * pace * dt) / this.reach ** 2))), far = Math.sqrt((2 * pace * dt) / steps);
    for (let k = first, i = 3 * first; k < count; k += each, i += 3 * each) {
      if (!own[k] || k === held) continue;
      for (let n = 0; n < steps; n++) {
        const s = at[i] + far * chance.next();
        if (room.at(s) === own[k]) at[i] = s;
        at[i + 1] = mirrored(at[i + 1] + far * chance.next(), low[0], low[1]);
        at[i + 2] = mirrored(at[i + 2] + far * chance.next(), side[0], side[1]);
      }
    }
  }
}

/** The most steps one call takes for one that is followed: more than half a second of the page asks of any kind at the fastest speed there is (an ion's between cells drawn to scale, 18,000, some 10 ms); at 15 pictures a second it is 2,400. */
const MOST_ALONE = 20000;
/**
 * One walker by itself, which somebody follows for as long as they like. It goes on in every picture, wherever the eye is, and its steps are never made longer than they may be: time for which
 * there is no room in one picture is kept, and walked in the next. `time` is what it has walked, and nothing else is to be told of it.
 * Its room may have `mirror(at, to)`, which turns back what would go into a wall as a mirror does (`to` is set right; false: it cannot be), so that a narrow place costs it nothing of its way; and `left(at)`, whether it
 * has come to where the picture of that room ends: there its way ends, and it is not turned back as one of a crowd is, for which another would come in.
 */
export class Alone extends Walkers {
  constructor(place, { room = null, ...more }) {
    super(place, { ...more, room, most: MOST_ALONE });
    this.own = Int32Array.of(room ? room.at(...this.at, 0) || 1 : 1);
    Object.assign(this, { time: 0, owed: 0, gone: false, to: [0, 0, 0] });
  }

  step(dt) {
    if (this.gone || !(dt > 0)) return;
    const { pace, reach, most } = this, all = (this.owed += dt), now = Math.min(all, (most * reach ** 2) / (2 * pace));
    this.owed = all - now;
    this.time += now;
    if (this.room?.mirror) this.along(now);
    else super.step(now);
    if (this.room?.left?.(this.at)) this.gone = true;
  }

  along(dt) {
    const { at, to, room, pace, chance } = this, steps = Math.max(1, Math.ceil((2 * pace * dt) / this.reach ** 2)), far = Math.sqrt((2 * pace * dt) / steps);
    for (let n = 0; n < steps; n++) {
      for (let d = 0; d < 3; d++) to[d] = at[d] + far * chance.next();
      if (room.mirror(at, to)) at.set(to);
    }
  }
}

/**
 * The way one thing has gone: places, each with its own time (`when`), no more than `most` of them however long it goes on. When there is no room for another, one is left out: that whose neighbours are
 * the nearest in time for its age, so that what is long past is told more coarsely than what was just now, and evenly. The first place and the last stay.
 */
export class Trail {
  constructor(most = 1024) {
    Object.assign(this, { most, count: 0, at: new Float64Array(3 * most), when: new Float64Array(most) });
  }

  add([x, y, z], when) {
    if (this.count === this.most) this.thin(when);
    this.at[3 * this.count] = x;
    this.at[3 * this.count + 1] = y;
    this.at[3 * this.count + 2] = z;
    this.when[this.count++] = when;
  }

  thin(now) {
    const { at, when, count } = this;
    let least = Infinity, out = 1;
    for (let k = 1; k < count - 1; k++) {
      const share = (when[k + 1] - when[k - 1]) / (now - when[k] || 1e-30);
      if (share < least) (least = share), (out = k);
    }
    at.copyWithin(3 * out, 3 * out + 3, 3 * count);
    when.copyWithin(out, out + 1, count);
    this.count--;
  }
}

/** A place between two mirrors. */
export function mirrored(x, from, to) {
  if (x >= from && x <= to) return x;
  const wide = to - from;
  if (!(wide > 0)) return from;
  if (wide === Infinity) return 2 * (x > to ? to : from) - x;
  const off = (((x - from) % (2 * wide)) + 2 * wide) % (2 * wide);
  return from + (off > wide ? 2 * wide - off : off);
}

/**
 * The places as a slow eye sees them, or a camera whose shutter stands open for `opens` seconds of the page's: the mean of where each was, the last moments counting most. Over
 * longer times it goes the way the walker itself goes, only a moment behind; within that moment what trembles too fast to be followed is smoothed.
 */
export function seen(shown, at, real, opens) {
  const much = opens > 0 ? 1 - Math.exp(-real / opens) : 1;
  for (let k = 0; k < shown.length; k++) shown[k] += (at[k] - shown[k]) * much;
}

/** The same of how they are turned: each some of the way from how it is shown to how it is. */
function seenTurned(shown, turn, much) {
  for (let i = 0; i < turn.length; i += 4) {
    const sign = shown[i] * turn[i] + shown[i + 1] * turn[i + 1] + shown[i + 2] * turn[i + 2] + shown[i + 3] * turn[i + 3] < 0 ? -much : much;
    let square = 0;
    for (let d = i; d < i + 4; d++) (shown[d] += sign * turn[d] - much * shown[d]), (square += shown[d] ** 2);
    for (let d = i, one = 1 / Math.sqrt(square || 1); d < i + 4; d++) shown[d] *= one;
  }
}

/**
 * What is shown lies between where a thing was and where it is, and that may be a wall it went round: at the fast speeds so far that one sees it. Such a one is shown at the side of a cell where the room knows it
 * (`room.back`), and else nearer to where it is. `left`: how much of its way behind will be left when it is seen.
 */
export function clearOf(shown, at, k, name, room, left = 1) {
  const i = 3 * k, x = at[i], y = at[i + 1], z = at[i + 2], a = shown[i] - x, b = shown[i + 1] - y, c = shown[i + 2] - z;
  let off = left;
  if (room.at(x + off * a, y + off * b, z + off * c, k) === name) return;
  if (room.back) {
    if (room.back(x + off * a, z + off * c, BACK, 1.01) && room.at(BACK[0], y + off * b, BACK[1], k) === name) {
      [shown[i], shown[i + 2]] = BACK;
      shown[i + 1] = y + off * b;
      return;
    }
    off = 0.7; // round what else is in its way it goes in a few pictures: large as an ion between the cells is drawn, one would see it leap
  } else for (off = 0.5; off > 0 && room.at(x + off * a, y + off * b, z + off * c, k) !== name; ) off = off > 0.2 ? off / 2 : 0;
  (shown[i] = x + off * a), (shown[i + 1] = y + off * b), (shown[i + 2] = z + off * c);
}

/**
 * Walkers that pass a gate: water and ions at a pore through the membrane. Along the way through it their law is the plain one; to its sides they have what room there is at each
 * place (`width(way)`), and in the pore next to none, so that they pass in single file. As many are drawn in the pore as on as long a way outside: a pore draws in what passes it.
 *   places   how far along the way, and where to its sides, each from -1 to 1 of the room there
 *   ends     from where to where the way goes; its ends are open (one leaves, one comes in)
 *   alone    it is one that is followed: at an end it has left, and none comes in for it
 */
export class GateWalkers extends Walkers {
  constructor(places, { ends, width, alone = false, ...more }) {
    super(places, { ...more, room: { at: () => 1 } });
    Object.assign(this, { ends, width, alone, gone: false, time: 0 });
  }

  step(dt, first = 0, each = 1, most = MOST_STEPS) {
    const { at, own, pace, chance, count, held, alone, ends: [from, to], width } = this;
    if (!own || !(dt > 0) || this.gone) return;
    const steps = Math.min(most, Math.max(1, Math.ceil((2 * pace * dt) / this.reach ** 2))), far = Math.sqrt((2 * pace * dt) / steps);
    for (let i = 3 * first; i < 3 * count; i += 3 * each) for (let n = 0; n < steps && i !== 3 * held; n++) {
      const way = at[i] + far * chance.next();
      if (alone && (this.time += dt / steps) && (way < from || way > to)) return void ((at[i] = way < from ? from : to), (this.gone = true));
      const wide = width((at[i] = mirrored(way, from, to)));
      at[i + 1] = mirrored(at[i + 1] + (far / wide) * chance.next(), -1, 1);
      at[i + 2] = mirrored(at[i + 2] + (far / wide) * chance.next(), -1, 1);
    }
  }
}

// ------------------------------------------------------------ a crowd, as it is drawn

/** So many seconds of the page somebody is taken to look on. */
export const WATCHED = 20;
/** From how many walkers on a crowd goes on a part at a time, and in how many parts. */
const LARGE = 1000, EIGHTHS = 8;
/** Out of sight each of them goes once in so many pictures. */
const SELDOM = 60;
/** Under a shutter as long as this or longer, in seconds, what is shown keeps out of the walls by itself. */
export const LONG = 0.2;

/** Walkers and the drawn things they carry: dots, copies of a shape (or of two that go together), or shapes of their own. */
export class Crowd {
  constructor(walkers) {
    this.walkers = walkers;
    this.waits = 0; // time of the cell that has gone by and is still to be walked
    this.pages = 0; // and that of the page, at the faster speeds
    this.turn = 0; // which part goes next, of a large crowd, and the time each is owed
    this.owed = new Array(EIGHTHS).fill(0);
    this.shown = Float64Array.from(walkers.home);
    this.turned = walkers.turn; // and how they are turned as it is shown
    this.wrote = false; // whether it was drawn anew since it was asked last (one that goes by itself, `Alone`)
  }

  /** Where one of them is seen, in the cell's frame. Where they walk in a frame of their own, `place` leads from it. */
  spot(k, into = [0, 0, 0], from = this.shown) {
    const i = 3 * k;
    if (this.place) this.place(from[i], from[i + 1], from[i + 2], into, 0);
    else (into[0] = from[i]), (into[1] = from[i + 1]), (into[2] = from[i + 2]);
    return into;
  }

  /** How large one of them is drawn, half across, in micrometres; nothing: it is a dot. */
  half() {
    return 0;
  }

  /** Whether one of them is drawn in the picture as it is. */
  drawn() {
    return true;
  }

  /** The things of the scene it is drawn with. */
  get things() {
    return this.objects ?? [this.object];
  }

  /** One that went by itself is among them again (`Alone`): where it is, if their room has a place for it there, else at its own first place, or another's. `own`: the same place in the frame they walk in, or null where that has none. */
  rejoin(k, own) {
    const { walkers } = this, { room, at, home, count } = walkers;
    walkers.held = -1;
    let place = own, there = own ? (room ? room.at(...own, k) : 1) : 0;
    for (let n = 0; !there && n < Math.min(count, 60); n++) there = room.at(...(place = home.subarray(3 * ((k + n) % count), 3 * ((k + n) % count) + 3)), k);
    if (!there) return;
    at.set(place, 3 * k);
    this.shown.set(place, 3 * k);
    walkers.own[k] = there;
    room?.taken?.(k, ...place);
  }

  /** `dt` seconds go by in the cell, `real` on the page. What would go less than `least` (a part of the page's pixel) in that time waits until it has more to go: its time is kept. */
  step(dt, real, shutter, least, hurried = false, few = 2) {
    const { walkers } = this, all = (this.waits += dt), quick = shutter < LONG, page = quick ? (this.pages += real) : real, much = shutter > 0 ? 1 - Math.exp(-page / shutter) : 1;
    // At the faster speeds it is what is shown that has to go so far: smoothed, it goes less than they do.
    if (2 * walkers.pace * all * (quick ? much / (2 - much) : 1) < least * least && 2 * walkers.turns * all < 1e-3) return;
    if (real > 0) walkers.watched = (WATCHED * dt) / real;
    if (walkers.count > LARGE) {
      // A large crowd goes on a part at a time, each by the time that has gone by since it went last, and each at least once in the time over which what is shown is smoothed: `few` parts in a short
      // picture, all in a long one. While the eye is on its way (`hurried`) so few in any: a long picture would else make the next one longer.
      const now = hurried ? few : shutter > 0 ? Math.min(EIGHTHS, Math.max(few, Math.ceil((EIGHTHS * page) / shutter))) : EIGHTHS;
      const most = hurried ? Math.round(MOST_HURRIED * Math.min(2, Math.max(1, 30 * page))) : walkers.most;
      for (let part = 0; part < EIGHTHS; part++) this.owed[part] += all;
      for (let n = 0; n < now; n++, this.turn = (this.turn + 1) % EIGHTHS) {
        walkers.step(this.owed[this.turn], this.turn, EIGHTHS, most);
        this.owed[this.turn] = 0;
        if (quick) this.keep(this.turn, EIGHTHS, (EIGHTHS * page) / now / shutter);
      }
      if (walkers.only) this.away(all);
    } else walkers.step(all);
    this.waits = this.pages = 0;
    if (!quick && all > 1.5 * dt) this.shown.set(walkers.at); // slower than any shutter
    else seen(this.shown, walkers.at, page, shutter);
    // At the faster speeds it would be turned another way in every picture.
    if (!walkers.turn || !quick) this.turned = walkers.turn;
    else seenTurned(this.turned === walkers.turn ? (this.turned = walkers.turn.slice()) : this.turned, walkers.turn, much);
    if (walkers.count <= LARGE && shutter < LONG) this.keep(0, 1, 0);
    this.write();
    this.wrote = true;
  }

  /** Those out of sight, which are not in the list of who goes on (`only`) but stand after them in the array it is a part of: a few in each picture, each by all the time that has gone by since it went last. */
  away(dt) {
    const { walkers, shown } = this, { only, sight } = walkers, part = (this.next = ((this.next ?? -1) + 1) % SELDOM), owed = (this.gone ??= new Float64Array(SELDOM)), rest = sight?.subarray(only.length);
    for (let n = 0; n < SELDOM; n++) owed[n] += dt;
    if (!rest?.length) return;
    walkers.only = rest;
    walkers.step(owed[part], part, SELDOM);
    walkers.only = only;
    owed[part] = 0;
    for (let m = part; m < rest.length; m += SELDOM) for (let i = 3 * rest[m], end = i + 3; i < end; i++) shown[i] = walkers.at[i];
  }

  /** What is shown of it keeps out of the walls (`clearOf`). Of a large crowd each is looked at when it has gone on, for where it will be shown two thirds of the way to its next turn (`ahead`: that turn, in shutters). */
  keep(first, each, ahead) {
    const { shown, walkers: { at, own, room, count, only } } = this, many = only ? only.length : count, left = Math.exp(-ahead / 1.5);
    if (!room) return;
    for (let m = first; m < many; m += each) {
      const k = only ? only[m] : m;
      if (own[k]) clearOf(shown, at, k, own[k], room, left);
    }
  }

  home() {
    this.walkers.reset();
    this.waits = this.pages = 0;
    this.owed.fill(0);
    this.turn = 0;
    this.shown.set(this.walkers.home);
    this.turned = this.walkers.turn;
  }
}
