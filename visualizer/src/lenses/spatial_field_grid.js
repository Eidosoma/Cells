// A field given on a grid, drawn in the spatial replay's view (revision 2.0, step 6; docs/spatial_replay_v2/FIELDS.md,
// "An epoch given on a grid", "How the view would draw it" and "What the view must never draw"; VIEWER_AND_PACKAGER.md,
// section 14). The rule's drawings (spatial_field.js: FieldSlice, FieldLevel) take a grid's values from here, and a grid
// alone is drawn as a see-through volume (FieldVolume, there).
//
//   GridSource   one arm's grid at the playhead: which epoch, which level of the packager's (by the picture's size on the
//                screen and the reader's budget), which box of cells, which saved rows and the weight between them, by
//                the track's own policy (the reader's RunView.fieldRows); each saved row held on the graphics card as a 3D
//                texture of 32-bit values, written once by the reader into the texture's own array (RunView.fieldRow, no
//                64-bit box made) where its bricks are held, and kept while play moves between the same two saved times
//                (only the weight changes), each row under its own key, so that a new pair of saved times reads only the
//                row the card lacks. What a time needs is asked of the reader (fieldNeeds, prepareField: one read in
//                flight, cancelled by its signal when a newer want comes, which is read once it has stopped), and the
//                rows the playhead comes to next are read beside it (RowsAhead, spatial_field_ahead.js); nothing
//                waits for it: the bodies are placed at every frame (VIEWER_AND_PACKAGER.md, section 18.9). A texture
//                carries the key of what it holds; a key that is not the playhead's own is never drawn as the
//                playhead's: until the playhead's rows are held, the picture drawn last stands, said with the time it is
//                of (`stale`, `heldAt`), or, where none of this epoch was drawn, the look of loading. Nor is a saved row
//                its run's whole check has not held (spatial_checks.js, `held`) ever drawn: the newest saved row at or
//                before the playhead that the check holds is drawn there, as saved, said with the time it was saved at
//                and "being checked" (`behind`, VIEWER_AND_PACKAGER.md, section 19.12), the look of loading only where the
//                check holds none, and nothing of the playhead's row is read for the card until it is held; a run the
//                check refused draws nothing of its field.
//   GRID_COMMON  the shader's one rule for a value at a place (spGrid): a cell's own value in the cell, nothing blended;
//                a `sample_only` node's value in the region nearest it, nothing blended (the legend says it is known at
//                its node only); `linear` nodes blended in the cell between eight nodes; and between two saved times the
//                two rows blended by the weight. No value (the look of no value) where the grid gives none at either
//                row, outside the grid, or where `present` or the mask is 0. It reads each cell by its index. The volume's
//                march alone may let the graphics card's own filter do the blending (spGridMarch: one read for eight),
//                where GridSource.cardBlends finds it exact but for the filter's rounding of the weights: a card that
//                filters 32-bit values, a grid drawn blended, and a value in every cell of the rows drawn.
//   march        the level surface's march along the line of sight to the first crossing, on the card (LEVEL_MARCH) and
//                on the processor for a probe (marchLevel), by one rule: across cell faces for cells and `sample_only`
//                nodes, smooth through `linear` nodes only.
//
// Nothing is made at a frame and nothing for a cell: a row's values go to the card once, as the reader writes them, in 32
// bits; a frame between the same two saved times changes one number.

import * as T from "../three.js";
import { RowsAhead } from "./spatial_field_ahead.js";
import { number } from "./spatial_words.js";

/** No value, on the card: a 32-bit number no field's value is (a value is finite, and this is past -1e38). */
export const NONE = -3.0e38;
/** The reader's budget for a field shown, in bytes (contract.js: grid_limits.held). */
export const BUDGET = 256 * 1024 * 1024;
/**
 * The ways a grid's values lie between its places, for the shader: a cell's, a `sample_only` node's, a `linear` node's;
 * and a grid of cells drawn smoothly between the cells' middles, the picture's own (section 19.11).
 */
export const MODES = Object.freeze({ cell: 0, nearest: 1, linear: 2, smooth: 3 });

/** A grid's mode: cells, nodes known at the node only, or nodes blended between. */
export const modeOf = (grid) => (grid.values_at === "cell" ? MODES.cell : grid.between === "linear" ? MODES.linear : MODES.nearest);

/**
 * Where a grid's values stand, in its own steps from its low corner: a grid of cells at its cells' middles, half a step
 * in; one of nodes at its nodes. The one rule for a value's place (an exchange's mark, Eaten's sums on the graphics card
 * and on the processor: VIEWER_AND_PACKAGER.md, section 20.11).
 */
export const valueOffset = (grid) => (grid?.values_at === "cell" ? 0.5 : 0);

/** The box a grid covers in its field's frame: a grid of cells to the far face of its last cell; one of nodes to its last node. */
export function gridBox(grid) {
  const reach = grid.values_at === "cell" ? grid.shape : grid.shape.map((n) => n - 1);
  return { low: [...grid.low], high: grid.low.map((value, a) => value + reach[a] * grid.spacing[a]) };
}

/** The values along each axis at a level of factor `factor` (each axis's number divided by the factor, rounded up). */
export const levelCells = (grid, factor) => grid.shape.map((n) => Math.ceil(n / factor));

/** A whole number's ordinal in words' figures: 2nd, 4th, 8th. */
export const ordinal = (n) => `${n}${n % 100 >= 11 && n % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] ?? "th"}`;

/** A level in words: level 0 as saved; a coarser one as the packager's, by what its values are. */
export function levelWords(grid, factor) {
  if (factor === 1) return "level 0, the values as saved";
  return grid.values_at === "cell" ? `the packager's level of factor ${factor}: each value the mean of the saved values of ${factor} by ${factor} by ${factor} cells, never the recording` : `the packager's level of factor ${factor}: every ${ordinal(factor)} saved node, never the recording between them`;
}

/**
 * The shader's one rule for a field's value at a place (in the guest's frame about its base, `vSpField`'s), from the two
 * saved rows' textures and the weight between them. `spGrid(p, ok)` gives the value, `ok` false where there is none.
 */
export const GRID_COMMON = `
uniform highp sampler3D uSpGridA;
uniform highp sampler3D uSpGridB;
uniform vec3 uSpGridLow;
uniform vec3 uSpGridStep;
uniform ivec3 uSpGridSize;
uniform ivec3 uSpGridFrom;
uniform int uSpGridMode;
uniform float uSpGridU;
uniform int uSpGridTwo;
uniform int uSpGridCard;
float spGridAt(ivec3 c, out bool ok) {
  ivec3 k = c - uSpGridFrom;
  if (any(lessThan(k, ivec3(0))) || any(greaterThanEqual(k, uSpGridSize))) { ok = false; return 0.0; }
  float a = texelFetch(uSpGridA, k, 0).r;
  if (a < -1.0e38) { ok = false; return 0.0; }
  if (uSpGridTwo == 0) { ok = true; return a; }
  float b = texelFetch(uSpGridB, k, 0).r;
  if (b < -1.0e38) { ok = false; return 0.0; }
  ok = true;
  return mix(a, b, uSpGridU);
}
// Cells drawn smoothly between their middles (the picture's own): the cell a place is in gives whether it has a value;
// its value is blended from the eight cells' middles about it, held at the box's edge; where one of them has none, the
// cell's own value. Every value lies between the cells' own, never past them.
float spGridSmooth(vec3 g, out bool ok) {
  float own = spGridAt(ivec3(floor(g)), ok);
  if (!ok) return 0.0;
  ivec3 last = uSpGridFrom + uSpGridSize - 1;
  vec3 m = g - 0.5;
  ivec3 i0 = clamp(ivec3(floor(m)), uSpGridFrom, max(uSpGridFrom, last - 1));
  vec3 f = clamp(m - vec3(i0), 0.0, 1.0);
  float v = 0.0;
  for (int n = 0; n < 8; n++) {
    ivec3 o = ivec3(n & 1, (n >> 1) & 1, (n >> 2) & 1);
    vec3 w = mix(vec3(1.0) - f, f, vec3(o));
    bool one;
    float value = spGridAt(min(i0 + o, last), one);
    if (!one) return own;
    v += w.x * w.y * w.z * value;
  }
  return v;
}
float spGrid(vec3 p, out bool ok) {
  vec3 g = (p - uSpGridLow) / uSpGridStep;
  if (uSpGridMode == 3) return spGridSmooth(g, ok);
  if (uSpGridMode == 0) return spGridAt(ivec3(floor(g)), ok);
  if (uSpGridMode == 1) return spGridAt(ivec3(floor(g + 0.5)), ok);
  ivec3 last = uSpGridFrom + uSpGridSize - 1;
  ivec3 i0 = clamp(ivec3(floor(g)), uSpGridFrom, max(uSpGridFrom, last - 1));
  vec3 f = clamp(g - vec3(i0), 0.0, 1.0);
  if (any(lessThan(g, vec3(uSpGridFrom) - 1.0e-4)) || any(greaterThan(g, vec3(last) + 1.0e-4))) { ok = false; return 0.0; }
  float v = 0.0;
  for (int n = 0; n < 8; n++) {
    ivec3 o = ivec3(n & 1, (n >> 1) & 1, (n >> 2) & 1);
    ivec3 c = min(i0 + o, last);
    vec3 w = mix(vec3(1.0) - f, f, vec3(o));
    float weight = w.x * w.y * w.z;
    bool one;
    float value = spGridAt(c, one);
    if (!one) { ok = false; return 0.0; }
    v += weight * value;
  }
  ok = true;
  return v;
}
// The value at a place of the march (VOLUME_FRAGMENT): spGrid's, or, where the card may blend (uSpGridCard,
// GridSource.cardBlends), the same blend by the card's own filter, one read of each row for eight. Whether a place has a
// value is found as spGrid finds it, by the cell the place is in, never by the texture's own 0 to 1: a ray's first step
// often lies on the box's face itself, where the two round apart, and a step more or less is seen in the picture. A
// value stands at the middle of its place in the texture: a cell's where the cell's middle is, a node's half a place in.
float spGridMarch(vec3 p, out bool ok) {
  if (uSpGridCard == 0) return spGrid(p, ok);
  vec3 g = (p - uSpGridLow) / uSpGridStep;
  if (uSpGridMode == 2) {
    ivec3 last = uSpGridFrom + uSpGridSize - 1;
    ok = !(any(lessThan(g, vec3(uSpGridFrom) - 1.0e-4)) || any(greaterThan(g, vec3(last) + 1.0e-4)));
    g += 0.5;
  } else {
    ivec3 k = ivec3(floor(g)) - uSpGridFrom;
    ok = !(any(lessThan(k, ivec3(0))) || any(greaterThanEqual(k, uSpGridSize)));
  }
  if (!ok) return 0.0;
  vec3 at = (g - vec3(uSpGridFrom)) / vec3(uSpGridSize);
  float a = textureLod(uSpGridA, at, 0.0).r;
  return uSpGridTwo == 0 ? a : mix(a, textureLod(uSpGridB, at, 0.0).r, uSpGridU);
}`;

/**
 * One arm's grid at the playhead (the module's head). `guest` is the arm's FieldGuest: its run, field and base.
 */
export class GridSource {
  constructor(guest) {
    this.guest = guest;
    this.run = guest.run;
    this.field = guest.field;
    // The field's levels as the reader gives them ([{ level, factor, shape }], the shape along x, y and z); none where the
    // run has no readable samples of it.
    this.levelList = this.run.fieldLevels?.(this.field.field_id) ?? [];
    this.readable = this.levelList.length > 0;
    this.textures = [null, null]; // two saved rows on the card, each { texture, data, rowKey, size, low }: either may be the earlier
    this.slotA = 0; // the texture of the earlier saved row drawn (or the one row), and of the later
    this.slotB = 0;
    this.key = null; // what the textures hold: epoch, level, box, member and rows
    this.reading = null; // the one read in flight: { key, promise, stop } (stop: its AbortController)
    this.after = null; // the want that came while a read was in flight, read once that one has stopped
    this.ahead = new RowsAhead(this); // the rows the playhead comes to next, read beside it (spatial_field_ahead.js)
    this.factor = 1; // the level drawn, by its factor
    this.asked = null; // the visitor's level (a factor), or null: chosen by size and budget
    this.pixels = 0; // the picture's pixels to one of the run's units, as the scene last said (fit)
    this.whole = false; // whether the drawings need the whole box (a volume, a level surface, a turned slice), or a slab
    this.slab = null; // the slice's slab: its axis and the place it crosses it, in the field's frame
    this.member = 0; // the member drawn, for a field that lists members
    this.smooth = true; // a grid of cells drawn smoothly between the cells' middles (the picture's own), else each cell its own value
    this.over = null; // where the reader's budget made the level coarser: { factor, bytes, budget } of the level asked
    this.budget = BUDGET; // the reader's budget for this field, in bytes (a check may lower it)
    this.lastRead = null; // the last read's want and answer: { key, result }
    this.kept = { key: null, names: [] }; // the resources the drawn want needs, found once for each want
    this.uniforms = {
      uSpGridA: { value: null },
      uSpGridB: { value: null },
      uSpGridLow: { value: new T.Vector3() },
      uSpGridStep: { value: new T.Vector3(1, 1, 1) },
      uSpGridSize: { value: new T.Vector3(1, 1, 1) },
      uSpGridFrom: { value: new T.Vector3() },
      uSpGridMode: { value: 0 },
      uSpGridU: { value: 0 },
      uSpGridTwo: { value: 0 },
      uSpGridCard: { value: 0 }, // 1: the volume's march lets the card blend (cardBlends)
    };
    this.asked32 = null; // the renderer's extensions the card was last asked by (meet); null: no renderer met yet
    this.filters32 = false; // whether that card filters 32-bit values itself
    this.unmasked = new Map(); // a level of a segment -> whether its rows have no mask at all, so a value in every cell
    this.empty = blank3D();
    this.uniforms.uSpGridA.value = this.uniforms.uSpGridB.value = this.empty;
    this.levels = Math.max(1, this.levelList.length);
    this.state = { status: "none" }; // what the picture shows now: { status: "drawn" | "loading" | "none", why, ... }
  }

  /** The shader's way between a grid's places: a grid of cells drawn smoothly between their middles where `smooth` (the view's own), else as the grid says. */
  modeFor(grid) {
    return grid.values_at === "cell" && this.smooth ? MODES.smooth : modeOf(grid);
  }

  /**
   * The renderer a box of the grid is about to be drawn by (spatial_field.js, MarchedBox): whether its card filters 32-bit
   * values itself (OES_texture_float_linear), asked once for each renderer, and again after a lost context is restored
   * (three.js then gives the renderer new extensions). The rows' textures and the shader's way change here together, before
   * the draw that asks. Until a renderer is met, the shader blends by hand.
   */
  meet(renderer) {
    const extensions = renderer?.extensions ?? null;
    if (extensions === this.asked32) return;
    this.asked32 = extensions;
    this.filters32 = extensions?.has?.("OES_texture_float_linear") === true;
    for (const held of this.textures) if (held) this.filterOf(held.texture);
    this.uniforms.uSpGridCard.value = this.cardBlends() ? 1 : 0;
  }

  /** A row's texture given the filter its card can do; every read but the march's is by a cell's index, whatever the filter. */
  filterOf(texture) {
    const filter = this.filters32 ? T.LinearFilter : T.NearestFilter;
    if (texture.magFilter === filter) return;
    texture.minFilter = texture.magFilter = filter;
    if (texture.version > 0) texture.needsUpdate = true; // on the card already: a filter is given with its values
  }

  /**
   * Whether the volume's march lets the card blend (spGridMarch), or blends by hand as every other drawing does: only on a
   * card that filters 32-bit values, only in a way that blends (`linear` nodes, cells drawn smoothly), and only where every
   * cell of the rows drawn has a value, since the filter would lend a missing value's stand-in to its neighbours.
   */
  cardBlends() {
    const u = this.uniforms, mode = u.uSpGridMode.value;
    if (!this.filters32 || (mode !== MODES.linear && mode !== MODES.smooth)) return false;
    return Boolean(this.textures[this.slotA]?.whole && (!u.uSpGridTwo.value || this.textures[this.slotB]?.whole));
  }

  /** The way between the grid's places as chosen now (modeFor), and with it whether the card may blend in the march. */
  setWay(grid) {
    this.uniforms.uSpGridMode.value = this.modeFor(grid);
    this.uniforms.uSpGridCard.value = this.cardBlends() ? 1 : 0;
  }

  /** The factor of each level, finest first (the reader's `fieldLevels`). */
  get factors() {
    return this.levelList.length ? this.levelList.map((level) => level.factor) : [1];
  }

  /**
   * The level to read at a picture of `pixels` to the run's unit: the visitor's where asked, else the finest whose values
   * along the grid's longest side are not more than twice the pixels the grid spans (a finer level shows nothing more),
   * then coarser while what it needs is over the reader's budget (`over`, said).
   */
  levelFor(grid, epoch, time, side) {
    // Found again only where the epoch, the picture's size, the visitor's level or the box asked changed: not at a frame.
    const last = (this.levelAsked ??= { epoch: null, pixels: NaN, asked: null, whole: null, slab: null });
    if (last.epoch === epoch && last.pixels === this.pixels && last.asked === this.asked && last.whole === this.whole && last.slab === this.slab) return this.levelNow;
    Object.assign(last, { epoch, pixels: this.pixels, asked: this.asked, whole: this.whole, slab: this.slab });
    this.levelNow = this.levelFound(grid, epoch, time, side);
    return this.levelNow;
  }

  levelFound(grid, epoch, time, side) {
    const box = gridBox(grid), span = Math.max(...box.high.map((h, a) => h - box.low[a])) * (this.pixels || 1);
    const factors = this.factors;
    let k = this.asked ? Math.max(0, factors.indexOf(this.asked)) : 0;
    if (!this.asked) while (k < factors.length - 1 && Math.max(...levelCells(grid, factors[k])) > 2 * Math.max(span, 1)) k += 1;
    this.over = null;
    for (; k < factors.length; k += 1) {
      const need = this.run.fieldNeeds(this.field.field_id, time, { side, level: k, box: this.boxAt(grid, factors[k]) });
      if (need.status !== "grid") break;
      const total = need.total; // the bytes of every resource it needs, held or not (the reader's count)
      if (total <= this.budget) break;
      this.over ??= { factor: factors[k], bytes: total, budget: this.budget };
    }
    return Math.min(k, factors.length - 1);
  }

  /** The box of cells (or nodes) the drawings need at a level: the whole grid, or the slice's slab where only a square slice is drawn. */
  boxAt(grid, factor) {
    const cells = levelCells(grid, factor);
    if (this.whole || !this.slab) return null;
    const { axis, at } = this.slab, step = grid.spacing[axis] * factor, g = (at - grid.low[axis]) / step;
    const low = [0, 0, 0], high = [...cells];
    const first = grid.values_at === "cell" ? Math.floor(g) : modeOf(grid) === MODES.nearest ? Math.floor(g + 0.5) : Math.floor(g);
    low[axis] = Math.max(0, Math.min(cells[axis] - 1, first));
    high[axis] = Math.min(cells[axis], low[axis] + (modeOf(grid) === MODES.linear ? 2 : 1));
    return { low, high };
  }

  /**
   * What the playhead wants at a time, on a side: the epoch on a grid, its level, its box and the saved rows by the track's
   * policy; or why nothing is drawn. Nothing is read: the reader finds the rows from the stream's times alone
   * (`fieldRows`). Returns { status, key, ... }: "grid" (rows to draw), "none" (no value, and why), "times" (the stream's
   * times are being read).
   */
  want(epoch, time, side) {
    if (!epoch?.grid || !this.readable) return { status: "none", why: epoch?.grid ? "its samples cannot be read" : "rule" };
    const grid = epoch.grid, found = this.run.fieldRows(this.field.field_id, time, side);
    if (found.status === "loading") return { status: "times", epoch, member: this.member, time, side, needs: new Set(found.resources ?? []) };
    if (found.status !== "grid") {
      // A field kept at its saved samples only stays on the screen between them with the time it was saved at.
      if (found.why === "between_samples" && Number.isFinite(found.sampleTime)) return this.wantAt(epoch, found.sampleTime, "at", { shownAs: found.sampleTime });
      return { status: "none", why: found.why, reason: found.reason, sampleTime: found.sampleTime, nextTime: found.nextTime };
    }
    if (found.epoch_id !== epoch.epoch_id) return { status: "none", why: "unsaved", reason: "No saved sample of the field holds this time." };
    const level = this.levelFor(grid, epoch, time, side), factor = this.factors[level];
    // The same rows at the same level, box and member as the last want: that want, its weight and time moved on (no key made).
    const last = this.lastWant, r0 = found.rows[0], r1 = found.rows.length > 1 ? found.rows[1] : -1;
    if (last && last.epoch === epoch && last.level === level && last.member === this.member && last.segment === found.segment && last.r0 === r0 && last.r1 === r1 && last.whole === this.whole && last.slab === this.slab) {
      last.u = found.u ?? 0;
      last.time = time;
      last.side = side;
      last.how = found.how;
      last.shownAs = undefined;
      return last;
    }
    const box = this.boxAt(grid, factor), rows = `${epoch.epoch_id}|${factor}|${JSON.stringify(box)}|${this.member}|${found.segment}`;
    this.lastWant = { status: "grid", epoch, grid, level, factor, box, how: found.how, u: found.u ?? 0, sampleTime: found.sampleTime, nextTime: found.nextTime, time, side, member: this.member, segment: found.segment, r0, r1, whole: this.whole, slab: this.slab, shownAs: undefined, rows, key: `${rows}#${r0},${r1}` };
    return this.lastWant;
  }

  /** What a saved time wants, shown at another (`shownAs`): a `sample_only` field kept on the screen between its saved times. */
  wantAt(epoch, time, side, more) {
    const found = this.want(epoch, time, side);
    if (found.status === "grid") Object.assign(found, more, { how: "saved" });
    return found;
  }

  /** Whether what `wanted` needs is held by the reader now (its bricks, the times' rows): the lens waits until it is. */
  held(wanted) {
    if (wanted.status === "times") return false;
    if (wanted.status !== "grid" || wanted.key === this.key) return true;
    // Read and refused (over the budget, failed): nothing more is waited for; the picture says why (draw). A read cancelled
    // by a newer want is no refusal, and is never kept as the last read (request).
    if (this.lastRead?.key === wanted.key && this.lastRead.result?.status !== "read") return true;
    const need = this.run.fieldNeeds(this.field.field_id, wanted.time, { side: wanted.side, level: wanted.level, box: wanted.box });
    return need.status === "grid" ? need.bytes === 0 : need.status !== "loading";
  }

  /** The names of the resources the textures' rows need, for the lens to keep. */
  keeps(wanted, into) {
    if (wanted?.status !== "grid") return;
    // Found once for each want: a frame that plays between the same two saved times asks nothing of the reader.
    if (this.kept.key !== wanted.key) {
      const need = this.run.fieldNeeds(this.field.field_id, wanted.time, { side: wanted.side, level: wanted.level, box: wanted.box });
      this.kept = { key: wanted.key, names: need.status === "grid" ? need.resources : [] };
    }
    for (const name of this.kept.names) into.add(name);
  }

  /**
   * Ask the reader for what `wanted` needs (prepareField, within the budget): one read at a time. A want that comes while
   * one is in flight is read once that one has ended, the latest only. Where the page is not playing (a seek, a pause, a
   * slice moved) the read in flight is cancelled by its signal (what it read late is let go, not held); while it plays it
   * runs to its end, and what it read is drawn as a picture of its own time until the playhead's own is held (catchUp):
   * a read stopped at every new saved time would never end while the play moves faster than a read (section 19.11).
   * The want of a stopped read asked for again is read again once it has stopped, and the newer want is not read (finding
   * 9 of the review of 20 December 2026). Resolves once the read in flight and any after it end.
   */
  request(wanted) {
    if (wanted.status === "times") {
      const names = [...wanted.needs];
      return Promise.all(names.map((name) => this.run.store.read(name))).catch(() => {});
    }
    if (wanted.status !== "grid") return Promise.resolve();
    if (this.reading) {
      if (this.reading.key !== wanted.key) {
        this.after = wanted;
        if (!this.guest.playing?.()) this.reading.stop.abort(); // no longer the playhead's: stopped, and nothing it reads late is kept
      } else if (this.reading.stop.signal.aborted) this.after = wanted; // its own want again: read once it has stopped, and nothing else
      return this.reading.promise;
    }
    // Rows no longer needed are let go before others are read: the reader keeps exactly what this want needs (`keep`),
    // the store's budget left as it is, and the store lets go of the least lately used past the budget, so that what is
    // held stays flat over a long play. Never while a read is in flight: none is.
    const need = this.run.fieldNeeds(this.field.field_id, wanted.time, { side: wanted.side, level: wanted.level, box: wanted.box });
    if (need.status === "grid") {
      // While the page plays, the rows the last read ended with are kept too, until the next frame draws them (catchUp).
      const keep = [...need.resources, ...this.ahead.names], done = this.readWant;
      if (done && done !== wanted && done.status === "grid" && this.guest.playing?.()) {
        const was = this.run.fieldNeeds(this.field.field_id, done.time, { side: done.side, level: done.level, box: done.box });
        if (was.status === "grid") keep.push(...was.resources);
      }
      this.run.releaseField(this.field.field_id, { keep });
    }
    const stop = new AbortController();
    const promise = this.run
      .prepareField(this.field.field_id, wanted.time, { side: wanted.side, level: wanted.level, box: wanted.box, budget: this.budget, signal: stop.signal })
      .catch((error) => ({ status: "failed", reason: String(error?.message || error) }))
      .then((result) => {
        this.reading = null;
        // A read cancelled by a newer want says nothing of this want: it is not kept as the last read, so that this time,
        // asked for again, is read again and never said to have no value.
        if (result?.status !== "cancelled") this.lastRead = { key: wanted.key, result };
        if (result?.status === "read") this.readWant = wanted; // a picture of its own time, for catchUp while the play moves on
        const next = this.after;
        this.after = null;
        return next ? this.request(next) : result;
      });
    this.reading = { key: wanted.key, promise, stop };
    return promise;
  }

  /**
   * Draw what the playhead wants, where its rows are held: the two saved rows written by the reader into the textures' own
   * 32-bit arrays (fieldRow, by segment and row), sent to the card; or only the weight, where the textures already hold
   * those rows. Where they are not held, the look of loading: a texture of another time, level, box or field is never
   * drawn as the playhead's.
   */
  draw(wanted) {
    const u = this.uniforms;
    if (wanted.status !== "grid") {
      // The stream's saved times being read: the picture drawn last of this epoch stands, said with its time (stale).
      if (wanted.status === "times" && this.stale(wanted, "reading")) return this.state;
      // No value now (past the largest gap, outside every saved time, an epoch by a rule): the rows held are not the
      // playhead's, and the card is given none, so that the one rule draws the look of no value everywhere.
      if (wanted.status === "none") this.forget();
      this.state = { status: wanted.status === "times" ? "loading" : "none", why: wanted.why ?? null, reason: wanted.reason ?? null, sampleTime: wanted.sampleTime, nextTime: wanted.nextTime };
      return this.state;
    }
    // Only a saved row its run's whole check has held is drawn (spatial_checks.js, `held`: the reader's fieldRowsHeld).
    // Until then the look of loading, "being checked", and nothing of those rows on the card; a run the check refused
    // draws nothing of its field (its picture is taken down).
    const checks = this.guest.checks;
    if (checks && !checks.held(this.run, this.field.field_id, wanted.time, wanted.side)) {
      const refused = checks.refused(this.run);
      // Not held yet: the newest saved row at or before the playhead the check holds, drawn as saved (`behind`: read
      // first where the card lacks it, `reads` for the lens), else the picture drawn last (of rows the check held), said
      // with the time it is of; never of a run refused.
      const reads = refused ? (this.behindWant = null) : this.behind(wanted);
      if (!refused && this.stale(wanted, "checking")) {
        this.state.reads = reads;
        return this.state;
      }
      this.forget();
      const state = (this.unchecked ??= { status: "loading", why: "checking", reason: null });
      state.status = refused ? "none" : "loading";
      state.why = refused ? "refused" : "checking";
      state.reason = refused ? "The reader's whole check refused this run: nothing of it is drawn." : "Its saved row is drawn once the reader's whole check of the run has held it.";
      state.reads = reads;
      state.wanted = wanted;
      state.sampleTime = wanted.sampleTime;
      state.nextTime = wanted.nextTime;
      this.state = state;
      return state;
    }
    if (wanted.key !== this.key) {
      // A read that ended without the rows (over the budget, failed): no value, and why; never the look of loading for ever.
      const refused = this.lastRead?.key === wanted.key && this.lastRead.result?.status !== "read" ? this.lastRead.result : null;
      if (refused) {
        this.forget();
        this.state = { status: "none", why: refused.status, reason: refused.status === "over_budget" ? `What this time needs at this level, ${number(refused.bytes / 1048576)} MiB, is past the reader's budget of ${number(refused.budget / 1048576)} MiB.` : `The reader could not read it: ${refused.reason ?? refused.why ?? refused.status}.`, wanted };
        return this.state;
      }
      if (!this.held(wanted)) {
        // Being read: the picture drawn last, said with the time it is of (or a later one read meanwhile, catchUp); else
        // the look of loading. Nothing waits for it.
        this.catchUp(wanted);
        if (this.stale(wanted, "reading")) return this.state;
        this.state = { status: "loading", wanted };
        return this.state;
      }
      const read = this.putRows(wanted);
      if (read.some((one) => one && one.status !== "read")) {
        // Still loading once its read has ended: said as no value, so that the view never waits for it again and again.
        // Not while the run's whole check runs: it lets go of the rows it has read (the reader's scale round), and so of
        // ours; they are read again (the last read forgotten), never said to have no value.
        const checking = Boolean(this.guest.checks?.running(this.run));
        if (checking && this.lastRead?.key === wanted.key) this.lastRead = null;
        const loading = read.some((one) => one?.status === "loading"), readAlready = loading && !checking && this.lastRead?.key === wanted.key, missing = read.find((one) => one && one.status !== "read");
        if (readAlready) this.forget();
        this.state = { status: loading && !readAlready ? "loading" : "none", why: readAlready ? "unread" : (missing?.why ?? null), reason: readAlready ? "The reader read what this time needs and still gives no values." : (missing?.reason ?? null), wanted };
        if (readAlready) this.lastRead = { key: wanted.key, result: { status: "unread", reason: this.state.reason } };
        return this.state;
      }
      this.useRows(wanted);
    }
    u.uSpGridU.value = uniformsU(wanted);
    this.setWay(wanted.grid); // the way between cells as chosen now (two numbers)
    this.factor = wanted.factor;
    // What the picture shows, written in place: nothing is made at a frame.
    const state = this.drawnState ?? (this.drawnState = { status: "drawn" });
    state.wanted = wanted;
    state.how = wanted.how;
    state.factor = wanted.factor;
    state.sampleTime = wanted.sampleTime;
    state.nextTime = wanted.nextTime;
    state.shownAs = wanted.shownAs;
    state.u = uniformsU(wanted);
    this.markDrawn(wanted);
    this.state = state;
    return state;
  }

  /**
   * Each saved row a want needs to the card, by its own key: one the card holds already (the later row of the pair before,
   * as play moves on) is kept and not read again; only the row it lacks is read. Returns the reader's answer for each row
   * read (null where the card held it); `slots` kept for `useRows`.
   */
  putRows(wanted) {
    const rows = wanted.r1 >= 0 ? [wanted.r0, wanted.r1] : [wanted.r0];
    const rowKeys = rows.map((row) => `${wanted.rows}#${row}`), slots = [-1, -1];
    rowKeys.forEach((rowKey, k) => {
      const at = this.textures.findIndex((held) => held?.rowKey === rowKey);
      if (at >= 0 && !slots.includes(at)) slots[k] = at;
    });
    rowKeys.forEach((_, k) => slots[k] < 0 && (slots[k] = [0, 1].find((slot) => !slots.includes(slot))));
    this.putSlots = { slots, two: rows.length > 1 };
    return rows.map((row, k) => (this.textures[slots[k]]?.rowKey === rowKeys[k] ? null : this.readRow(slots[k], wanted, row, rowKeys[k])));
  }

  /** The rows `putRows` wrote, drawn: the textures, the grid's place and step, and the key of what they hold. */
  useRows(wanted) {
    const u = this.uniforms, { slots, two } = this.putSlots;
    const first = this.textures[slots[0]], grid = wanted.grid, step = grid.spacing.map((s) => s * wanted.factor), base = this.guest.base;
    this.slotA = slots[0];
    this.slotB = two ? slots[1] : slots[0];
    u.uSpGridA.value = this.textures[this.slotA].texture;
    u.uSpGridB.value = this.textures[this.slotB].texture;
    u.uSpGridLow.value.set(grid.low[0] - base[0], grid.low[1] - base[1], grid.low[2] - base[2]);
    u.uSpGridStep.value.set(step[0], step[1], step[2]);
    u.uSpGridSize.value.set(first.size[0], first.size[1], first.size[2]);
    u.uSpGridFrom.value.set(first.low[0], first.low[1], first.low[2]);
    u.uSpGridTwo.value = two ? 1 : 0;
    this.setWay(grid);
    this.key = wanted.key;
    this.factor = wanted.factor;
    this.box = { size: first.size, low: first.low };
    this.guest.checks?.rowDrawn?.(this.run); // for a measuring tool: when a held row was first drawn
  }

  /** The time the picture drawn is of: what a later frame says where its own rows are not held yet (`stale`). */
  markDrawn(wanted) {
    const at = this.drawnAt ?? (this.drawnAt = { epoch: null, member: 0, time: 0, side: "at", how: null, shownAs: undefined, level: 0, box: null, whole: false, slab: null });
    Object.assign(at, { epoch: wanted.epoch, member: wanted.member, time: wanted.shownAs ?? wanted.time, side: wanted.shownAs !== undefined ? "at" : wanted.side, how: wanted.how, level: wanted.level, box: wanted.box, whole: wanted.whole, slab: wanted.slab });
  }

  /**
   * While the playhead's rows are being read: a saved row read since the picture drawn last, nearer the playhead, takes
   * its place, said with the time it was saved at (`stale`, as the picture drawn last is): the earlier saved row of what
   * the last read ended with, as saved (no blend toward the later one). Where the rows do not come as fast as the play
   * needs them, read ahead as they are (RowsAhead), the read in flight is not stopped by each new time (`request`), so
   * that the field keeps up with the play a read behind; never a time past the playhead,
   * never rows the run's whole check has not held, and never another shape's rows.
   */
  catchUp(wanted) {
    const done = this.readWant, at = this.drawnAt, checks = this.guest.checks;
    if (!done || done.status !== "grid" || done.key === this.key || done.epoch !== wanted.epoch || done.member !== wanted.member) return;
    if (at && !this.sameShape(at, done)) return;
    if (done.level !== wanted.level || JSON.stringify(done.box) !== JSON.stringify(wanted.box) || done.whole !== wanted.whole || done.slab !== wanted.slab) return;
    // Its earlier saved row as saved: a picture of the time that row was saved at.
    const saved = { ...done, time: done.shownAs ?? done.sampleTime ?? done.time, side: "at", how: "saved", u: 0, shownAs: undefined };
    const time = saved.time, now = wanted.shownAs ?? wanted.time;
    if (!at && time > now + 1e-9) return; // a row read ahead of the playhead (readAhead) waits for the playhead
    // Nearer the playhead than the picture drawn last, on its side of it (as play goes, forwards or back), never past it.
    if (at && Math.abs(now - time) >= Math.abs(now - at.time)) return;
    if (at && Math.sign(now - time) !== Math.sign(now - at.time) && time !== now) return;
    if (checks && !checks.held(this.run, this.field.field_id, saved.time, saved.side)) return;
    if (!this.held(done)) return; // its bricks let go meanwhile
    const read = this.putRows(done);
    if (read.some((one) => one && one.status !== "read")) {
      this.forget(); // a texture the picture drew may have been written in part: the look of loading, never a part of two
      return;
    }
    this.useRows(done);
    this.uniforms.uSpGridU.value = 0;
    this.markDrawn(saved);
  }

  /**
   * While the run's whole check runs and the playhead's rows are not held yet (VIEWER_AND_PACKAGER.md, section 19.12): the
   * newest saved row at or before the playhead that the check holds (RunChecks.heldBefore) is drawn as saved, said with the
   * time it was saved at (`stale`, "checking"), where the picture drawn last is of an earlier time, or of none; never a
   * row past the playhead, never one the check has not held, never another level, box or slab. Where the card lacks its
   * bricks, returns its want for the lens to read (GridSource.request), the row read last drawn meanwhile where it is newer
   * (catchUp); else the row the playhead reaches next among those the check holds, where the card lacks it and nothing is
   * being read (`readAhead`), so that it is drawn at once as the playhead passes it; else null.
   */
  behind(wanted) {
    const checks = this.guest.checks, now = wanted.shownAs ?? wanted.time, at = this.drawnAt, fieldId = this.field.field_id;
    const time = checks?.heldBefore?.(this.run, fieldId, now) ?? null;
    if (time === null) this.behindWant = null;
    // The picture drawn is of that time, or of a later one at or before the playhead the check holds: it stands.
    const stands = time !== null && this.key !== null && at && at.epoch === wanted.epoch && at.member === wanted.member && this.sameShape(at, wanted) && at.time >= time && at.time <= now && checks.held(this.run, fieldId, at.time, at.side);
    if (time !== null && !stands) {
      const saved = (this.behindWant = this.savedAt(wanted, time, this.behindWant));
      if (saved && saved.key !== this.key) {
        if (!this.held(saved)) {
          // Its bricks being read: meanwhile the saved row read last, where it is newer than the picture drawn and held, is
          // drawn as saved (catchUp), so that a play that holds a newer row before each read ends still moves on.
          this.catchUp(wanted);
          return saved;
        }
        const read = this.putRows(saved);
        if (read.some((one) => one && one.status !== "read")) {
          this.forget(); // a texture the picture drew may have been written in part: the look of loading, never a part of two
          return saved;
        }
        this.useRows(saved);
        this.uniforms.uSpGridU.value = 0;
        this.markDrawn(saved);
      }
    }
    return this.readAhead(wanted, now);
  }

  /** The row the playhead reaches next among those the check holds (RunChecks.heldAfter), to read now: its want, or null. */
  readAhead(wanted, now) {
    if (this.reading) return null; // one read at a time: the row behind the playhead goes first
    const time = this.guest.checks?.heldAfter?.(this.run, this.field.field_id, now) ?? null;
    if (time === null) return (this.aheadWant = null);
    const next = (this.aheadWant = this.savedAt(wanted, time, this.aheadWant));
    if (!next || next.key === this.key || this.lastRead?.key === next.key) return null;
    return this.held(next) ? null : next;
  }

  /**
   * What one saved time wants at the level, box and member the playhead's want has, as saved (one row, no weight), made
   * apart from the playhead's (`want` keeps that one to move on in place): null where the time is in another epoch or its
   * rows are not found. `kept`, one made before, is given back while it is the same time and shape.
   */
  savedAt(wanted, time, kept = null) {
    if (kept && kept.time === time && kept.epoch === wanted.epoch && kept.member === wanted.member && this.sameShape(kept, wanted)) return kept;
    const found = this.run.fieldRows(this.field.field_id, time, "at");
    if (found.status !== "grid" || found.epoch_id !== wanted.epoch.epoch_id) return null;
    const r0 = found.rows[0], rows = `${wanted.epoch.epoch_id}|${wanted.factor}|${JSON.stringify(wanted.box)}|${wanted.member}|${found.segment}`;
    return { status: "grid", epoch: wanted.epoch, grid: wanted.grid, level: wanted.level, factor: wanted.factor, box: wanted.box, how: "saved", u: 0, sampleTime: time, nextTime: undefined, time, side: "at", member: wanted.member, segment: found.segment, r0, r1: -1, whole: wanted.whole, slab: wanted.slab, shownAs: undefined, rows, key: `${rows}#${r0},-1` };
  }

  /**
   * Where the playhead's rows are not held yet (being read, or not yet held by the run's whole check): the picture drawn
   * last of this epoch and member stands, its textures and weight as they were, said with the time it is of (`heldAt`,
   * `heldSide`), never as the playhead's; `why` is "reading" or "checking". Returns false where none of this epoch was
   * drawn (the look of loading then).
   */
  stale(wanted, why) {
    const at = this.drawnAt, checks = this.guest.checks;
    if (this.key === null || !at || at.epoch !== wanted.epoch || at.member !== wanted.member || !this.sameShape(at, wanted)) return false;
    // Only a picture whose rows the run's check under way holds: rows a check let go held count for nothing (section 18.2).
    if (checks && !checks.held(this.run, this.field.field_id, at.time, at.side)) return false;
    const state = this.staleState ?? (this.staleState = { status: "drawn", stale: true });
    state.why = why;
    state.wanted = wanted;
    state.heldAt = at.time;
    state.heldSide = at.side;
    state.reads = null; // a saved row to read, while the check runs (behind): set by the draw that asks for it
    state.how = at.how;
    state.factor = this.factor;
    state.sampleTime = wanted.sampleTime;
    state.nextTime = wanted.nextTime;
    state.shownAs = undefined;
    this.state = state;
    return true;
  }

  /**
   * Whether the picture drawn last covers what the drawings need now (`stale`): the same level, box and slab, and the
   * whole grid where a volume or a level surface needs it. A slice moved or turned, a drawing added or a level chosen
   * since needs places the textures do not hold, which the rule would draw as no value: there the look of loading stands.
   */
  sameShape(at, wanted) {
    if (wanted.status === "grid") return at.level === wanted.level && JSON.stringify(at.box) === JSON.stringify(wanted.box) && at.whole === wanted.whole && at.slab === wanted.slab;
    return at.whole === this.whole && at.slab === this.slab; // the stream's times being read: the drawings' needs as they are now
  }

  /** The card given no rows: every place out of the box, so that nothing is drawn as a value; the textures kept for the next rows. */
  forget() {
    const u = this.uniforms;
    u.uSpGridA.value = u.uSpGridB.value = this.empty;
    u.uSpGridTwo.value = 0;
    u.uSpGridCard.value = 0;
    u.uSpGridSize.value.set(0, 0, 0);
    this.key = null;
    this.drawnAt = null;
  }

  /** The box's cells along x, y and z at a level: the whole level's (the reader's `fieldLevels`), or the box's own. */
  sizeOf(wanted) {
    if (wanted.box) return wanted.box.high.map((h, a) => h - wanted.box.low[a]);
    return this.levelList[wanted.level]?.shape ?? levelCells(wanted.grid, wanted.factor);
  }

  /**
   * One saved row to the card: written by the reader into the texture of that slot (`fieldRow`, `into` its own 32-bit
   * array, NONE where there is no value; the texture made again only where the box's size changed), which then holds that
   * row's key, its box's size and its first cell. The slot holds no row while it is written: a row the reader cannot give
   * yet leaves it holding none, never a part of two. Returns the reader's answer.
   */
  readRow(slot, wanted, row, rowKey) {
    const [nx, ny, nz] = this.sizeOf(wanted), count = nx * ny * nz;
    let held = this.textures[slot];
    if (!held || held.count !== count || held.nx !== nx || held.ny !== ny) {
      held?.texture.dispose();
      const data = new Float32Array(Math.max(1, count)), texture = new T.Data3DTexture(data, Math.max(1, nx), Math.max(1, ny), Math.max(1, nz));
      texture.format = T.RedFormat;
      texture.type = T.FloatType;
      this.filterOf(texture);
      texture.unpackAlignment = 1;
      texture.generateMipmaps = false;
      this.textures[slot] = held = { texture, data, count, nx, ny };
    }
    held.rowKey = null;
    held.whole = false;
    const found = this.run.fieldRow(this.field.field_id, wanted.segment, row, { level: wanted.level, box: wanted.box, member: this.member, into: held.data, none: NONE });
    if (found.status !== "read") return found;
    held.texture.needsUpdate = true;
    held.rowKey = rowKey;
    held.size = found.size;
    held.low = found.low;
    held.whole = !wanted.box && this.allGiven(wanted, row, held.data);
    return found;
  }

  /**
   * Whether every cell of a row written for the whole grid has a value (cardBlends): at once where the reader keeps no mask
   * for the rows of its level (fieldRowView, asked once for each level of a segment), else looked for in the row itself.
   */
  allGiven(wanted, row, data) {
    const level = `${wanted.segment}|${wanted.level}`;
    if (!this.unmasked.has(level)) {
      const view = this.run.fieldRowView?.(this.field.field_id, wanted.segment, row, { level: wanted.level, member: this.member });
      if (view?.status !== "read") return everyGiven(data);
      this.unmasked.set(level, !view.validity && !view.present);
    }
    return this.unmasked.get(level) || everyGiven(data);
  }

  /** The value the card draws at a place of the field's frame, worked out here by the same rule from the same 32-bit numbers: for a check and the probe's march. */
  valueAt(place) {
    if (!this.key) return null;
    const u = this.uniforms, base = this.guest.base, low = u.uSpGridLow.value, step = u.uSpGridStep.value;
    const g = [0, 1, 2].map((a) => (place[a] - base[a] - low.getComponent(a)) / step.getComponent(a));
    return gridRule(g, u.uSpGridMode.value, this.box, (k) => this.fetch(k));
  }

  /** The 32-bit value of a place of the box's texture (k in cells of the level), blended by the weight; null where none. */
  fetch(k) {
    const { size, low } = this.box, i = k.map((c, a) => c - low[a]);
    if (i.some((c, a) => c < 0 || c >= size[a])) return null;
    const n = (i[2] * size[1] + i[1]) * size[0] + i[0], a = this.textures[this.slotA].data[n];
    if (a < -1e38) return null;
    if (!this.uniforms.uSpGridTwo.value) return a;
    const b = this.textures[this.slotB].data[n];
    if (b < -1e38) return null;
    return Math.fround(a + (b - a) * this.uniforms.uSpGridU.value);
  }

  /** Let go of what the field asked the reader to keep, and of the textures. */
  dispose() {
    for (const held of this.textures) held?.texture.dispose();
    this.textures = [null, null];
    this.empty.dispose();
    this.ahead.stop();
    // The store's budget back to the reader's own while no field is shown.
    this.run.releaseField?.(this.field.field_id);
  }
}

/** Whether no value of a row is the stand-in for one that is missing (NONE). */
function everyGiven(data) {
  for (let n = 0; n < data.length; n += 1) if (data[n] < -1e38) return false;
  return true;
}

const uniformsU = (wanted) => (wanted.how === "interpolated" ? wanted.u : 0);

/** A 1 by 1 by 1 texture of no value: what a grid's samplers hold before a row is read. */
function blank3D() {
  const texture = new T.Data3DTexture(new Float32Array([NONE]), 1, 1, 1);
  texture.format = T.RedFormat;
  texture.type = T.FloatType;
  texture.minFilter = texture.magFilter = T.NearestFilter;
  texture.needsUpdate = true;
  return texture;
}

/**
 * The shader's rule (GRID_COMMON's spGrid) on the processor: the value at a place `g` in the level's cells (or nodes), by
 * `mode`, from `fetch` (a value at a cell, or null); null where there is none.
 */
export function gridRule(g, mode, box, fetch) {
  if (mode === MODES.cell) return fetch(g.map(Math.floor));
  if (mode === MODES.smooth) {
    // As the shader's spGridSmooth: blended between the eight cells' middles about the place, the cell's own where one has none.
    const own = fetch(g.map(Math.floor));
    if (own === null) return null;
    const from = box.low, last = box.low.map((l, a) => l + box.size[a] - 1), m = g.map((c) => c - 0.5);
    const i0 = m.map((c, a) => Math.min(Math.max(Math.floor(c), from[a]), Math.max(from[a], last[a] - 1))), f = m.map((c, a) => Math.min(1, Math.max(0, c - i0[a])));
    let v = 0;
    for (let n = 0; n < 8; n += 1) {
      const o = [n & 1, (n >> 1) & 1, (n >> 2) & 1], value = fetch(i0.map((i, a) => Math.min(i + o[a], last[a])));
      if (value === null) return own;
      v += o.reduce((product, bit, a) => product * (bit ? f[a] : 1 - f[a]), 1) * value;
    }
    return v;
  }
  if (mode === MODES.nearest) return fetch(g.map((c) => Math.floor(c + 0.5)));
  const from = box.low, last = box.low.map((l, a) => l + box.size[a] - 1);
  if (g.some((c, a) => c < from[a] - 1e-4 || c > last[a] + 1e-4)) return null;
  const i0 = g.map((c, a) => Math.min(Math.max(Math.floor(c), from[a]), Math.max(from[a], last[a] - 1))), f = g.map((c, a) => Math.min(1, Math.max(0, c - i0[a])));
  let v = 0;
  for (let n = 0; n < 8; n += 1) {
    const o = [n & 1, (n >> 1) & 1, (n >> 2) & 1], c = i0.map((i, a) => Math.min(i + o[a], last[a]));
    const w = o.reduce((product, bit, a) => product * (bit ? f[a] : 1 - f[a]), 1), value = fetch(c);
    if (value === null) return null;
    v += w * value;
  }
  return v;
}

/**
 * The shader's spEatAt on the processor (Eaten, as recorded: VIEWER_AND_PACKAGER.md, section 20.11): the value at a place
 * `p` (in the guest's frame, as the shader's), from `data` (the grid's sums, x fastest) and the volume's uniforms' values
 * (`low`, `step`, `size`, `half`: uSpEatLow, uSpEatStep, uSpEatSize, uSpEatHalf), blended between the eight places about
 * it, held at the grid's edge.
 */
export function eatenAt(data, { low, step, size, half }, p) {
  const m = p.map((c, a) => (c - low[a]) / step[a] - half), last = size.map((n) => n - 1);
  const i0 = m.map((c, a) => Math.min(Math.max(Math.floor(c), 0), Math.max(0, last[a] - 1))), f = m.map((c, a) => Math.min(1, Math.max(0, c - i0[a])));
  let v = 0;
  for (let n = 0; n < 8; n += 1) {
    const o = [n & 1, (n >> 1) & 1, (n >> 2) & 1], c = i0.map((i, a) => Math.min(i + o[a], last[a]));
    v += o.reduce((product, bit, a) => product * (bit ? f[a] : 1 - f[a]), 1) * data[c[0] + size[0] * (c[1] + size[1] * c[2])];
  }
  return v;
}

/** The volume's and the level surface's box, in the guest's frame about its base: the grid's box. */
export function boxGeometry(grid, base) {
  const box = gridBox(grid), size = box.high.map((h, a) => Math.max(h - box.low[a], 1e-9));
  const geometry = new T.BoxGeometry(size[0], size[1], size[2]);
  geometry.translate(...[0, 1, 2].map((a) => (box.low[a] + box.high[a]) / 2 - base[a]));
  return { geometry, low: box.low.map((l, a) => l - base[a]), high: box.high.map((h, a) => h - base[a]) };
}

/**
 * The march along the line of sight through a box (the shader's common part): the ray from the camera, in the guest's
 * frame, entering and leaving the box. `uSpBoxLow`, `uSpBoxHigh` the box about the base; `vSpRay` the fragment's place.
 */
export const MARCH_COMMON = `
uniform vec3 uSpBoxLow;
uniform vec3 uSpBoxHigh;
uniform vec3 uSpEye;
varying vec3 vSpRay;
bool spEnter(vec3 o, vec3 d, out float t0, out float t1) {
  vec3 inv = 1.0 / d;
  vec3 a = (uSpBoxLow - o) * inv, b = (uSpBoxHigh - o) * inv;
  vec3 lo = min(a, b), hi = max(a, b);
  t0 = max(max(lo.x, lo.y), max(lo.z, 0.0));
  t1 = min(min(hi.x, hi.y), hi.z);
  return t1 > t0;
}`;

/**
 * A see-through volume: front to back along the ray, each step's opacity the picture's own (uSpOpacity), its colour the
 * value's. The steps a pixel marches follow the length of its own ray inside the box: one and a half to a cell of the level
 * read, along the ray (the cells it crosses, by the level's cell size, uSpGridStep), and never more than the box's whole
 * diagonal's (uSpSteps, the most any ray of the box needs). A ray that grazes a corner crosses few cells and marches few
 * steps; the diagonal's marches as many as before (section 18.23). Each step's opacity is that of its own length, so a
 * ray's whole opacity is the same however many steps it takes; its colour, the values' mean along it, moves by the march's
 * sum alone.
 *
 * Water that clears (VIEWER_AND_PACKAGER.md, section 20.10): each step's opacity follows the level there, a share of the
 * scale's most (uSpFull: one over it), to a power (uSpPower; 0: even, as before), so that eaten water clears; thinner
 * near the eye (uSpNearFloor of it at the eye, all of it uSpNearLength away), and close up no line of sight more than
 * uSpMost of water; lit by how the level falls toward one side
 * (uSpLit), each colour toward its own deeper tone and never toward black, deeper where more water lies toward the light;
 * glowing where the level is high (uSpGlow, the dark page's luminous water). The march starts at a place jittered by the
 * pixel alone, the same at every frame: no band, and a paused page draws one picture.
 */
export const VOLUME_FRAGMENT = `
uniform float uSpOpacity;
uniform int uSpSteps;
uniform vec2 uSpMap;
uniform sampler2D uSpTable;
uniform float uSpLoading;
uniform float uSpFull;
uniform float uSpPower;
uniform float uSpNearLength; // thin water near the eye: from uSpNearFloor of the opaqueness at the eye to all of it this far off
uniform float uSpNearFloor;
uniform float uSpMost; // the most water a line of sight is drawn with: less close up
uniform float uSpLit;
uniform float uSpGlow;
uniform vec3 uSpLight;
// The level at a value: its share of the scale's most, 0 to 1 (a field of both signs by its size).
float spLevel(float value) {
  return clamp(abs(value) * uSpFull, 0.0, 1.0);
}
// How far from a place to the box's face toward the light, along the light.
float spToLight(vec3 p) {
  vec3 inv = 1.0 / uSpLight, a = (uSpBoxLow - p) * inv, b = (uSpBoxHigh - p) * inv, hi = max(a, b);
  return max(0.0, min(min(hi.x, hi.y), hi.z));
}
// Eaten, as recorded (section 20.11, spatial_eaten.js): the exchange's sums by cell on the field's own grid (level 0:
// uSpEatLow, uSpEatStep, uSpEatSize), every body's (uSpEaten) and the chosen body's (uSpChosen), blended between the places
// the values stand at (uSpEatHalf, valueOffset: a cell's middle, or a node itself); each over its scale's end; drawn in a
// warm scale (uSpEatC0 to uSpEatC2), the chosen body's in its own colour. eatenAt is the same rule on the processor.
uniform int uSpWay;
uniform highp sampler3D uSpEaten;
uniform highp sampler3D uSpChosen;
uniform vec3 uSpEatLow;
uniform vec3 uSpEatStep;
uniform ivec3 uSpEatSize;
uniform float uSpEatHalf;
uniform float uSpEatEnd;
uniform float uSpChosenEnd;
uniform float uSpEatPower;
uniform float uSpEatOthers;
uniform vec3 uSpEatC0;
uniform vec3 uSpEatC1;
uniform vec3 uSpEatC2;
uniform vec3 uSpEatMine;
float spEatAt(highp sampler3D cells, vec3 p) {
  vec3 m = (p - uSpEatLow) / uSpEatStep - uSpEatHalf;
  ivec3 last = uSpEatSize - 1, i0 = clamp(ivec3(floor(m)), ivec3(0), max(ivec3(0), last - 1));
  vec3 f = clamp(m - vec3(i0), 0.0, 1.0);
  float v = 0.0;
  for (int n = 0; n < 8; n++) {
    ivec3 o = ivec3(n & 1, (n >> 1) & 1, (n >> 2) & 1);
    vec3 w = mix(vec3(1.0) - f, f, vec3(o));
    v += w.x * w.y * w.z * texelFetch(cells, min(i0 + o, last), 0).r;
  }
  return v;
}
vec3 spEatRamp(float a) {
  return a < 0.5 ? mix(uSpEatC0, uSpEatC1, a * 2.0) : mix(uSpEatC1, uSpEatC2, a * 2.0 - 1.0);
}
// What the march stops at (spatial_cloud.js, VIEWER_AND_PACKAGER.md section 20.3): the depth of every opaque thing and
// each body's envelope, drawn before the cloud at the drawing buffer's size (uSpBuffer), read back into the guest's frame
// (uSpClipToGuest); where the march ends at one, the cloud over it is at most uSpOverBody.
uniform sampler2D uSpDepth;
uniform float uSpStops;
uniform vec2 uSpBuffer;
uniform mat4 uSpClipToGuest;
uniform float uSpOverBody;
vec3 spRamp(float value) {
  float t = clamp(uSpMap.x * value + uSpMap.y, 0.0, 1.0);
  float x = t * 3072.0;
  int k = min(int(floor(x)), 3071);
  return mix(texelFetch(uSpTable, ivec2(k, 0), 0).rgb, texelFetch(uSpTable, ivec2(k + 1, 0), 0).rgb, x - float(k));
}
void main() {
  vec3 o = uSpEye, d = normalize(vSpRay - uSpEye);
  float t0, t1;
  if (uSpLoading > 0.5 || !spEnter(o, d, t0, t1)) discard;
  // The march ends at the nearest thing that stops it, where one lies within the box along this ray.
  bool stopped = false;
  if (uSpStops > 0.5) {
    vec2 uv = gl_FragCoord.xy / uSpBuffer;
    float z = texture2D(uSpDepth, uv).r;
    if (z < 1.0) {
      vec4 at = uSpClipToGuest * vec4(uv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0);
      float ts = dot(at.xyz / at.w - o, d);
      if (ts < t1) {
        t1 = ts;
        stopped = true;
      }
    }
  }
  if (t1 <= t0) discard;
  int steps = min(uSpSteps, max(1, int(ceil(1.5 * length(abs(d) * (t1 - t0) / uSpGridStep)))));
  float dt = (t1 - t0) / float(steps);
  vec3 colour = vec3(0.0);
  float alpha = 0.0;
  // Where the march starts within its first step: by the pixel alone, the same at every frame.
  float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float h = min(uSpGridStep.x, min(uSpGridStep.y, uSpGridStep.z));
  for (int s = 0; s < 2048; s++) {
    if (s >= steps || alpha > 0.98) break;
    float along = t0 + (float(s) + jitter) * dt;
    vec3 p = o + d * along;
    // Thin near the eye (the march starts at the eye, so "along" is the distance from it): the cells in front of the eye
    // in a soft haze, the water further off at its whole opaqueness.
    float opacity = uSpOpacity * mix(uSpNearFloor, 1.0, smoothstep(0.0, uSpNearLength, along));
    if (uSpWay == 1) {
      // Eaten, as recorded: every body's sum over its end; the chosen body's on its own end, its own colour, the others lighter.
      float every = spEatAt(uSpEaten, p), own = uSpChosenEnd > 0.0 ? spEatAt(uSpChosen, p) : 0.0;
      float mine = uSpChosenEnd > 0.0 ? clamp(own / uSpChosenEnd, 0.0, 1.0) : 0.0, rest = clamp(max(every - own, 0.0) / uSpEatEnd, 0.0, 1.0);
      float dm = opacity * pow(mine, uSpEatPower), dr = opacity * (uSpChosenEnd > 0.0 ? uSpEatOthers : 1.0) * pow(rest, uSpEatPower), dd = dm + dr;
      float ea = 1.0 - exp(-dd * dt);
      if (ea < 1.0e-5) continue;
      vec3 ec = dd > 0.0 ? (dm * uSpEatMine + dr * spEatRamp(rest)) / dd : spEatRamp(rest);
      ec = min(ec * (1.0 + uSpGlow * max(mine, rest)), vec3(1.0));
      colour += (1.0 - alpha) * ea * ec;
      alpha += (1.0 - alpha) * ea;
      continue;
    }
    bool ok;
    float v = spGridMarch(p, ok);
    if (!ok) continue;
    float level = spLevel(v), a = 1.0 - exp(-opacity * (uSpPower > 0.0 ? pow(level, uSpPower) : 1.0) * dt);
    if (a < 1.0e-5) continue;
    vec3 c = spRamp(v);
    if (uSpLit > 0.0) {
      bool lit;
      float toward = spGridMarch(p + uSpLight * h, lit);
      if (lit) {
        float side = clamp(uSpLit * (level - spLevel(toward)) * 3.0, -1.0, 1.0);
        c = side > 0.0 ? mix(c, vec3(1.0), 0.3 * side) : mix(c, c * c, -0.6 * side);
      }
      c = mix(c, c * c, 0.28 * (1.0 - exp(-uSpOpacity * spToLight(p) * 0.5)));
    }
    c = min(c * (1.0 + uSpGlow * level), vec3(1.0)); // a glow no brighter than the page can show: the limit over a body holds
    colour += (1.0 - alpha) * a * c;
    alpha += (1.0 - alpha) * a;
  }
  // Over a body, at most uSpOverBody of cloud: the same colour, held lighter.
  if (stopped && alpha > uSpOverBody) {
    colour *= uSpOverBody / alpha;
    alpha = uSpOverBody;
  }
  // Close up, no line of sight more than uSpMost of water: a soft haze where the water is full, its colour kept, and what
  // was used, lighter than that, still told from it.
  if (alpha > uSpMost) {
    colour *= uSpMost / alpha;
    alpha = uSpMost;
  }
  if (alpha < 0.004) discard;
  // The scale's colours are linear: the page's, as every material of the view gives them.
  gl_FragColor = linearToOutputTexel(vec4(colour / max(alpha, 1e-6), alpha));
}`;

/**
 * A level surface: the first place along the ray where the field crosses `uSpLevel`, lit by its normal, at its own depth.
 * Across cell faces for cells and `sample_only` nodes (a walk from cell to cell, the crossing on the face between two cells
 * whose values lie on either side of the level), smooth through `linear` nodes only (steps of a quarter cell, the crossing
 * found by halving). Where none is met, nothing is drawn.
 */
export const LEVEL_FRAGMENT = `
uniform float uSpLevel;
uniform vec3 uSpColour;
uniform vec3 uSpLight;
uniform float uSpLoading;
uniform mat4 uSpToClip;
void spHit(vec3 p, vec3 n) {
  float shade = 0.35 + 0.65 * abs(dot(normalize(n), uSpLight));
  gl_FragColor = linearToOutputTexel(vec4(uSpColour * shade, 1.0));
  vec4 clip = uSpToClip * vec4(p, 1.0);
  gl_FragDepth = 0.5 * (clip.z / clip.w) + 0.5;
}
void main() {
  vec3 o = uSpEye, d = normalize(vSpRay - uSpEye);
  float t0, t1;
  if (uSpLoading > 0.5 || !spEnter(o, d, t0, t1)) discard;
  if (uSpGridMode == 2) {
    float dt = 0.25 * min(uSpGridStep.x, min(uSpGridStep.y, uSpGridStep.z));
    bool okA;
    float a = spGrid(o + d * t0, okA) - uSpLevel;
    for (int s = 1; s < 4096; s++) {
      float t = t0 + float(s) * dt;
      if (t > t1) break;
      bool okB;
      float b = spGrid(o + d * t, okB) - uSpLevel;
      if (okA && okB && (a <= 0.0) != (b <= 0.0)) {
        float lo = t - dt, hi = t;
        for (int k = 0; k < 10; k++) {
          float mid = 0.5 * (lo + hi);
          bool okM;
          float m = spGrid(o + d * mid, okM) - uSpLevel;
          if ((m <= 0.0) == (a <= 0.0)) lo = mid; else hi = mid;
        }
        vec3 p = o + d * hi, e = 0.5 * uSpGridStep, gr;
        bool o1, o2;
        gr.x = spGrid(p + vec3(e.x, 0.0, 0.0), o1) - spGrid(p - vec3(e.x, 0.0, 0.0), o2);
        gr.y = spGrid(p + vec3(0.0, e.y, 0.0), o1) - spGrid(p - vec3(0.0, e.y, 0.0), o2);
        gr.z = spGrid(p + vec3(0.0, 0.0, e.z), o1) - spGrid(p - vec3(0.0, 0.0, e.z), o2);
        spHit(p, length(gr) > 0.0 ? gr : d);
        return;
      }
      okA = okB;
      a = b;
    }
    discard;
  }
  // Cells (and sample_only nodes, each a cell about its node): a walk from cell to cell along the ray.
  vec3 shift = uSpGridMode == 1 ? 0.5 * uSpGridStep : vec3(0.0);
  vec3 g0 = (o + d * (t0 + 1.0e-4 * length(uSpGridStep)) - uSpGridLow + shift) / uSpGridStep;
  ivec3 c = ivec3(floor(g0));
  vec3 gd = d / uSpGridStep;
  ivec3 stepOf = ivec3(sign(gd));
  vec3 next = (vec3(c) + max(vec3(stepOf), 0.0) - g0) / gd;
  vec3 delta = abs(1.0 / gd);
  next = mix(vec3(1.0e30), next, vec3(notEqual(stepOf, ivec3(0))));
  delta = mix(vec3(1.0e30), delta, vec3(notEqual(stepOf, ivec3(0))));
  bool okA;
  float a = spGridAt(c, okA) - uSpLevel;
  for (int s = 0; s < 4096; s++) {
    int axis = next.x < next.y ? (next.x < next.z ? 0 : 2) : (next.y < next.z ? 1 : 2);
    float at = axis == 0 ? next.x : axis == 1 ? next.y : next.z;
    float t = t0 + 1.0e-4 * length(uSpGridStep) + at;
    if (t > t1) break;
    c[axis] += stepOf[axis];
    if (axis == 0) next.x += delta.x; else if (axis == 1) next.y += delta.y; else next.z += delta.z;
    bool okB;
    float b = spGridAt(c, okB) - uSpLevel;
    if (okA && okB && (a <= 0.0) != (b <= 0.0)) {
      vec3 n = vec3(0.0);
      n[axis] = 1.0;
      spHit(o + d * t, n);
      return;
    }
    okA = okB;
    a = b;
  }
  discard;
}`;

/**
 * The level surface's march on the processor, by the shader's rule, from the same 32-bit numbers (GridSource.fetch): the
 * first place along a ray (origin and direction in the field's frame) where the field crosses `level` inside `box` ({ low,
 * high } in the field's frame), or null. For a probe: a press on the surface names a place on it.
 */
export function marchLevel(source, origin, direction, level, box) {
  if (!source.key) return null;
  const u = source.uniforms, base = source.guest.base, step = [0, 1, 2].map((a) => u.uSpGridStep.value.getComponent(a)), low = [0, 1, 2].map((a) => u.uSpGridLow.value.getComponent(a) + base[a]);
  const size = Math.hypot(...direction), d = direction.map((v) => v / size);
  let t0 = 0, t1 = Infinity;
  for (let a = 0; a < 3; a += 1) {
    const inv = 1 / d[a], ta = (box.low[a] - origin[a]) * inv, tb = (box.high[a] - origin[a]) * inv;
    t0 = Math.max(t0, Math.min(ta, tb));
    t1 = Math.min(t1, Math.max(ta, tb));
  }
  if (!(t1 > t0)) return null;
  const at = (t) => origin.map((o, a) => o + d[a] * t), valueAt = (p) => source.valueAt(p);
  const mode = u.uSpGridMode.value;
  if (mode === MODES.linear) {
    const dt = 0.25 * Math.min(...step);
    let a = valueAt(at(t0));
    for (let t = t0 + dt; t <= t1; t += dt) {
      const b = valueAt(at(t));
      if (a !== null && b !== null && (a <= level) !== (b <= level)) {
        let lo = t - dt, hi = t;
        for (let k = 0; k < 30; k += 1) {
          const mid = (lo + hi) / 2, m = valueAt(at(mid));
          if (m !== null && (m <= level) === (a <= level)) lo = mid;
          else hi = mid;
        }
        return at(hi);
      }
      a = b;
    }
    return null;
  }
  // Cells: from cell to cell; the crossing on the face between two cells whose values lie on either side of the level.
  const shift = mode === MODES.nearest ? step.map((s) => s / 2) : [0, 0, 0], eps = 1e-6 * Math.hypot(...step);
  const g = at(t0 + eps).map((p, a) => (p - low[a] + shift[a]) / step[a]), c = g.map(Math.floor), gd = d.map((v, a) => v / step[a]);
  const stepOf = gd.map(Math.sign), next = gd.map((v, a) => (v ? (c[a] + Math.max(stepOf[a], 0) - g[a]) / v : Infinity)), delta = gd.map((v) => (v ? Math.abs(1 / v) : Infinity));
  let a = source.fetch(c) === null ? null : source.fetch(c) - level;
  for (let s = 0; s < 1 << 14; s += 1) {
    const axis = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : next[1] < next[2] ? 1 : 2, t = t0 + eps + next[axis];
    if (t > t1) return null;
    c[axis] += stepOf[axis];
    next[axis] += delta[axis];
    const value = source.fetch(c), b = value === null ? null : value - level;
    if (a !== null && b !== null && (a <= 0) !== (b <= 0)) return at(t);
    a = b;
  }
  return null;
}

/** A level's words for the legend: which level is read, and what a coarser one is. */
export function levelNote(grid, factor, over, asked = null) {
  const budget = over ? `the reader's budget (level ${Math.log2(over.factor)} would read ${number(over.bytes / 1048576)} MiB, past its ${number(over.budget / 1048576)} MiB)` : "";
  if (factor === 1) return "Read at level 0: the values as saved.";
  return `Read at ${levelWords(grid, factor)}: ${asked === factor ? "the visitor's choice" : asked ? `coarser than the visitor's choice, by ${budget}` : `chosen by the picture's size on the screen${over ? ` and ${budget}` : ""}`}.`;
}
