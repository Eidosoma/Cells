// Eaten, as recorded (VIEWER_AND_PACKAGER.md, section 20.11): a field's volume drawn as what the bodies took from it (or
// gave to it), summed by cell from the run's own rows of the field's exchange: nothing worked out and nothing spread.
//
//   EATEN        the way's look and defaults, the picture's own and said in the legend
//   EatenCells   one arm's sums: over a recent stretch before the playhead (the default, its length a setting) or the
//                whole run so far, of the field's member drawn where it lists members; every body's, and the chosen
//                body's apart (taken up at once when a body is chosen, at rest too); written into two textures on the field's
//                own grid (level 0, the reader's cells); and the scales: the most any cell takes over such a stretch,
//                and the most one body takes (each body's own most, their middle), read once in the background
//
// A frame costs a search among the exchange's saved times for the stretch's first and last row; where they are the rows
// the textures hold, nothing more. Where they changed, the reader sums the rows (its answer two typed arrays) and the
// textures are written once. A row the reader does not hold is read (prepareExchange) and the cloud waits meanwhile,
// said; the scales are read after the first picture, and the cloud waits for them too.

import * as T from "../three.js";
import { exchangesOf, exchangeTimes, stretchRows } from "./spatial_exchange.js";

/**
 * The way's look: a warm scale from pale to deep rose on clear water (`stops`, low, half and full), the chosen body's
 * own in blue (`chosen`) and every other body's lighter (`others`, a share of the opacity); how opaque a step is by its
 * share of the scale, to a power (`power`); the recent stretch's length in seconds where the visitor sets none
 * (`length`); and below what share of the picture's thinness the scale is one body's (`close`).
 */
export const EATEN = Object.freeze({
  stops: Object.freeze(["#ffe7b0", "#ff9a2e", "#d4145a"]),
  chosen: "#0b6fd6",
  others: 0.5,
  power: 0.5,
  length: 2,
  close: 0.5,
});

/** The exchange of a run recorded for a field (its declaration), or null: the first that names it. */
export function exchangeOfField(run, fieldId) {
  return exchangesOf(run).find((track) => track.field_id === fieldId) ?? null;
}

/** The middle of a list of numbers (the mean of the two middles of an even list), or 0 for none. */
export function middleOf(values) {
  const sorted = [...values].sort((a, b) => a - b), n = sorted.length;
  return n ? (n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2) : 0;
}

/**
 * Sums by cell written into an array of the grid's cells (the reader's cell numbers are the array's places, x fastest),
 * signed so that what moves the way the track's `positive` says is positive; the array zeroed first. Returns the most.
 */
export function writeSums(found, into) {
  into.fill(0);
  let most = 0;
  if (found?.status !== "summed") return 0;
  for (let k = 0; k < found.cells.length; k += 1) {
    const cell = found.cells[k];
    if (cell < into.length) into[cell] += found.amounts[k];
  }
  for (const value of into) if (value > most) most = value;
  return most;
}

export class EatenCells {
  constructor(guest, track, series) {
    this.guest = guest;
    this.run = guest.run;
    this.track = track;
    this.saved = null; // the exchange's saved times, once read
    exchangeTimes({ series }, this.run, track).then(
      (saved) => ((this.saved = saved), this.guest.onRead?.()),
      () => ((this.saved = { times: new Float64Array(0) }), this.guest.onRead?.())
    );
    this.grid = null; // the grid the textures are of (level 0 of the epoch's)
    this.all = null; // every body's sums: { texture, data }
    this.own = null; // the chosen body's sums
    this.key = null; // what the textures hold
    this.reading = null; // a read in flight
    this.ends = null; // the scales: { group, body, own, key }
    this.endsKey = null;
    this.endsReading = null;
    this.state = { status: "loading", reason: "Its saved times are being read." };
  }

  /** The stretch (from, to] at a time: the last `length` seconds, or the whole run so far. */
  stretchAt(time, choice) {
    return { from: choice.stretch === "all" ? this.run.start - 1 : time - choice.length, to: time };
  }

  /** The grid's textures, made again only where the grid changed. */
  textures(grid) {
    if (grid === this.grid && this.all) return;
    for (const one of [this.all, this.own]) one?.texture.dispose();
    this.grid = grid;
    const [nx, ny, nz] = grid.shape, make = () => {
      const data = new Float32Array(nx * ny * nz), texture = new T.Data3DTexture(data, nx, ny, nz);
      texture.format = T.RedFormat;
      texture.type = T.FloatType;
      texture.minFilter = texture.magFilter = T.NearestFilter;
      texture.unpackAlignment = 1;
      texture.generateMipmaps = false;
      texture.needsUpdate = true;
      return { texture, data };
    };
    this.all = make();
    this.own = make();
    this.key = null;
  }

  /**
   * Bring the textures to the playhead (FieldGuest.takeEaten: each frame the way is drawn, and a body chosen at rest): the
   * stretch's rows found among the saved times; where they are the rows held, nothing; where the reader holds them,
   * summed and written; where it does not, read (the cloud waits, said), and `onRead` once read. `choice`: { stretch,
   * length, chosen, member } (the chosen body's id or null; the member's place, for a field that lists members). Returns
   * the state: { status: "drawn" | "loading" | "none", reason }.
   */
  update(time, epoch, choice) {
    if (!this.saved) return (this.state = { status: "loading", reason: "Its saved times are being read." });
    if (!epoch?.grid) return (this.state = { status: "none", reason: "The field has no grid at this time." });
    this.textures(epoch.grid);
    this.readEnds(choice);
    const { from, to } = this.stretchAt(time, choice), [first, last] = stretchRows(this.saved.times, from, to);
    const member = choice.member ?? 0, key = `${first},${last}|${choice.stretch}|${choice.chosen ?? ""}|${member}`;
    if (key === this.key) return this.state;
    const id = this.track.track_id, need = this.run.exchangeNeeds(id, from, to);
    if (need.status === "exchange" && need.bytes > 0) {
      this.state = { status: "loading", reason: "Its rows are being read." };
      this.reading ??= this.run.prepareExchange(id, from, to).finally(() => ((this.reading = null), this.guest.onRead?.()));
      return this.state;
    }
    const every = this.run.exchangeCells(id, from, to, { member });
    if (every.status === "loading") return (this.state = { status: "loading", reason: "Its rows are being read." });
    if (every.status !== "summed") return (this.state = { status: "none", reason: every.reason ?? every.why ?? every.status });
    writeSums(every, this.all.data);
    this.all.texture.needsUpdate = true;
    if (choice.chosen) {
      const mine = this.run.exchangeCells(id, from, to, { entity: choice.chosen, member });
      writeSums(mine.status === "summed" ? mine : null, this.own.data);
    } else this.own.data.fill(0);
    this.own.texture.needsUpdate = true;
    this.key = key;
    this.state = { status: this.ends ? "drawn" : "loading", reason: this.ends ? null : "Its scale is being read.", from, to, rows: Math.max(0, last - first + 1) };
    return this.state;
  }

  /**
   * The scales, read once for the stretch's kind and length, the member and the body chosen, after the first picture: the most any
   * cell takes over any such stretch ending at a saved time (or over the whole run), every body together (`group`); each
   * body's own most so, their middle (`body`), the scale one body's track is seen on; and the chosen body's own (`own`).
   * Bodies a population lists, never named one by one, have no `body` scale: the group's stands for it, said.
   */
  readEnds(choice) {
    const member = choice.member ?? 0, key = `${choice.stretch}|${choice.stretch === "all" ? "" : choice.length}|${choice.chosen ?? ""}|${member}`;
    if (key === this.endsKey) return;
    this.endsKey = key;
    this.ends = null;
    const run = this.run, id = this.track.track_id, times = this.saved.times, end = times.length ? times[times.length - 1] : run.end;
    const stretches = choice.stretch === "all" ? [[run.start - 1, end]] : Array.from(times, (t) => [t - choice.length, t]);
    const bodies = Array.isArray(this.track.entity_ids) ? this.track.entity_ids : [];
    const mostOf = (entity) => {
      let most = 0;
      for (const [from, to] of stretches) {
        const found = run.exchangeCells(id, from, to, entity ? { entity, member } : { member });
        if (found.status === "summed") {
          const sums = new Map();
          for (let k = 0; k < found.cells.length; k += 1) sums.set(found.cells[k], (sums.get(found.cells[k]) ?? 0) + found.amounts[k]);
          for (const value of sums.values()) if (value > most) most = value;
        }
      }
      return most;
    };
    this.endsReading = (async () => {
      await run.prepareExchange(id, run.start - 1, end);
      const group = mostOf(null);
      const each = [];
      for (const body of bodies) {
        each.push(mostOf(body));
        await new Promise((resolve) => setTimeout(resolve, 0)); // a body at a time: the frames go on meanwhile
        if (this.endsKey !== key) return;
      }
      const own = choice.chosen ? mostOf(choice.chosen) : null;
      if (this.endsKey !== key) return;
      this.ends = { group: group || 1, body: middleOf(each) || group || 1, own: own || null, bodies: each.length, key };
      this.key = null; // drawn again with its scale
    })()
      .catch(() => {
        if (this.endsKey === key) this.ends = { group: 1, body: 1, own: null, bodies: 0, key, unread: true };
      })
      .finally(() => {
        if (this.endsKey === key) this.endsReading = null;
        this.guest.onRead?.();
        // Drawn with its scale now, whether or not a frame follows (a body chosen at rest: nothing else draws).
        this.guest.takeEaten?.();
        queueMicrotask(() => this.guest.onSaid?.());
      });
  }

  dispose() {
    for (const one of [this.all, this.own]) one?.texture.dispose();
  }
}
