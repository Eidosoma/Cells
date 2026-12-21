// What bodies took from a field and gave to it, drawn in the spatial replay's view (revision 2.0;
// docs/spatial_replay_v2/FIELDS.md, "An exchange between bodies and a field", "How the view would draw it" and "What the
// view must never draw"; VIEWER_AND_PACKAGER.md, section 16).
//
//   ExchangeChoice  the lens's one: which exchange is drawn (`exchange=` in the page's address), over which stretch of
//                   time (the whole run so far, or the last stretch before the playhead, of a length set on the card),
//                   whose (every body together, or one body: its own share), which member of a field that lists members,
//                   the scale every arm shares, and each arm's ExchangeGuest
//   ExchangeGuest   one arm's marks: one mark on each cell (or node) the reader says the bodies met over the stretch, in
//                   the colour of its summed amount, signed as recorded; one draw however many cells
//
// What a mark is, and is not. A mark stands on a cell the reader names (`run.exchangeCells`) for the stretch (from, to]:
// the sum of the amounts of the saved rows whose times lie in it, signed as the track's `positive` says, a cell's slots of
// one body added, and every body's shares added only where every body is asked for. Nothing is drawn between two saved
// rows: as the playhead moves between them the stretch holds the same rows and the picture does not change; no amount is
// spread over the time between two rows, and none is taken out of the field's values. A cell the reader does not name has
// no mark, a slot not used among them; a cell it names whose sum is 0 has one, in the scale's middle. A mark's size is
// the picture's own: a cube, each side a third of its cell's smallest side, at its cell's middle, the same for every mark
// whatever the cell's shape, so that the bodies among the cells are seen between the marks (VIEWER_AND_PACKAGER.md,
// section 19.12; near two thirds of each side before, which walled them in, and on a cell five times as deep as it is
// wide stood as a column).
//
// What a frame costs: a search among the exchange's saved times for the first and the last row of the stretch (about
// twenty steps), and, where they are the rows the marks hold, nothing more: no reader call and nothing made. Where they
// changed, the reader sums the rows (its answer two typed arrays) and the marks' two buffers are written once.

import * as T from "../three.js";
import { Ramp } from "../replay/ramp.js";
import { divergingStops } from "./spatial_colour.js";
import { gridBox, valueOffset } from "./spatial_field_grid.js";
import { number } from "./spatial_words.js";

/** The reader's budget for what an exchange's stretch reads, in bytes (contract.js: grid_limits.held). */
export const EXCHANGE_BUDGET = 256 * 1024 * 1024;
/** A mark's side, as a share of its cell's (of the spacing between nodes, for a grid of nodes). */
export const MARK = 1 / 3;
const noRaycast = () => {};

/** The exchanges a run declares that its reader can read: their declarations, as the package gives them. */
export function exchangesOf(run) {
  return (run.view?.tracks ?? []).filter((track) => track.kind === "exchange" && run.exchangeNeeds?.(track.track_id, run.start, run.start)?.status !== "unavailable");
}

/** The bodies of an exchange: its entities' ids, or null for a population's members (never listed one by one). */
const bodiesOf = (track) => (Array.isArray(track.entity_ids) ? track.entity_ids : null);

/** Whether `id` is a body of the exchange: one of its entities, or a member of its population. */
export function exchangesWith(track, id) {
  if (!id) return false;
  if (track.population_id) return String(id).startsWith(`${track.population_id}:`);
  return bodiesOf(track).includes(id);
}

/** Which way a positive amount moves, in words: "taken from the field" or "given to the field". */
export const positiveWay = (track) => (track.amount.positive === "from_field" ? "taken from the field" : "given to the field");
/** Which way a signed amount moved, in words. */
export function wayOf(track, amount) {
  if (amount === 0) return "nothing moved";
  const fromField = (amount > 0) === (track.amount.positive === "from_field");
  return fromField ? "taken from the field" : "given to the field";
}

/**
 * An exchange's saved times, read once for each run and track (the stream's segments the exchange has entries in, one
 * after another): { times: Float64Array, segs: Int32Array (each segment's first row, and the count), limits }. No call of
 * the reader gives them (asked: `run.exchangeTimes`): read here as the charts read a stream's times.
 */
const TIMES = new WeakMap();
export function exchangeTimes(view, run, track) {
  if (!TIMES.has(run)) TIMES.set(run, new Map());
  const held = TIMES.get(run);
  if (!held.has(track.track_id)) {
    const ids = new Set((track.segments ?? []).map((segment) => segment.segment_id));
    const segments = (run.streams.get(track.stream_id)?.segments ?? []).filter((segment) => ids.has(segment.id));
    held.set(
      track.track_id,
      (segments.length ? view.series.timesOf(run, segments) : Promise.resolve(new Float64Array(0))).then((times) => {
        const segs = new Int32Array(segments.length + 1), limits = new Uint8Array(segments.length);
        segments.forEach((segment, g) => ((segs[g + 1] = segs[g] + segment.rows), (limits[g] = segment.leftLimit ? 1 : 0)));
        return { times, segs, limits };
      })
    );
  }
  return held.get(track.track_id);
}

/** The first row whose time is past `from`, and the last at or before `to`, in times sorted segment after segment. */
export function stretchRows(times, from, to) {
  let low = 0, high = times.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (times[middle] > from) high = middle;
    else low = middle + 1;
  }
  const first = low;
  (low = 0), (high = times.length);
  while (low < high) {
    const middle = (low + high) >> 1;
    if (times[middle] > to) high = middle;
    else low = middle + 1;
  }
  return [first, low - 1];
}

/** The place of a cell's mark in the field's frame: a cell's middle, or a node itself. */
export function markPlace(grid, cell, out) {
  const [nx, ny] = grid.shape, i = cell % nx, j = Math.floor(cell / nx) % ny, k = Math.floor(cell / (nx * ny)), half = valueOffset(grid);
  out[0] = grid.low[0] + (i + half) * grid.spacing[0];
  out[1] = grid.low[1] + (j + half) * grid.spacing[1];
  out[2] = grid.low[2] + (k + half) * grid.spacing[2];
  return out;
}

export class ExchangeGuest {
  constructor(choice, run, track) {
    this.choice = choice;
    this.run = run;
    this.track = track;
    this.field = run.fields.get(track.field_id) ?? null;
    this.group = new T.Group();
    this.group.name = `exchange:${track.track_id}`;
    this.material = new T.MeshBasicMaterial({ color: 0xffffff, toneMapped: false });
    this.mesh = null; // the marks: one InstancedMesh, made again only where it must hold more than it can
    this.capacity = 0;
    this.saved = null; // the exchange's saved times, once read: { times, segs, limits }
    exchangeTimes(choice.view, run, track).then(
      (saved) => ((this.saved = saved), this.onRead?.()),
      (error) => ((this.saved = { times: new Float64Array(0), segs: new Int32Array(1), limits: new Uint8Array(0), note: String(error?.says || error?.message || error) }), this.onRead?.())
    );
    this.want = { status: "times", first: -1, last: -1, from: 0, to: 0, whose: null, member: null, ends: null, key: null };
    this.key = null; // what the marks hold
    this.reading = null; // the one read in flight: { key, promise, stop }
    this.queue = Promise.resolve(); // every read of this exchange in this run, one after another (serial)
    this.after = null;
    this.lastRead = null; // the last read's want and answer, a cancelled one never kept
    this.state = { status: "none", why: null, reason: null };
    this.cells = null; // the reader's answer the marks hold: { cells, amounts, epoch_id, rows }
    this.grid = null;
    this.base = [0, 0, 0];
    this.pose = { position: new T.Vector3(), quaternion: new T.Quaternion() };
    this.at = [0, 0, 0];
    this.rgb = [0, 0, 0];
    this.colour = new T.Color();
  }

  /**
   * The stretch the playhead wants (from, to] and the rows it holds, by the choice's stretch and length; or `times`
   * while the exchange's saved times are read. Written in place: nothing is made at a frame where the rows, whose and
   * member are those of the last want.
   */
  wantAt(time) {
    const want = this.want, choice = this.choice;
    if (!this.saved) return ((want.status = "times"), want);
    const from = choice.stretch === "last" ? time - choice.lengthOf() : this.run.start - 1, to = time;
    const [first, last] = stretchRows(this.saved.times, from, to);
    want.from = from;
    want.to = to;
    if (want.status === "rows" && want.first === first && want.last === last && want.whose === choice.whose && want.member === choice.member && want.ends === choice.ends) return want;
    Object.assign(want, { status: "rows", first, last, whose: choice.whose, member: choice.member, ends: choice.ends, key: `${first},${last}|${choice.whose ?? ""}|${choice.member ?? ""}|${choice.ends?.most ?? ""}` });
    return want;
  }

  /** The reader's sums for the want: every body's, or one body's own share. */
  asked(want) {
    return this.run.exchangeCells(this.track.track_id, want.from, want.to, { entity: want.whose, member: this.memberPlace(want.member) });
  }

  memberPlace(member) {
    const members = this.field?.quantity?.members;
    return members ? Math.max(0, members.findIndex((one) => one.member_id === member)) : 0;
  }

  /**
   * Ask for what the marks need at a time (the lens's `show`): where the rows of the stretch are not held, the read is
   * asked for, and once done `onRead`. What it needs is put in `keep`. Nothing waits for it: the bodies are placed at every
   * frame, and the marks stand down meanwhile, said "being read" (place). Returns whether a read is asked for or awaited.
   */
  asks(time, side, keep) {
    const want = this.wantAt(time);
    if (want.status === "times") return true;
    if (!this.choice.ends) return true; // the scale every arm shares is being read
    if (want.key === this.key) return false;
    if (this.lastRead?.key === want.key && this.lastRead.result?.status !== "read") return false; // refused: said, not waited for
    const need = this.run.exchangeNeeds(this.track.track_id, want.from, want.to);
    if (need.status === "exchange") for (const name of need.resources) keep.add(name);
    if (need.status === "exchange" && need.bytes === 0) return false;
    if (need.status !== "exchange" && need.status !== "loading") return false;
    this.request(want).then(() => this.onRead?.());
    return true;
  }

  /**
   * Run a read of the exchange after every read asked before it ends, the marks' and the scale's and a body's chart's
   * alike: what one read keeps is never let go by another while it is read, and a read's sums are summed before the next
   * read begins. Resolves to what `read` resolves to.
   */
  serial(read) {
    const done = this.queue.then(read, read);
    this.queue = done.catch(() => {});
    return done;
  }

  /**
   * Ask the reader for what a want needs (prepareExchange, within the budget): one read at a time; a newer want stops the
   * one in flight by its signal (nothing it reads late is kept) and is read once it has stopped. The want of a stopped
   * read asked for again is read again once it has stopped, and the newer want is not read: a stopped read is no read of
   * it, and the want it was stopped for is wanted no more (finding 9 of the review of 20 December 2026).
   */
  request(want) {
    const key = want.key, from = want.from, to = want.to;
    if (this.reading) {
      if (this.reading.key !== key) {
        this.after = { key, from, to };
        this.reading.stop.abort();
      } else if (this.reading.stop.signal.aborted) this.after = { key, from, to };
      return this.reading.promise;
    }
    const stop = new AbortController();
    const promise = this
      .serial(() => {
        if (stop.signal.aborted) return { status: "cancelled" };
        // What the last read asked to keep is let go before another is read: never while a read is in flight (serial).
        this.run.releaseExchange(this.track.track_id, { budget: EXCHANGE_BUDGET });
        return this.run.prepareExchange(this.track.track_id, from, to, { budget: EXCHANGE_BUDGET, signal: stop.signal });
      })
      .catch((error) => ({ status: "failed", reason: String(error?.message || error) }))
      .then((result) => {
        this.reading = null;
        if (result?.status !== "cancelled") this.lastRead = { key, result };
        const next = this.after;
        this.after = null;
        return next ? this.request(next) : result;
      });
    this.reading = { key, promise, stop };
    return promise;
  }

  /**
   * Place at a time: the marks of the playhead's own stretch, where the reader holds its rows; none, and the look of being
   * read, where it does not (another stretch's marks are never drawn as this one's); the group where the field's frame
   * and the picture's origin put it, at the scene's scale.
   */
  place(time, side, origin, scene) {
    const want = this.wantAt(time);
    if (want.status !== "rows" || !this.choice.ends) this.hide("loading", want.status === "times" ? "Its saved times are being read." : "The scale both runs share is being read.");
    else if (want.key !== this.key) this.draw(want);
    if (this.grid) this.carry(time, side, origin, scene);
  }

  hide(status, reason, why = null) {
    if (this.mesh) this.mesh.visible = false;
    this.key = null;
    this.state = { status, why, reason, from: this.want.from, to: this.want.to };
  }

  /** The reader's sums for the want, drawn: or why none. */
  draw(want) {
    const found = this.asked(want);
    if (found.status === "loading") {
      const ended = this.lastRead?.key === want.key;
      if (ended && this.lastRead.result?.status !== "read") return this.hide("none", `The reader could not read it: ${this.lastRead.result.status === "over_budget" ? `this stretch needs ${number(this.lastRead.result.bytes / 1048576)} MiB, past its budget of ${number(this.lastRead.result.budget / 1048576)} MiB` : (this.lastRead.result.reason ?? this.lastRead.result.status)}.`, this.lastRead.result.status);
      if (ended) return this.hide("none", "The reader read what this stretch needs and still gives no sums.", "unread");
      this.hide("loading", "Being read.");
      this.request(want).then(() => this.onRead?.());
      return;
    }
    if (found.status !== "summed") return this.hide("none", found.why === "epochs" ? "The stretch holds saved rows of two of the field's grids, whose cells are numbered apart: no mark is drawn over it. A shorter stretch, or one in one grid's time, has marks." : (found.reason ?? "No sums."), found.why ?? found.status);
    const epoch = found.epoch_id ? (this.field?.epochs ?? []).find((item) => item.epoch_id === found.epoch_id) : null;
    if (found.epoch_id && !epoch?.grid) return this.hide("none", `The field has no grid “${found.epoch_id}”.`, "no_grid");
    if (epoch) this.setGrid(epoch.grid);
    this.cells = found;
    this.write(found);
    this.key = want.key;
    this.state = { status: "drawn", why: null, reason: null, from: want.from, to: want.to, first: want.first, last: want.last, cells: found.cells.length, rows: found.rows };
  }

  setGrid(grid) {
    if (this.grid === grid) return;
    this.grid = grid;
    const box = gridBox(grid);
    this.base = [0, 1, 2].map((a) => (box.low[a] + box.high[a]) / 2);
  }

  /** The marks' two buffers written from the reader's answer: each cell's place and the colour of its sum. */
  write(found) {
    const n = found.cells.length, grid = this.grid;
    if (!this.mesh || n > this.capacity) {
      this.mesh?.removeFromParent();
      this.mesh?.dispose();
      this.capacity = Math.max(64, n, 2 * this.capacity);
      const box = new T.BoxGeometry(1, 1, 1);
      this.mesh = new T.InstancedMesh(box, this.material, this.capacity);
      this.mesh.instanceColor = new T.InstancedBufferAttribute(new Float32Array(3 * this.capacity), 3);
      this.mesh.raycast = noRaycast; // a mark is no part of the run to choose
      this.mesh.frustumCulled = false; // moved with its group at each frame: drawn wherever it is
      this.mesh.name = "exchange-marks";
      this.group.add(this.mesh);
    }
    const matrix = this.mesh.instanceMatrix.array, side = grid ? Math.min(...grid.spacing) * MARK : 1, size = [side, side, side], at = this.at;
    for (let k = 0; k < n; k += 1) {
      markPlace(grid, found.cells[k], at);
      const o = 16 * k;
      matrix[o] = size[0];
      matrix[o + 1] = matrix[o + 2] = matrix[o + 3] = matrix[o + 4] = 0;
      matrix[o + 5] = size[1];
      matrix[o + 6] = matrix[o + 7] = matrix[o + 8] = matrix[o + 9] = 0;
      matrix[o + 10] = size[2];
      matrix[o + 11] = 0;
      matrix[o + 12] = at[0] - this.base[0];
      matrix[o + 13] = at[1] - this.base[1];
      matrix[o + 14] = at[2] - this.base[2];
      matrix[o + 15] = 1;
    }
    this.mesh.count = n;
    this.mesh.instanceMatrix.needsUpdate = true;
    this.paint();
    this.mesh.visible = n > 0;
  }

  /** Each mark's colour: its sum's, on the scale every arm shares (the colour of a value as the legend writes it, made linear). */
  paint() {
    if (!this.mesh || !this.cells) return;
    const found = this.cells, colours = this.mesh.instanceColor.array, scale = this.choice.scale();
    for (let k = 0; k < found.cells.length; k += 1) {
      scale.at(found.amounts[k], this.rgb);
      this.colour.setRGB(this.rgb[0], this.rgb[1], this.rgb[2], T.SRGBColorSpace);
      colours[3 * k] = this.colour.r;
      colours[3 * k + 1] = this.colour.g;
      colours[3 * k + 2] = this.colour.b;
    }
    this.mesh.instanceColor.needsUpdate = true;
  }

  /**
   * The group where the field's frame and the picture's origin put the grid's middle, at the scene's scale (as
   * FieldGuest.place). The field's frame is the scene's, read as the scene reads every frame it places (ArmScene.frameOf).
   */
  carry(time, side, origin, scene) {
    const frame = this.field && this.field.frame_id !== "world" ? scene.frameOf(this.field.frame_id, time, side) : null, group = this.group;
    group.visible = !frame || frame.available;
    if (frame && !frame.available) return;
    const scale = scene.scale, base = this.base;
    const turn = frame ? this.pose.quaternion.set(frame.orientation[0], frame.orientation[1], frame.orientation[2], frame.orientation[3]) : this.pose.quaternion.identity();
    const at = this.pose.position.set(base[0], base[1], base[2]).applyQuaternion(turn);
    if (frame) (at.x += frame.position[0]), (at.y += frame.position[1]), (at.z += frame.position[2]);
    group.quaternion.copy(turn);
    group.scale.setScalar(scale);
    group.position.set((at.x - origin[0]) * scale, (at.y - origin[1]) * scale, (at.z - origin[2]) * scale);
  }

  fit() {
    return false;
  }

  /** The room the marks are drawn in across the arms' row, in the picture: [left, right], or null for no bound. */
  setRoom(room) {
    this.material.clippingPlanes = room ? [new T.Plane(new T.Vector3(1, 0, 0), -room[0]), new T.Plane(new T.Vector3(-1, 0, 0), room[1])] : null;
    this.material.needsUpdate = true;
  }

  /** A mark's colour as drawn, and its place in the field's frame, for a check: { cell, amount, place, colour } or null. */
  markOf(cell) {
    const k = this.cells ? this.cells.cells.indexOf(cell) : -1;
    if (k < 0 || !this.mesh?.visible) return null;
    const c = this.mesh.instanceColor.array;
    return { cell, amount: this.cells.amounts[k], place: markPlace(this.grid, cell, [0, 0, 0]), linear: [c[3 * k], c[3 * k + 1], c[3 * k + 2]] };
  }

  dispose() {
    this.reading?.stop.abort();
    this.group.removeFromParent();
    this.mesh?.dispose();
    this.material.dispose();
    this.run.releaseExchange?.(this.track.track_id);
  }
}

/** The marks' styles: the legend's swatch, and what a body's card and the run's card say of the exchange. */
export const EXCHANGE_STYLES = `
.swatch-sp-exchange{border-radius:2px;background:transparent;box-shadow:inset 0 0 0 2px var(--fg)}
.sp-exchange-card{margin:8px 0 2px}
.sp-exchange-card h4{margin:0 0 4px;font-size:12.5px}
.sp-exchange-total{margin:0 0 4px;font-size:12px;line-height:1.4}
.sp-exchange-chart{margin:0}
.sp-exchange-now{margin:2px 0 0;font-size:11.5px;line-height:1.4;color:var(--muted)}
.sp-exchange-length{width:5.5em}
`;

/** What the page's address says of an exchange, read: { id, length, whose, member }, or null. */
export function parseExchange(text) {
  const [id, ...words] = String(text ?? "").split(";");
  if (!id) return null;
  const out = { id, length: null, whose: null, member: null };
  for (const word of words) {
    const [key, ...rest] = word.split("="), value = rest.join("=");
    if (key === "last" && Number(value) > 0) out.length = Number(value);
    if (key === "whose" && value) out.whose = value;
    if (key === "member" && value) out.member = value;
  }
  return out;
}

export class ExchangeChoice {
  constructor(view) {
    this.view = view;
    this.id = null; // the exchange drawn, by its track's id
    this.stretch = "sofar"; // "sofar": the whole run so far; "last": the last stretch before the playhead
    this.length = null; // the last stretch's length in seconds (null: a quarter of the run)
    this.whose = null; // null: every body together; or one body's id (an entity's, or a member's)
    this.member = null; // the member of a field that lists members (null: its first)
    this.guests = new Map(); // a run -> its ExchangeGuest
    this.wanted = null; // asked for before the runs were read (the page's address)
    this.refusal = null;
    this.hinted = null; // what of a package's hint for it is left out for a run shown (spatial_hints.js): { id, notes }, until chosen again
    this.ends = null; // the scale every arm shares: { most, key }, read from the whole run (readEnds)
    this.endsKey = null;
    this.reading = 0;
    this.totals = new Set(); // the body's cards' totals shown: { arm, body, element, key }, said again where the stretch changes
  }

  /** The exchanges of the runs shown: [{ id, label, unit, positive, field, population }], each once, by its track's id. */
  offered() {
    const out = new Map();
    for (const arm of this.view.arms) for (const track of exchangesOf(arm.run)) if (!out.has(track.track_id)) out.set(track.track_id, { id: track.track_id, label: track.label ?? track.track_id, unit: track.amount.unit, positive: track.amount.positive, field: track.field_id, population: track.population_id ?? null, bodies: bodiesOf(track) });
    return [...out.values()];
  }

  trackOf(arm) {
    return this.id ? (exchangesOf(arm.run).find((track) => track.track_id === this.id) ?? null) : null;
  }

  /** The last stretch's length: the visitor's, or a quarter of the first run shown. */
  lengthOf() {
    if (this.length) return this.length;
    const run = this.view.arms[0]?.run;
    return run ? (run.end - run.start) / 4 : 1;
  }

  /** Draw an exchange (its id, with its stretch, whose and member), or none (null). Asked before the runs are read, it is taken up once they are. */
  choose(asked, ready = Boolean(this.view.built)) {
    const wanted = typeof asked === "string" ? parseExchange(asked) : asked;
    if (!ready) {
      this.wanted = wanted;
      return false;
    }
    const before = this.address(), said = this.refusal;
    this.refusal = null;
    this.hinted = null;
    if (!wanted) this.id = null;
    else if (!this.offered().some((item) => item.id === wanted.id)) {
      this.refusal = `No exchange is drawn: the runs shown have no readable exchange “${wanted.id}”.`;
      this.id = null;
    } else {
      this.id = wanted.id;
      if (wanted.length !== undefined) (this.stretch = wanted.length ? "last" : "sofar"), (this.length = wanted.length || this.length);
      if (wanted.whose !== undefined) this.whose = wanted.whose;
      if (wanted.member !== undefined) this.member = wanted.member;
    }
    for (const run of [...this.guests.keys()]) if (!this.id || this.guests.get(run).track.track_id !== this.id) this.drop(run);
    this.readEnds();
    return this.address() !== before || this.refusal !== said;
  }

  settle() {
    const wanted = this.wanted ?? (this.id ? { id: this.id, length: this.stretch === "last" ? this.length : null, whose: this.whose, member: this.member } : null);
    this.wanted = null;
    for (const run of [...this.guests.keys()]) if (!this.view.arms.some((arm) => arm.run === run)) this.drop(run);
    this.id = null;
    this.endsKey = null;
    if (wanted) this.choose(wanted, true);
  }

  /** An arm's guest, where it records the exchange drawn: made once and kept while its run is shown. */
  of(arm) {
    const track = this.trackOf(arm);
    if (!track) return null;
    if (!this.guests.has(arm.run)) {
      const guest = new ExchangeGuest(this, arm.run, track);
      guest.onRead = () => this.view.exchangeRead?.();
      this.guests.set(arm.run, guest);
    }
    return this.guests.get(arm.run);
  }

  drop(run) {
    this.guests.get(run)?.dispose();
    this.guests.delete(run);
  }

  /** The stretch, whose or the member changed: the marks are drawn again at the next placing (and the scale read again). */
  set({ stretch, length, whose, member } = {}) {
    if (stretch !== undefined) this.stretch = stretch === "last" ? "last" : "sofar";
    if (length !== undefined && length > 0) this.length = length;
    if (whose !== undefined) this.whose = whose || null;
    if (member !== undefined) this.member = member || null;
    this.readEnds();
  }

  /**
   * The scale every arm shares: as far each way from zero as the largest sum of any one cell over the whole run, for what
   * is shown (every body together, or the one body; the member), in every arm; read once for each of those, and kept as
   * play goes on. A stretch's sum past it is drawn at its end's colour, and the legend says how many there are.
   */
  readEnds() {
    const key = this.id ? `${this.id}|${this.whose ?? ""}|${this.member ?? ""}|${this.view.arms.map((arm) => arm.run.id).join(",")}` : null;
    if (key === this.endsKey) return;
    this.endsKey = key;
    this.ends = null;
    if (!key) return;
    this.reading += 1;
    const arms = this.view.arms.filter((arm) => this.trackOf(arm));
    Promise.all(
      arms.map(async (arm) => {
        const run = arm.run, guest = this.of(arm), from = run.start - 1, to = run.end, whose = this.whose, member = guest.memberPlace(this.member);
        // In the guest's one queue: the whole run read and summed before any other read of it lets go of what it keeps.
        return guest.serial(async () => {
          run.releaseExchange(this.id, { budget: EXCHANGE_BUDGET });
          const read = await run.prepareExchange(this.id, from, to, { budget: EXCHANGE_BUDGET });
          if (read.status !== "read") return { most: 0, note: `${arm.label}: ${read.status === "over_budget" ? `the whole run needs ${number(read.bytes / 1048576)} MiB, past the reader's budget` : (read.reason ?? read.status)}` };
          const found = run.exchangeCells(this.id, from, to, { entity: whose, member });
          let most = 0;
          if (found.status === "summed") for (const amount of found.amounts) most = Math.max(most, Math.abs(amount));
          return { most, note: found.status === "summed" ? null : `${arm.label}: ${found.reason ?? found.status}` };
        });
      })
    )
      .then((each) => {
        if (this.endsKey !== key) return;
        const most = Math.max(0, ...each.map((one) => one.most));
        this.ends = { most: most || 1, empty: most === 0, notes: each.map((one) => one.note).filter(Boolean), key };
        this.ramp = null;
        for (const guest of this.guests.values()) guest.key = null;
      })
      .catch((error) => {
        if (this.endsKey === key) this.ends = { most: 1, empty: true, notes: [String(error?.message || error)], key };
      })
      .finally(() => {
        this.reading -= 1;
        this.view.exchangeRead?.();
      });
  }

  /** The scale: two hues about a neutral middle at zero, as far each way as `ends.most`. { at(value, out), legend }. */
  scale() {
    const dark = Boolean(this.view.stage?.palette?.dark), most = this.ends?.most ?? 1;
    if (!this.ramp || this.ramp.dark !== dark || this.ramp.most !== most) {
      const ramp = new Ramp(divergingStops(dark));
      this.ramp = { dark, most, ramp, at: (value, out) => ramp.at(0.5 + Math.max(-1, Math.min(1, value / most)) / 2, out) };
    }
    return this.ramp;
  }

  setTheme() {
    this.ramp = null;
    for (const guest of this.guests.values()) guest.paint();
  }

  /** Whether a read for the marks or the scale is under way: the lens is not at rest until none is. */
  get busy() {
    return this.reading > 0 || [...this.guests.values()].some((guest) => guest.reading);
  }

  /** What the page's address carries: "<id>", with ";last=<seconds>", ";whose=<id>" and ";member=<id>" where they are not the view's own. */
  address() {
    if (!this.id) return null;
    return [this.id, this.stretch === "last" ? `last=${this.length ?? this.lengthOf()}` : null, this.whose ? `whose=${this.whose}` : null, this.member ? `member=${this.member}` : null].filter(Boolean).join(";");
  }

  /** Whose marks are drawn, in words: every body together, or one body's own share. */
  whoseWords(run) {
    if (!this.whose) return "every body together";
    const label = run?.entities.get(this.whose)?.label ?? this.whose;
    return `${label}'s own share`;
  }

  /** The stretch drawn, in words. */
  stretchWords() {
    return this.stretch === "last" ? `the last ${number(this.lengthOf())} s before the playhead` : "the whole run so far";
  }

  /**
   * What the legend says of the marks drawn: { scale, items, notes }, or null where none is. The scale is the amount's,
   * in its own unit, centred on zero, which says which way is taking and which is giving.
   */
  legend() {
    const shown = this.view.arms.map((arm) => ({ arm, guest: this.trackOf(arm) ? this.of(arm) : null })).filter((item) => item.guest);
    if (!this.id || !shown.length) return null;
    const track = shown[0].guest.track, unit = track.amount.unit, most = this.ends?.most ?? null, scale = this.scale();
    const sign = track.amount.positive === "from_field" ? "positive: taken from the field; negative: given to it" : "positive: given to the field; negative: taken from it";
    const states = shown.map(({ arm, guest }) => ({ arm, state: guest.state }));
    const loading = states.some(({ state }) => state.status === "loading"), past = most === null ? 0 : shown.reduce((sum, { guest }) => sum + (guest.key && guest.cells ? guest.cells.amounts.filter((amount) => Math.abs(amount) > most).length : 0), 0);
    const left = track.amount.positive === "from_field" ? "given" : "taken", right = track.amount.positive === "from_field" ? "taken" : "given";
    return {
      scale: most === null ? null : { label: track.label ?? track.track_id, unit, gradient: scale.ramp.css(), ticks: [{ at: 0, text: `${number(-most)} (${left})` }, { at: 0.5, text: "0" }, { at: 1, text: `${number(most)} (${right})` }], marks: [], said: `What moved with each cell over ${this.stretchWords()}, ${this.whoseWords(shown[0].arm.run)}: the sum of the saved rows in the stretch, signed as recorded (${sign}). Centred on zero, as far each way as the largest sum of one cell over the whole run${this.view.arms.length > 1 ? ", in either run" : ""}.${past ? ` ${past} cell${past === 1 ? "" : "s"} past it, drawn at its end's colour.` : ""}` },
      items: [{ label: loading ? "Marks: being read" : "A mark: what moved with a cell", swatch: "sp-exchange", passive: true }],
      notes: [
        "A mark is drawn on each cell the run records a body took from or gave to in the stretch, and nowhere else; nothing is drawn between two saved rows, and nothing is taken from the field's values.",
        "A mark's size is the picture's own: a cube a third of its cell's smallest side, the same for every mark, so that the bodies are seen among them; it is no amount.",
        ...states.filter(({ state }) => state.status === "none").map(({ arm, state }) => `${this.view.arms.length > 1 ? `${arm.label}: ` : ""}no marks: ${state.reason}`),
        ...(this.ends?.notes ?? []),
      ],
    };
  }

  /**
   * What a body took over the stretch, for its card: the reader's total (`exchangeTotals`), with the unit and the way, said
   * again in place wherever the stretch's rows change; and a chart of each saved row's own amount at its saved time, as
   * marks, never joined. An element, or null where the exchange drawn does not record the body.
   */
  cardFor(arm, body) {
    const track = this.trackOf(arm);
    if (!track || !exchangesWith(track, body)) return null;
    const doc = this.view.document ?? globalThis.document;
    const element = doc.createElement("p");
    element.className = "sp-exchange-total";
    element.setAttribute("role", "status");
    const held = { arm, body, element, key: null, said: false };
    this.totals.add(held);
    this.sayTotal(held);
    return element;
  }

  /**
   * A body's total said again where the stretch's rows changed (nothing made otherwise). `key` is the want whose total
   * the words give, and none while they say anything else (being read, or why not): a stretch returned to says its total
   * again, never the "being read" of another want (finding 9 of the review of 20 December 2026). `said`: a total said
   * once, so that a card taken away is let go.
   */
  sayTotal(held) {
    if (!held.element.isConnected && held.said) return this.totals.delete(held);
    const guest = this.guests.get(held.arm.run), want = guest?.want;
    const say = (words) => ((held.key = null), (held.element.textContent = words));
    if (!guest || want?.status !== "rows") return void say("What it took over the stretch: being read.");
    const key = `${want.key}|${held.body}`;
    if (key === held.key) return;
    const found = held.arm.run.exchangeTotals(this.id, want.from, want.to, { entity: held.body, member: guest.memberPlace(this.member) });
    if (found.status !== "summed") return void say(`What it took over the stretch: ${found.status === "loading" ? "being read" : (found.reason ?? found.status)}.`);
    held.key = key;
    held.said = true;
    const total = found.total ?? 0, unit = guest.track.amount.unit;
    held.element.textContent = `Over ${this.stretchWords()}: ${number(Math.abs(total))} ${unit} ${wayOf(guest.track, total)} (its own share, the reader's total of ${found.rows} saved row${found.rows === 1 ? "" : "s"}: ${number(total)} ${unit}, positive ${positiveWay(guest.track)}).`;
    held.element.dataset.total = String(total);
  }

  /**
   * A body's chart of what it moved: at each saved row's time, that row's own amount (the reader's total over the stretch
   * from the row before to it), as a mark, never joined and never spread between rows. A segment's first row covers no
   * time and has no mark, nor a row outside the body's life, nor a row the body's mask leaves out (the reader read none of
   * its own in the stretch: `rows_read` 0): that is no value, and is never drawn as nought. A row that moved nothing is a
   * mark at nought. A series in the charts' form (src/spatial/series.js), read once for each run, exchange, body and member.
   */
  seriesOf(arm, body) {
    const run = arm.run, track = this.trackOf(arm), key = `${run.id}|${this.id}|${body}|${this.member ?? ""}`;
    this.charted ??= new Map();
    if (!this.charted.has(key)) {
      const guest = this.of(arm);
      this.charted.set(
        key,
        (async () => {
          const saved = await exchangeTimes(this.view, run, track), { times, segs, limits } = saved, n = times.length;
          const life = track.population_id ? await run.lifeOf(body) : null, member = guest.memberPlace(this.member);
          // In the guest's one queue: the whole run read and every row summed before another read lets go of it.
          return guest.serial(async () => {
          run.releaseExchange(this.id, { budget: EXCHANGE_BUDGET });
          const read = await run.prepareExchange(this.id, run.start - 1, run.end, { budget: EXCHANGE_BUDGET });
          const series = { runId: run.id, trackId: `exchange:${this.id}@${body}`, entity: body, member: null, place: -1, n, t: Float64Array.from(times), v: new Float64Array(n), ok: new Uint8Array(n), segs, limits, policies: Array.from({ length: segs.length - 1 }, () => "sample_only"), held: false, sampleOnly: true, note: read.status === "read" ? null : `The reader could not read the exchange: ${read.reason ?? read.status}.` };
          if (read.status !== "read") return series;
          for (let g = 0; g + 1 < segs.length; g += 1) {
            for (let r = segs[g] + 1; r < segs[g + 1]; r += 1) {
              const side = limits[g] && r === segs[g + 1] - 1 ? "before" : "at", t = times[r];
              const alive = track.population_id ? !life || ((life.birth_s === null || (side === "before" ? life.birth_s < t : life.birth_s <= t)) && (life.death_s === null || (side === "before" ? t <= life.death_s : t < life.death_s))) : run.lives(body, t, side);
              if (!alive) continue;
              const found = run.exchangeTotals(this.id, times[r - 1], t, { entity: body, member });
              if (found.status !== "summed") continue;
              series.v[r] = found.total ?? 0;
              // Its own row read (unmasked): a mark, at nought where it moved nothing; masked, no value.
              series.ok[r] = found.rows_read > 0 ? 1 : 0;
            }
          }
          return series;
          });
        })()
      );
    }
    return this.charted.get(key);
  }

  /** The body's chart, for its card: a SpatialChart of `seriesOf`, said to be each saved row's own amount. */
  chartFor(arm, body, SpatialChart) {
    const track = this.trackOf(arm);
    if (!track || !exchangesWith(track, body)) return null;
    const run = arm.run, label = run.entities.get(body)?.label ?? body, unit = track.amount.unit;
    const notes = [`Each saved row's own amount, at its saved time: what ${label} moved since the row before, signed as recorded (positive ${positiveWay(track)}). Marks only: nothing is joined and nothing drawn between rows. A row that moved nothing is a mark at 0; a row its mask leaves out has no mark: it has no value, and is never drawn as 0.`];
    const chartTrack = { id: `exchange:${this.id}`, label: `${track.label ?? track.track_id}: ${label}, row by row`, unit, categories: null, members: null, declared: { quantity: { meaning: notes[0] } } };
    const chart = new SpatialChart({ track: chartTrack, runs: [run], series: { read: () => this.seriesOf(arm, body) }, player: this.view.player, seek: (time) => this.view.seek(time), notes, dark: Boolean(this.view.stage?.palette?.dark) });
    const doc = this.view.document ?? globalThis.document, figure = doc.createElement("figure");
    figure.className = "sp-exchange-chart";
    figure.setAttribute("aria-label", chartTrack.label);
    figure.append(chart.element);
    return figure;
  }

  /** Every body's card's total said again, and the run's card's words of what is drawn: after the marks were placed. */
  sayTotals() {
    // Only where some arm's marks changed: a frame between the same rows says nothing again and makes nothing.
    let changed = false;
    for (const guest of this.guests.values()) {
      if (guest.saidKey === guest.key && guest.saidStatus === guest.state.status) continue;
      guest.saidKey = guest.key;
      guest.saidStatus = guest.state.status;
      changed = true;
    }
    if (!changed) return;
    for (const held of [...this.totals]) this.sayTotal(held);
    const words = this.nowWords();
    if (this.nowElement && this.nowElement.textContent !== words) this.nowElement.textContent = words;
  }

  /** What the marks show now, in words, arm by arm: whose, over which stretch and rows, how many cells; or why none. */
  nowWords() {
    const arms = this.view.arms.filter((arm) => this.guests.has(arm.run));
    return arms
      .map((arm) => {
        const guest = this.guests.get(arm.run), state = guest.state, named = this.view.arms.length > 1 ? `${arm.label}: ` : "";
        if (state.status === "loading") return `${named}being read.`;
        if (state.status !== "drawn") return `${named}no marks: ${state.reason}`;
        const times = guest.saved.times, rows = state.last >= state.first ? `its saved rows from ${number(times[state.first])} s to ${number(times[state.last])} s` : "no saved row";
        return `${named}what ${this.whoseWords(arm.run)} took and gave over (${number(Math.max(state.from, arm.run.start))}, ${number(state.to)}] s, ${rows}: ${state.cells} cell${state.cells === 1 ? "" : "s"} marked.`;
      })
      .join(" ");
  }

  dispose() {
    for (const run of [...this.guests.keys()]) this.drop(run);
    this.totals.clear();
    this.endsKey = null;
  }
}
