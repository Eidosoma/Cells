// The saved rows of a field on a grid that the playhead comes to next, read before it gets there, as the places of the
// bodies are (spatial.js, `prefetch`). Until 1 January 2027 a row was asked for only once the playhead had reached it: as
// every row is a file of its own, and a run's whole check lets go of the rows it read, the field lagged behind the play
// for a round trip to the server at each saved time, with the play at the speed of the run too.
//
// It stands beside the one read of the playhead's own rows (GridSource.request), which it neither waits for nor holds up,
// and it says nothing when a file comes: the picture finds the row held as the playhead reaches it. Nothing is queued: what
// is wanted is worked out anew from the playhead where it reached another saved row, its speed changed or it jumped, and
// what a jump leaves is asked for no more (a file on its way still comes, and the store lets go of it as of any other).
// It is counted by files and their bytes, not by rows: two rows may stand in one file, and one row in several.

import { after } from "./spatial_checks.js";

export class RowsAhead {
  /** How far ahead of the playhead, in seconds of play at its speed: as far as the bodies' places are read. */
  static reach = 1.5;
  /** How many files are on their way at once; while the run's whole check runs, which reads files too, one. */
  static lanes = 4;
  /** And at most how many bytes of them, a larger file going alone. */
  static bytes = 16 << 20;

  constructor(source) {
    this.source = source;
    this.names = []; // the files wanted, the next first: kept by the lens and by the reader while they are
    this.next = 0; // the first of them not asked for yet
    this.coming = new Map(); // those on their way, and those a jump left behind: a file's name -> its bytes
    this.of = { key: null, speed: 0, held: null, asked: false }; // what `names` was worked out from
    this.found = { epoch: null, times: null, files: new Map() }; // the files of a saved time at the level and box drawn
  }

  /**
   * What the playhead comes to after `wanted` (GridSource.want) at `speed` (the run's seconds to one of the page's; 0: it
   * stands), put in `keep` too. `asked`: the playhead's own rows are about to be asked for, and the reader is told there what
   * to keep.
   */
  plan(wanted, speed, keep, asked) {
    if (wanted.status !== "grid") return this.stop();
    const { run, guest } = this.source, checks = guest.checks, of = this.of;
    const held = checks?.running?.(run) ? checks.heldCount(run) : null; // a check under way: only the rows it holds by now; null: none
    if (of.key !== wanted.key || of.speed !== speed || of.held !== held || of.asked !== asked) {
      const times = this.times();
      Object.assign(of, { key: times ? wanted.key : null, speed, held, asked });
      // At rest the rows either side wait for the playhead's own: dragged along, it would ask for many it never comes to.
      this.names = times?.length && (speed > 0 || !asked) ? this.filesAfter(wanted, speed, times) : [];
      this.next = 0;
      if (!asked) {
        const now = new Set([...this.names, ...this.coming.keys()]);
        this.source.keeps(wanted, now);
        run.releaseField(this.source.field.field_id, { keep: now });
      }
    }
    for (const name of this.names) keep.add(name);
  }

  /** The files of the saved rows the playhead comes to (`places`) that `wanted`'s own are not in, as far as the field's budget goes. */
  filesAfter(wanted, speed, times) {
    const { run, guest, field } = this.source, checks = guest.checks;
    const size = (name) => run.store.index.resources[name].byte_length, own = new Set(), files = new Set();
    this.source.keeps(wanted, own);
    let room = this.source.budget;
    for (const name of own) room -= size(name);
    for (const k of this.places(times, wanted.shownAs ?? wanted.time, speed)) {
      const time = times[k];
      if (checks && !checks.held(run, field.field_id, time, "at")) continue;
      for (const name of this.filesOf(wanted, time)) {
        if (own.has(name) || files.has(name)) continue;
        room -= size(name);
        if (room < 0) return [...files];
        files.add(name);
      }
    }
    return [...files];
  }

  /**
   * The places among the saved `times` of what the playhead at `now` comes to, the next first. While it plays: those within
   * its reach, the next two at least (the later of the two it stands between, and the one after), and past the last the
   * run's first two, where Play goes on from the end. While it stands: the two after it and the two before, so that a step
   * either way, or Play, finds its row; not while the run's check runs.
   */
  places(times, now, speed) {
    const low = after(times, now), n = times.length, found = [];
    if (speed > 0) {
      for (let k = low; k < n && (k < low + 2 || times[k] <= now + speed * RowsAhead.reach); k += 1) found.push(k);
      if (found[found.length - 1] === n - 1 || low === n) found.push(0, 1);
    } else if (this.of.held === null) found.push(low, low + 1, low - 1, low - 2);
    return found.filter((k) => k >= 0 && k < n);
  }

  /**
   * The files of one saved time at the level and box `wanted` is drawn at; none where it is of another epoch. Kept while
   * those stand. Where the reader has let go of the times themselves, in a long run, the files of those.
   */
  filesOf(wanted, time) {
    const found = this.found, { run, field } = this.source;
    if (found.epoch !== wanted.epoch || found.level !== wanted.level || JSON.stringify(found.box) !== JSON.stringify(wanted.box)) Object.assign(found, { epoch: wanted.epoch, level: wanted.level, box: wanted.box, files: new Map() });
    const kept = found.files.get(time);
    if (kept) return kept;
    const rows = run.fieldRows(field.field_id, time, "at");
    if (rows.status === "loading") return rows.resources ?? [];
    const same = rows.status === "grid" && rows.epoch_id === wanted.epoch.epoch_id;
    const need = same ? run.fieldNeeds(field.field_id, time, { side: "at", level: wanted.level, box: wanted.box }) : null, files = need?.resources ?? [];
    if (need?.status !== "loading") found.files.set(time, files);
    return files;
  }

  /** The field's saved times, once the reader has them. */
  times() {
    const { run, guest, field } = this.source;
    if (guest.checks) return guest.checks.timesOf(run, field.field_id)?.times ?? null;
    if (!this.found.times) this.found.times = run.fieldTimes(field.field_id).times ?? null;
    return this.found.times;
  }

  /** Ask for the files wanted, as many as there is room for; the next one as each comes. None while files wait on the server's word. */
  read() {
    const { run, guest } = this.source;
    if (guest.fetches?.told) return;
    const store = run.store, lanes = this.of.held === null ? RowsAhead.lanes : 1;
    while (this.next < this.names.length && this.coming.size < lanes) {
      const name = this.names[this.next], bytes = store.index.resources[name].byte_length;
      let under = bytes;
      for (const other of this.coming.values()) under += other;
      if (this.coming.size && under > RowsAhead.bytes) return;
      this.next += 1;
      if (store.isRead(name) || this.coming.has(name)) continue;
      this.coming.set(name, bytes);
      const done = () => {
        this.coming.delete(name);
        this.read();
      };
      store.read(name).then(done, done); // one that cannot be read is said where the playhead's own is asked for
    }
  }

  /** Nothing more is wanted: the playhead's own rows are not held, or the field is let go. */
  stop() {
    this.names = [];
    this.next = 0;
    this.of.key = null;
  }
}
