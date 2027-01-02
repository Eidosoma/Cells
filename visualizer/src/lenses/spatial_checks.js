// Each run's whole check, paced on the page (FIELDS.md, "Built" of the scale round; the contract's text, "When a field's
// rows are held"; the reader's `run.verify`, `run.check` and `run.fieldRowsHeld`). The seam the lens calls (spatial.js):
// `start` once the arms are built and drawn, `stop` where the arms change or the visitor leaves, `held` for whether a
// field's saved row may be drawn, `pending` while a check runs, `dispose`.
//
// After the runs open, each run's check begins once the first picture is drawn (after that frame, in a task of its own),
// with a slice of 8 ms: the reader gives the page's thread back between its steps. Meanwhile:
//   - a run is never said to be sound before its check has ended: the card says that it is being checked, with how far
//     it has come (the saved rows of its fields the check has held, of all of them, written again at the reader's
//     `onProgress` and pauses), and once it ends what the reader found;
//   - a field's saved row is drawn, probed or charted along a path only where the reader's `fieldRowsHeld` is true
//     (`held`): until then the look of loading stands there (the slice's fine bands; the volume and the level surface draw
//     nothing, and the legend says "Being checked"), never the look of no value;
//   - a run whose check finds a problem is refused from that moment: its picture is taken down (and kept down, whatever
//     makes its scene again), and the card says so, with the reader's codes and words as the reader says them;
//   - the visitor leaving stops the checks (the reader's `signal`), and coming back begins each again; the arms changing
//     stops the checks of the arms before. A check is never begun on a run whose last one has not yet stopped;
//   - a late check never paints: what a check of arms let go says as it goes, ends or stops changes nothing on the page,
//     and a row it held counts for nothing until the check under way holds it.
// A check that has ended keeps its verdict: a run shown again is not checked again.
//
// The rows shown first (the reader's `run.fieldRowsFirst`, VIEWER_AND_PACKAGER.md, section 18.15): before a run's check
// begins, and again wherever the playhead moves or the field shown changes while it runs (the lens's `show` calls
// `asks`; the check's pauses and its line's ticker ask too), the check is asked to hold first the saved rows of the field the page shows, at the playhead and at its saved
// times either side, so that the picture the visitor looks at is held, and drawn, first; while the page plays, at the
// playhead and then the saved rows ahead of it that the check can hold before the playhead reaches them, by the check's
// own pace (aheadOf; section 19.12), and the field draws meanwhile the newest row held at or before the playhead
// (heldBefore). The store's budget while a check
// runs is the reader's to keep (its check pins what it reads on in, and lets go of what it alone fetched once it ends):
// the view holds no budget of its own.
//
// A lens with no stage (Node's tests and tools) draws on no screen: it begins no check, and holds nothing back.

import { h } from "../ui/dom.js";

/** A whole number in words' figures (1,234). */
const count = (value) => Math.round(value).toLocaleString("en-US");

export class RunChecks {
  /** The slice of the page's thread a check holds before it gives the thread back, in ms (the reader's `slice`). */
  static slice = 8;
  /**
   * For the browser check's rows alone, never set by the page: a function (run, check) that gives a promise where a check
   * is to wait for the row (a gate the row releases), or null. Asked before a check begins (check null) and at each of its
   * pauses; a check waiting at it is not pending, so that the rows of "meanwhile" are read at rest.
   */
  static gate = null;
  /** How many data files a check may have on their way at once (the reader's `atOnce`): with the one of the rows read ahead (RowsAhead) beside them, the browser's six to a server leave room for what the playhead asks for. */
  static files = 4;
  /** The longest a check stands for the whole cells, in ms from where it first did: a page whose drawing failed shows none of them, and the run is checked all the same. */
  static forms = 10e3;

  /** `view` is the lens. */
  constructor(view) {
    this.view = view;
    this.token = 0; // the arms' generation: a check of arms let go (or of a visit left) is no longer theirs
    this.entries = new Map(); // a run -> what its check is: { run, token, state, check, done, total, ... } (entryOf)
    this.settling = new Map(); // a run -> the promise of its last check's verify, settled (no two verifies on one run)
    this.due = null; // the begin after the first picture: { drawn } while it waits for its frame, { timer } after
    this.lines = new Map(); // a run -> the card's line of its check, written in place as it goes
    this.waiters = new Set(); // { run, test, resolve }: until(), for what waits on a row being held
    this.times = { pictured: null, of: new WeakMap() }; // when the first picture was drawn (performance.now()), for a measuring tool; a run's fields' saved times (timesOf)
    this.behind = new WeakMap(); // a run -> the newest saved time held at or before the playhead, as last found (heldBefore)
    this.untick = null; // the stage's tick that keeps a refused run's picture down
    this.disposed = false;
  }

  /**
   * Start each shown run's check, once its first picture is drawn: after the frame the lens asked for, in a task of its
   * own. Idempotent: a check under way for these arms, or one that has ended, is left as it is. Only on a page (a stage),
   * with the lens shown and its arms built.
   */
  start() {
    const view = this.view;
    if (this.disposed || !view.stage || !view.active || !view.built || !view.arms.length) return;
    let any = false;
    for (const arm of view.arms) {
      const run = arm.run, kept = this.entries.get(run);
      if (kept && kept.token === this.token) {
        any ||= kept.state === "due";
        continue;
      }
      // A check that ended before (sound or refused) keeps its verdict; one cut short is begun again.
      const ended = run.check && run.check.state !== "checking" ? run.check.state : null;
      this.entries.set(run, entryOf(run, this.token, ended ? run.check : null, ended ?? "due"));
      any ||= !ended;
    }
    this.keepDown();
    if (!any || this.due) return;
    const stage = view.stage, token = this.token;
    const begin = () => {
      this.due = null;
      if (token !== this.token || this.disposed) return;
      for (const entry of [...this.entries.values()]) if (entry.token === token && entry.state === "due") this.begin(entry);
    };
    if (stage.afterRender) {
      const drawn = () => {
        stage.afterRender.delete(drawn);
        this.times.pictured ??= performance.now();
        this.due = { timer: setTimeout(begin, 0) };
      };
      this.due = { drawn };
      stage.afterRender.add(drawn);
      stage.invalidate?.();
    } else this.due = { timer: setTimeout(begin, 0) };
  }

  /** Begin one run's check: once its last check has stopped, and past a row's gate where one is set. */
  async begin(entry) {
    const run = entry.run;
    entry.waiting = true; // a check due is pending until it runs
    await this.settling.get(run); // never two verifies on one run: the last one stops at its next step
    const gate = RunChecks.gate?.(run, null);
    if (gate) await this.atGate(entry, gate);
    entry.waiting = false;
    if (!this.current(entry)) return;
    entry.state = "checking";
    entry.stop = new AbortController();
    entry.began = performance.now();
    entry.fetchedAt = run.store?.held?.().fetched ?? 0; // the store's count of fetches as the check begins (said)
    this.ask(entry); // the rows shown, held first
    let verifying;
    try {
      verifying = run.verify({ slice: RunChecks.slice, signal: entry.stop.signal, pause: () => this.pause(entry), turn: () => this.turn(entry), atOnce: () => this.files(), onProgress: (step) => this.progress(entry, step) });
    } catch (error) {
      verifying = Promise.reject(error);
    }
    entry.check = run.check; // the reader's own record of this check, made as it begins
    entry.total = entry.check?.total ?? 0;
    // The check reads its data files with no pause between them (each read gives the page the thread): its line is
    // written again in place twice a second meanwhile, so that how far it is stands on the card as it goes, and the rows
    // shown are asked for again where they changed (a field's saved times read since: the times either side).
    entry.ticker = setInterval(() => (this.current(entry) && !entry.settled ? (this.look(entry), this.ask(entry)) : clearInterval(entry.ticker)), 500);
    const settled = verifying.then(
      () => (clearInterval(entry.ticker), this.ended(entry)),
      (error) => (clearInterval(entry.ticker), this.failed(entry, error))
    );
    this.settling.set(run, settled);
    this.view.chromeSoon?.(); // the card: being checked (after the next frame: the picture waits for no card)
  }

  /** The field shown of a run, at the playhead (the arm's own time, on its side): { fieldId, time, side }, or null. */
  shownAt(run) {
    const view = this.view, id = view.fields?.id, arm = view.arms.find((one) => one.run === run);
    return arm && id && run.fields?.has(id) ? { fieldId: id, time: view.timeOf(arm), side: view.player.side } : null;
  }

  /**
   * What a run's check is asked to hold first (`run.fieldRowsFirst`): the saved rows of the field shown at the playhead
   * (`shown`), then, at rest, at the field's saved time just after it and the one just before it (once its saved times are
   * read); while the page plays, the saved rows ahead of the playhead that the check can hold before the playhead reaches
   * them (`aheadOf`, by the check's own pace and the play's: VIEWER_AND_PACKAGER.md, section 19.12). Where the field is
   * drawn as a volume whose water follows how the field starts, its first saved row right after the playhead's
   * (section 20.10): the opening rule reads it once the check holds it.
   */
  firstWants(run, shown) {
    const wants = [shown], found = this.timesOf(run, shown.fieldId), times = found?.times;
    const entry = this.of(run);
    if (entry) entry.ahead = null;
    if (!times?.length) return wants;
    if (this.view.fields?.drawn?.has?.("volume") && times[0] !== shown.time) wants.push({ fieldId: shown.fieldId, time: times[0], side: "at" });
    const low = after(times, shown.time); // the first saved time after the playhead
    const playing = Boolean(this.view.player?.playing), speed = this.view.player?.speed;
    if (playing && speed > 0) {
      const plan = aheadOf(times, shown.time, { speed, perRow: perRowOf(entry) });
      if (entry) entry.ahead = plan; // for a measuring tool and the browser check
      for (let k = plan.from, n = 0; k < times.length && n < plan.count; k += plan.stride, n += 1) wants.push({ fieldId: shown.fieldId, time: times[k], side: "at" });
      // Then those of the lattice between the playhead and the first asked ahead, nearest first: most are held already
      // (asked ahead before), and a row the check is still reading as the playhead nears it stays asked, so that the
      // check leaves its files held for the picture (the reader keeps the files of rows asked first) and the picture
      // draws it at once as the playhead passes it, never reading it again.
      for (let k = Math.ceil(low / plan.stride) * plan.stride; k < Math.min(plan.from, times.length); k += plan.stride) wants.push({ fieldId: shown.fieldId, time: times[k], side: "at" });
      return wants;
    }
    if (low < times.length) wants.push({ fieldId: shown.fieldId, time: times[low], side: "at" });
    let before = low - 1;
    while (before >= 0 && times[before] >= shown.time) before -= 1;
    if (before >= 0) wants.push({ fieldId: shown.fieldId, time: times[before], side: "at" });
    return wants;
  }

  /**
   * A field's saved times once they are read (the reader's `fieldTimes`), kept for the run: { times, offsets } (`offsets`
   * each segment's first row's place among the times), or null while they are not read.
   */
  timesOf(run, fieldId) {
    let kept = this.times.of.get(run);
    if (!kept) this.times.of.set(run, (kept = new Map()));
    const had = kept.get(fieldId);
    if (had) return had;
    const read = run.fieldTimes?.(fieldId);
    if (read?.status !== "times") return null;
    const offsets = new Map();
    let at = 0;
    for (const one of read.segments) {
      offsets.set(String(one.segment), at);
      at += one.rows;
    }
    const found = { times: read.times, offsets };
    kept.set(fieldId, found);
    return found;
  }

  /**
   * The newest saved time of a field at or before `time` whose row its run's check holds (`held`), or null where none is
   * (or the field's saved times are not read): what the field draws, as saved, while the playhead's own rows are not held
   * (spatial_field_grid.js, GridSource.behind; section 19.12). Found again only where the rows held or the playhead's saved
   * time changed: from the check's own record of the rows it holds while it runs, else time by time.
   */
  heldBefore(run, fieldId, time) {
    return this.heldAbout(run, fieldId, time)?.before ?? null;
  }

  /**
   * The earliest saved time of a field after `time` whose row its run's check holds, or null: the row the playhead reaches
   * next among those held, which the field reads before the playhead gets there (GridSource.behind; section 19.12).
   */
  heldAfter(run, fieldId, time) {
    return this.heldAbout(run, fieldId, time)?.after ?? null;
  }

  /** heldBefore and heldAfter: { before, after }, or null where the field's saved times are not read; kept until they change. */
  heldAbout(run, fieldId, time) {
    const found = this.timesOf(run, fieldId), times = found?.times;
    if (!times?.length) return null;
    const low = after(times, time);
    const check = run.check, rows = check?.state === "checking" ? check.held?.get(fieldId) : null;
    const key = `${fieldId}|${low}|${check?.state}|${rows?.size ?? -1}|${this.heldCount(run)}`, memo = this.behind.get(run);
    if (memo?.key === key) return memo;
    const near = { key, before: null, after: null };
    if (rows) {
      // The rows held, each at its place among the field's saved times: the latest before `low` and the first from it,
      // each held as `held` says.
      let k = -1, m = times.length;
      for (const name of rows) {
        const cut = name.indexOf("\n"), offset = found.offsets.get(name.slice(0, cut));
        if (offset === undefined) continue;
        const at = offset + Number(name.slice(cut + 1));
        if (at < low && at > k) k = at;
        if (at >= low && at < m) m = at;
      }
      if (k >= 0 && this.held(run, fieldId, times[k], "at")) near.before = times[k];
      if (m < times.length && this.held(run, fieldId, times[m], "at")) near.after = times[m];
    } else {
      for (let k = low - 1; k >= 0 && near.before === null; k -= 1) if (this.held(run, fieldId, times[k], "at")) near.before = times[k];
      for (let k = low; k < times.length && near.after === null; k += 1) if (this.held(run, fieldId, times[k], "at")) near.after = times[k];
    }
    this.behind.set(run, near);
    return near;
  }

  /**
   * Ask a run's check to hold first the rows the page shows (firstWants), where the check is due or under way and what it
   * asks changed: the field shown, and the playhead's saved rows (the reader's `fieldRows`; its time and side while the
   * field's saved times are not read), so that a play between two saved times asks nothing again. None asked where no
   * field of the run is shown. Asking never throws (the reader leaves out a time it cannot find, and says why in its place).
   */
  ask(entry) {
    const run = entry.run;
    if (!this.current(entry) || entry.settled || typeof run.fieldRowsFirst !== "function") return;
    if (entry.check) this.pace(entry);
    const shown = this.shownAt(run);
    let key = "", wants = [];
    if (shown) {
      let rows = null;
      try {
        rows = run.fieldRows(shown.fieldId, shown.time, shown.side);
      } catch {
        rows = null;
      }
      key = `${shown.fieldId}|${rows?.status === "grid" ? `${rows.segment}:${rows.rows.join(",")}` : `${shown.time}|${shown.side}|${rows?.status}`}`;
      if (rows?.status === "grid") entry.firstAsked ??= `${shown.fieldId}\n${rows.segment}\n${rows.rows[0]}`; // kept for a measuring tool
      // While the page plays, the rows ahead (firstWants): asked again where they changed, a stride at a time.
      wants = this.firstWants(run, shown);
      const plan = entry.ahead;
      key += plan ? `|ahead ${plan.from}+${plan.stride}x${plan.count}` : "|rest";
      if (this.view.fields?.drawn?.has?.("volume")) key += "|first"; // the first saved row asked too (firstWants)
    }
    if (key === entry.asked) return;
    entry.asked = key;
    run.fieldRowsFirst((entry.wants = wants));
  }

  /** The rows shown asked for again of every check due or under way (the lens's `show`: the playhead moved, or the field shown changed). */
  asks() {
    for (const entry of this.entries.values()) if (entry.token === this.token && !entry.settled) this.ask(entry);
  }

  /** Wait at a row's gate: the check is not pending meanwhile. */
  async atGate(entry, gate) {
    entry.atGate = true;
    try {
      await gate;
    } finally {
      entry.atGate = false;
    }
  }

  /** At each of the reader's pauses: what the check has come to, then the thread given back (or the row's gate). */
  async pause(entry) {
    this.look(entry);
    this.ask(entry); // the rows shown, where what they are changed: once the field's saved times are read, the times either side
    const gate = RunChecks.gate?.(entry.run, entry.check);
    if (gate) return this.atGate(entry, gate);
    await new Promise((resolve) => setTimeout(resolve, 0));
    await this.turn(entry);
  }

  /**
   * The order of the page's work: the picture, then the whole cells, then the check. A check stands while a level of the
   * bodies is being built, until the frame that shows it; the files it asked for come meanwhile. The field's first row is
   * the check's, and so comes after the cells: before them it was there some 1.5 s sooner, and they 1 s later (2 January
   * 2027). A hidden page draws nothing, and a check let go is to end: neither waits; and past `forms` it
   * goes on beside them, for where no frame comes none is ever shown. It stands too once the server has said that there
   * were too many requests, until it has forgotten them (FetchWaits.crowded): what it still lets through is the
   * picture's. The rows shown are the picture's as well, and the check goes on for them.
   */
  stands(entry) {
    if (!this.current(entry)) return false;
    const { bodies, fetches, waiting, fields } = this.view;
    entry.forming = bodies?.forming ? (entry.forming ?? performance.now()) : null; // since when, for this check
    if (entry.forming !== null && !globalThis.document?.hidden && performance.now() - entry.forming < RunChecks.forms) return true;
    return Boolean(fetches?.crowded) && !waiting && !fields?.busy && (entry.wants ?? []).every(({ fieldId, time, side }) => this.held(entry.run, fieldId, time, side));
  }

  /** Where a check is to go on (after a pause, or once a file it waited for came): null, or a promise of the end of its standing. */
  turn(entry) {
    if (!this.stands(entry)) return null;
    return new Promise((resolve) => {
      const look = () => (this.stands(entry) ? setTimeout(look, this.view.bodies?.forming ? 0 : 250) : resolve());
      look();
    });
  }

  /** How many files a check may have on their way: one while the picture waits for a file of its own, or the server has had too many requests. */
  files() {
    const view = this.view;
    return view.waiting || view.fields?.busy || view.fetches?.told || view.fetches?.crowded ? 1 : RunChecks.files;
  }

  /** The reader's `onProgress`: its count of the check's work (kept for a measuring tool), and the card's line written again. */
  progress(entry, step) {
    entry.done = step.done;
    entry.total = step.total;
    this.look(entry);
  }

  /** What the check under way has come to: a refusal, rows held since last looked, its progress written in place. */
  look(entry) {
    if (!this.current(entry) || !entry.check) return;
    const check = entry.check;
    if (check.state === "refused" && entry.state !== "refused") return this.refuse(entry);
    const held = heldOf(check);
    this.pace(entry);
    if (held !== entry.held) {
      entry.held = held;
      this.heldMore(entry);
    }
    // A run refused: the reader's problems as it says them, each in the card's list with its code (the card made again).
    const said = entry.state === "refused" ? (entry.run.problems?.length ?? 0) : 0;
    if (said !== entry.said) {
      entry.said = said;
      this.view.onChrome?.();
    }
    this.write(entry);
  }

  /**
   * When the check under way held more rows: its pace (perRowOf), kept over the last three seconds of its work (two looks
   * at least), at every look and every ask (a frame of play asks): the reader's pauses come only where a slice of its work
   * ran past its 8 ms, which a check that waits on its files' fetches seldom does.
   */
  pace(entry) {
    const held = heldOf(entry.check), paces = (entry.paces ??= []);
    if (!(held > 0) || held === paces[paces.length - 1]?.held) return;
    const now = performance.now();
    paces.push({ at: now, held });
    while (paces.length > 2 && now - paces[0].at > 3000) paces.shift();
  }

  /** More of a run's field rows are held: the picture shown again, a probe's card said again, and what waits on them told. */
  heldMore(entry) {
    const view = this.view, run = entry.run;
    this.place();
    if (this.selectedOf(run)) view.onPanel?.();
    this.wake(run);
  }

  /** The playhead placed again where a field is shown, so that a row now held is drawn: while the run plays, its next frame does. */
  place() {
    const view = this.view;
    if (!view.built || !view.active || !view.fields?.id) return;
    if (view.player?.playing) view.stage?.invalidate?.();
    else view.show(true);
  }

  /** The run's check refused it: from this moment its picture is taken down, and the card says so. */
  refuse(entry) {
    entry.state = "refused";
    entry.refusedAt ??= performance.now();
    this.keepDown();
    this.place(); // the field placed again: a picture drawn before of the run (a field's last held row) is let go at once
    this.view.stage?.invalidate?.();
    if (this.selectedOf(entry.run)) this.view.onPanel?.();
    this.view.onChrome?.();
    this.wake(entry.run);
  }

  /** The reader's check ended (its verify resolved): its verdict, where the check is still the arms'. */
  ended(entry) {
    entry.settled = true;
    if (!this.current(entry)) return; // a check of arms let go: nothing on the page changes
    entry.ended = performance.now();
    const state = entry.check?.state;
    entry.state = state === "sound" ? "sound" : state === "refused" ? "refused" : "error";
    if (entry.state === "error") entry.error = entry.check ? `it ended in the state “${state}”` : "the reader made no check of it";
    if (entry.state === "refused") (entry.refusedAt ??= entry.ended), this.keepDown();
    const view = this.view;
    this.place();
    if (this.selectedOf(entry.run)) view.onPanel?.();
    view.stage?.invalidate?.();
    view.onChrome?.();
    this.wake(entry.run);
  }

  /** The reader's check stopped: by its signal (the arms changed, or the visitor left), or by an error, said as one. */
  failed(entry, error) {
    entry.settled = true;
    if (!this.current(entry)) return; // stopped: nothing on the page changes, and it is begun again where it is shown again
    entry.state = "error";
    entry.ended = performance.now();
    entry.error = String(error?.says || error?.message || error);
    this.view.onChrome?.();
    this.wake(entry.run);
  }

  /** Stop every check under way (the arms change, or the visitor leaves the view): each is begun again where it is shown again. */
  stop() {
    this.token += 1; // what a check under way says from now on is no longer the page's
    if (this.due?.drawn) this.view.stage?.afterRender?.delete(this.due.drawn);
    if (this.due?.timer) clearTimeout(this.due.timer);
    this.due = null;
    for (const entry of this.entries.values()) if (entry.stop && !entry.settled) entry.stop.abort(new DOMException("The check was stopped: the arms changed, or the visitor left the view.", "AbortError"));
    this.lines.clear();
  }

  /** Whether an entry is the check of the arms shown now (a late check is not). */
  current(entry) {
    return !this.disposed && entry.token === this.token && this.entries.get(entry.run) === entry;
  }

  /** The run's check as the page has it now, for the arms shown: an entry, or null. */
  of(run) {
    const entry = this.entries.get(run);
    return entry && entry.token === this.token ? entry : null;
  }

  /** Whether a run's check refused it (now or before: a problem found is never taken back). */
  refused(run) {
    return run?.check?.state === "refused" || this.of(run)?.state === "refused";
  }

  /** Whether a run's check is under way for the arms shown. */
  running(run) {
    const entry = this.of(run);
    return Boolean(entry) && (entry.state === "due" || entry.state === "checking" || (entry.state === "refused" && !entry.settled && Boolean(entry.stop)));
  }

  /**
   * Whether a field's saved row at a time may be drawn, probed, charted or marked: once its run's check has held the rows
   * that time needs (the reader's `fieldRowsHeld`), every row once the run's check has ended sound, none of a run refused,
   * and none a check of arms let go held. A lens with no stage holds nothing back.
   */
  held(run, fieldId, time, side = "at") {
    if (!this.view.stage) return true;
    const check = run?.check;
    if (!check || check.state === "refused") return false;
    if (check.state === "sound") return true; // a check ended whole, now or before
    const entry = this.of(run);
    if (!entry || entry.check !== check || entry.state === "refused") return false;
    return run.fieldRowsHeld(fieldId, time, side);
  }

  /** How many of a run's field rows its check under way has held: a key that changes as more are held. */
  heldCount(run) {
    const entry = this.of(run);
    return entry ? `${entry.token}:${entry.held}:${entry.state}` : "none";
  }

  /** A field's row was drawn on the page (spatial_field_grid.js): the first time, kept for a measuring tool. */
  rowDrawn(run) {
    const entry = this.of(run);
    if (entry) entry.firstRow ??= performance.now();
  }

  /**
   * Until `test()` is true of a run, as its check holds more: resolves true then, or false where the run is refused, its
   * check ended without holding it, or the lens is let go. A check stopped and begun again is waited across.
   */
  until(run, test) {
    if (test()) return Promise.resolve(true);
    if (this.refused(run) || this.disposed) return Promise.resolve(false);
    return new Promise((resolve) => this.waiters.add({ run, test, resolve }));
  }

  /** Tell what waits on a run's check (until). */
  wake(run) {
    const entry = this.of(run);
    for (const waiter of [...this.waiters]) {
      if (waiter.run !== run) continue;
      const done = waiter.test() ? true : this.refused(run) || (entry && entry.settled && entry.state !== "checking") ? false : null;
      if (done === null) continue;
      this.waiters.delete(waiter);
      waiter.resolve(done);
    }
  }

  /**
   * Whether a check is under way that the lens waits for: due, or running and not waiting at a row's gate, nor for a data
   * file of its run that waits for the visitor (spatial_fetch.js: the card says it, with its press).
   */
  get pending() {
    if (this.due) return true;
    for (const entry of this.entries.values()) {
      if (entry.token !== this.token || entry.atGate || this.view.fetches?.holds?.(entry.run)) continue;
      if (entry.waiting || entry.state === "due" || ((entry.state === "checking" || entry.state === "refused") && entry.stop && !entry.settled)) return true;
    }
    return false;
  }

  /** The part chosen now, where it is a place probed of a run's field: its card says the check's state. */
  selectedOf(run) {
    const selected = this.view.selected;
    return typeof selected === "string" && selected.startsWith(`spatial-field:${run.id}:`);
  }

  /**
   * Keep each refused run's picture down: its arm's scene hidden now, and before every frame the stage draws, so that a
   * scene made again (a colour, a theme, a body model) is never drawn. Nothing hidden is pressed (the stage's pick).
   */
  keepDown() {
    const view = this.view, runOf = (id) => /^spatial[a-z-]*:([^:]+):/.exec(typeof id === "string" ? id : "")?.[1] ?? null;
    const down = () => {
      const refused = new Set();
      for (const arm of view.arms) if (this.refused(arm.run)) (refused.add(arm.run.id), arm.scene && (arm.scene.group.visible = false));
      // A part of a refused run outlined (chosen before the refusal): the outline, which stands apart from the arms'
      // scenes, is made again of the other arms alone (the lens's own outline makes it again as the choice changes).
      if (view.outline && refused.has(runOf(view.selected))) view.outline.set(view.arms.filter((arm) => !refused.has(arm.run.id)), { hover: refused.has(runOf(view.hovered)) ? null : (view.hovered ?? null), chosen: null, marked: null });
      return false;
    };
    if (!view.arms.some((arm) => this.refused(arm.run))) return;
    down();
    if (!this.untick && view.stage?.onTick) this.untick = view.stage.onTick(down);
  }

  // ------------------------------------------------------------ in words

  /**
   * What a run's check says, in words, for the card and a part's card: { state, words, problems } where `state` is the
   * page's (due, checking, sound, refused, error), or null where nothing is checked here (a lens with no stage).
   */
  said(run, { named = true } = {}) {
    const entry = this.of(run);
    if (!this.view.stage || !entry) return null;
    const label = named && this.view.arms.length > 1 ? `${this.view.arms.find((arm) => arm.run === run)?.label ?? run.id}: ` : "";
    const say = (state, words, problems = []) => ({ state, words: label ? `${label}${words}` : `${words[0].toUpperCase()}${words.slice(1)}`, problems });
    if (entry.state === "sound") return say("sound", "checked whole by the reader: every data file and array of the run was read and held to the contract, and no problem was said.");
    if (entry.state === "refused") {
      const problems = run.problems ?? [];
      const what = problems.length ? `it says ${problems.length === 1 ? "a problem" : `${count(problems.length)} problems`}${entry.settled ? "" : " so far"}, each below with its code` : "a field's saved row failed its own checks; what is wrong is said once that field's rows are all read";
      return say("refused", `refused by the reader's whole check: ${what}. Its picture is taken down, and nothing of it is drawn.`, problems);
    }
    // The run's evidence (the document its provenance names) left for later and not read: said failed, never sound.
    if (entry.state === "error" && run.evidenceState === "failed") return say("error", `the run's evidence (the document its provenance names) could not be read (${String(entry.error ?? "no reason given").replace(/\.$/, "")}): the reader's whole check stopped there, the run is not said to be sound, and a field's saved row the check has not held is not drawn.`);
    if (entry.state === "error") return say("error", `the reader's whole check stopped short (${String(entry.error ?? "no reason given").replace(/\.$/, "")}): the run is not said to be sound, and a field's saved row the check did not hold is not drawn.`, run.problems ?? []);
    // How far it has come, as the reader holds it: the saved rows of its fields its check has held, of all of them. (The
    // reader's `onProgress` tells the check's own steps, which are its measure of work and not a count of values: it is
    // what shows the line again, never a number the card gives.)
    // The check reads the run's data files that hold no field's rows first, then the saved rows the page shows (ask), before
    // the tracks' rows and again between their steps (the reader's order since 12 December 2026, section 18.2), then the
    // tracks' rows and the rest of its fields' rows: while no row is held yet, how many data files the run's store has
    // fetched since the check began (the reader's own count, `store.held().fetched`; a file the page fetched to draw counts
    // too), of the run's data files.
    // The evidence first (left for later as the run opened): being read until it is, the check says nothing before.
    if (run.evidenceState === "later" || run.evidenceState === "reading") return say("checking", "being checked whole by the reader: its evidence (the document its provenance names) is being read first, and nothing else of the check is said before it is. It is not said to be sound until the check ends.");
    const rows = rowsOf(run), held = heldOf(entry.check), files = filesOf(run), fetched = Math.min(files, Math.max(0, (run.store?.held?.().fetched ?? 0) - (entry.fetchedAt ?? 0)));
    const first = files > 0 && held === 0 && fetched < files ? `the check reads the run's other data files first, and the rows of the time shown before the tracks' rows; its store has fetched ${count(fetched)} of the run's ${count(files)} data files since the check began` : null;
    const shown = rows > 0 && this.shownAt(run) && typeof run.fieldRowsFirst === "function" ? ", those of the time shown first" : "";
    const far = rows > 0 ? `${count(held)} of the ${count(rows)} saved rows of its fields held so far${shown}${first ? ` (${first})` : ""}` : first ?? "its data files and arrays are being read";
    const field = rows > 0 ? ". A field is drawn at a time once the check has held that time's saved rows: until then the newest saved row it holds before that time is drawn, said with the time it was saved at, or the look of loading where it holds none, and the bodies play meanwhile" : "";
    return say("checking", `being checked whole by the reader: ${far}. It is not said to be sound until the check ends${field}.`);
  }

  /**
   * The card's lines of each run shown's check (spatial_card.js), the progress written in place as the check goes:
   * `top`, a check under way, a refusal or an error, under the experiment's standing; `foot`, a check ended sound, said
   * below the values, so that the card's controls and the head of its values stay in sight above the legend (as what the
   * runs model does). A check that ends makes the card again, and its line moves.
   */
  cardLines() {
    this.lines.clear();
    const top = [], foot = [];
    for (const arm of this.view.arms) {
      const found = this.said(arm.run);
      if (!found) continue;
      const line = h("p", { class: `sp-check sp-check-${found.state}`, role: "status", dataset: { run: arm.run.id, state: found.state } }, found.words);
      const into = found.state === "sound" ? foot : top;
      this.lines.set(arm.run, line);
      into.push(line);
      if (found.problems.length) into.push(h("ul", { class: "sp-problems sp-check-problems", dataset: { run: arm.run.id } }, ...found.problems.slice(0, 12).map((problem) => h("li", {}, h("code", {}, problem.code), ` ${problem.says}`))));
    }
    return { top, foot };
  }

  /** The progress of a check under way, written in place on the card's line where its words changed. */
  write(entry) {
    const line = this.lines.get(entry.run);
    if (!line?.isConnected) return;
    const found = this.said(entry.run);
    if (found && found.state === line.dataset.state && line.textContent !== found.words) line.textContent = found.words;
  }

  /** A part's card's fact of its run's check, while it is under way or once it refused the run; null otherwise. */
  fact(run) {
    const found = this.said(run, { named: false });
    return found && found.state !== "sound" ? ["The run's check", found.words] : null;
  }

  /**
   * For a measuring tool: each run's check as the page has it ({ run, state, began, ended, refusedAt, firstRow, rows,
   * held, done, total, longest, longestAt }, times in ms of performance.now(); `rows` and `held` the saved rows of its
   * fields and those held; `done` and `total` the reader's `onProgress` as told; `longest` the reader's own: the most the
   * check held the thread between two yields, `longestAt` at which step; `firstAsked` the playhead's first saved row asked
   * for first and `firstHeld` the first row of that field the check held, each "field, segment, row", or null), and when
   * the first picture was drawn.
   */
  measures() {
    return {
      pictured: this.times.pictured,
      runs: [...this.entries.values()].filter((entry) => entry.token === this.token).map((entry) => ({ run: entry.run.id, state: entry.state, began: entry.began, ended: entry.ended, refusedAt: entry.refusedAt ?? null, firstRow: entry.firstRow, rows: rowsOf(entry.run), held: heldOf(entry.check), done: entry.done, total: entry.total, longest: entry.check?.longest ?? null, longestAt: entry.check?.longestAt ?? null, firstAsked: entry.firstAsked ?? null, firstHeld: firstHeldOf(entry), perRow: perRowOf(entry), ahead: entry.ahead ?? null })),
    };
  }

  dispose() {
    this.stop();
    this.disposed = true;
    this.untick?.();
    this.untick = null;
    for (const waiter of this.waiters) waiter.resolve(false);
    this.waiters.clear();
  }
}

/** The first place among sorted saved times whose time is after `time` (times.length where none is). */
export function after(times, time) {
  let low = 0, high = times.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (times[middle] <= time) low = middle + 1;
    else high = middle;
  }
  return low;
}

/** The seconds of the page a row of a check is taken to take until the check has held two rows: then as measured (perRowOf). */
export const FIRST_PER_ROW = 0.25;
/** How much later than the check can hold it the playhead reaches a row asked ahead, at least: half as much again. */
const AHEAD_ROOM = 1.5;
/** The seconds of the check's work the rows asked ahead fill: as many rows as it holds in that time are asked. */
const AHEAD_SPAN = 2;

/**
 * The seconds of the page each of a check's last rows took (over the last three seconds of its work, from the first row
 * held then until now, so that a check that has held nothing since counts that too), or FIRST_PER_ROW until it has held two.
 */
function perRowOf(entry) {
  const seen = entry?.paces;
  if (!seen || seen.length < 2) return FIRST_PER_ROW;
  const first = seen[0], last = seen[seen.length - 1];
  return Math.max(1e-3, (performance.now() - first.at) / 1000 / Math.max(1, last.held - first.held));
}

/**
 * Which saved rows ahead of the playhead a run's check is asked to hold first while the page plays (VIEWER_AND_PACKAGER.md,
 * section 19.12): { from, stride, count, perRow, speed }, every `stride`-th of the saved `times` from place `from`, `count`
 * of them. The check holds the rows asked one after another, `perRow` seconds of the page each (as its last rows took);
 * the playhead moves on `speed` of the run's seconds each second, forwards. After the playhead's own rows (`own`, two at
 * most) the j-th row asked is held about own + 1 + j rows' time from now, so each is one the playhead reaches later than
 * that, by half as much again (AHEAD_ROOM): a stride of as many saved rows as the playhead passes while the check holds
 * one, with that room, and the first where the playhead is once the check has held its own and it. As many as the check
 * holds in two seconds (AHEAD_SPAN), at least two, in powers of two; all on one lattice (every stride-th place), so that
 * as the playhead moves on, the rows asked before stay asked.
 */
export function aheadOf(times, now, { speed, perRow = FIRST_PER_ROW, own = 2 }) {
  const n = times.length, spacing = n > 1 ? (times[n - 1] - times[0]) / (n - 1) : 0;
  const lead = speed * perRow * AHEAD_ROOM;
  const stride = spacing > 0 ? Math.max(1, Math.ceil(lead / spacing - 1e-9)) : 1;
  let reach = 0, high = n; // the first saved time at or after where the playhead will be
  const target = now + lead * (own + 1);
  while (reach < high) {
    const middle = (reach + high) >> 1;
    if (times[middle] < target) reach = middle + 1;
    else high = middle;
  }
  const from = Math.ceil(reach / stride) * stride;
  const count = 2 ** Math.ceil(Math.log2(Math.max(2, AHEAD_SPAN / perRow)));
  return { from, stride, count, perRow, speed };
}

/** The saved rows of a run's fields on a grid, over every entry the reader holds against its grid: what its check holds, row by row. */
function rowsOf(run) {
  let rows = 0;
  for (const item of run.read?.grids?.entries ?? []) rows += run.store?.descriptor(item.arrays.value)?.shape?.[0] ?? 0;
  return rows;
}

/** The run's data files: what its whole check reads first, each once (the reader's index). */
function filesOf(run) {
  return run.index?.resources?.size ?? 0;
}

/** The saved rows of fields a check has held so far (the reader's `check.held`). */
function heldOf(check) {
  let held = 0;
  for (const rows of check?.held?.values() ?? []) held += rows.size;
  return held;
}

/** The first saved row the check held of the field whose row was asked for first ("field, segment, row"), or null. */
function firstHeldOf(entry) {
  const field = entry.firstAsked?.split("\n")[0], first = field ? entry.check?.held?.get(field)?.values().next().value : undefined;
  return first === undefined ? null : `${field}\n${first}`;
}

/** What a run's check is on the page: its state (due, checking, sound, refused, error) and what the reader said of it. */
function entryOf(run, token, check, state) {
  return { run, token, state, check, done: 0, total: check?.total ?? 0, held: -1, said: 0, atGate: false, waiting: false, stop: null, asked: null, settled: state !== "due", began: null, ended: null, refusedAt: null, firstRow: null, error: null };
}
