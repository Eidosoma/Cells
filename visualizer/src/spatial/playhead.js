// The playhead of a spatial replay: the replay's own Player (src/replay/player.js), which the page's timeline
// already knows, with what a spatial replay adds to it (specification, sections 9.3 and 13.2).
//
//   - A side. The playhead is one 64-bit time and a side, "at" or "before". Playing and scrubbing always give "at":
//     the state after every event at that time. Stepping to a saved sample, or going to an event with `before`, may
//     rest just before a boundary: every track is then read as its limit from the left.
//   - Steps along a stream's own saved samples, which are read from the package as they are needed.
//   - Times compared exactly: no slack is added to find the next event or the next sample.
//
// It draws nothing. `timelineRun` gives the page's timeline what it reads of a run.

import { Player } from "../replay/player.js";

/**
 * What <cells-timeline> reads of a run, made from a spatial run (or from several arms under one playhead: the events
 * of each, and the time all of them cover). Stretches with no state in the first arm are hatched, as the first
 * path's invalid records are.
 *
 * `events` holds the exact events only: each is a time the playhead can stop on. An event known only within an
 * interval is no point of time (section 9.4): it is given in `intervals`, each { earliest, latest, label }, to be
 * shown as the stretch it lies in, and the timeline makes no stop of it.
 *
 * `at(k, time)` gives the playhead's time for a time of the k-th run (src/spatial/lineup.js); by default the same.
 */
export function timelineRun(runs, { at = (k, time) => time } = {}) {
  const first = runs[0];
  const start = Math.min(...runs.map((run, k) => at(k, run.start))), end = Math.max(...runs.map((run, k) => at(k, run.end)));
  const seen = new Set();
  const once = (key) => !seen.has(key) && seen.add(key);
  const all = runs.flatMap((run, k) => run.events.map((event) => ({ event, k })));
  const events = all
    .map(({ event, k }) => ({ event, time: event.timing.kind === "exact" ? at(k, event.time) : null }))
    .filter(({ event, time }) => event.timing.kind === "exact" && once(`${time}\n${event.label || event.kind}`))
    .map(({ event, time }) => ({ time, label: event.label || event.kind, says: event.label || event.kind, id: event.event_id, exact: true }))
    .sort((a, b) => a.time - b.time);
  const intervals = all
    .map(({ event, k }) => ({ event, earliest: event.timing.kind === "interval" ? at(k, event.timing.earliest_s) : null, latest: event.timing.kind === "interval" ? at(k, event.timing.latest_s) : null }))
    .filter(({ event, earliest, latest }) => event.timing.kind === "interval" && once(`${earliest}\n${latest}\n${event.label || event.kind}`))
    .map(({ event, earliest, latest }) => ({ earliest, latest, label: event.label || event.kind, id: event.event_id }))
    .sort((a, b) => a.earliest - b.earliest);
  // The hatch: four times and their flags for each stretch with no state, laid end to end. A stretch has state where
  // every run shown has state there, each run's own valid stretches put on the playhead's clock: an arm that stopped or
  // failed is never shown whole, whichever arm it is (docs/spatial_replay_v2/COMPARISONS.md, "What the view must never
  // draw"; a control's changed case stands second). With one run it is that run's own, as it always was.
  const own = (run, k) => (run.view?.completion?.valid_intervals ?? [{ start_s: run.start, end_s: run.end }]).map((span) => [at(k, span.start_s), at(k, span.end_s)]).sort((a, b) => a[0] - b[0]);
  let spans = own(first, 0);
  for (let k = 1; k < runs.length; k += 1) {
    const other = own(runs[k], k), both = [];
    for (const [a0, a1] of spans) for (const [b0, b1] of other) if (Math.max(a0, b0) <= Math.min(a1, b1)) both.push([Math.max(a0, b0), Math.min(a1, b1)]);
    spans = both;
  }
  const t = [], valid = [];
  let edge = start;
  for (const [from, to] of spans) {
    if (from > edge) (t.push(edge, from), valid.push(false, false));
    t.push(from, to);
    valid.push(true, true);
    edge = to;
  }
  if (end > edge) (t.push(edge, end), valid.push(false, false));
  return {
    start,
    end,
    t,
    count: t.length,
    validity: valid.includes(false) ? valid : null,
    isValid: (k) => valid[k] !== false,
    info: {},
    events,
    intervals,
    eventsBy: (time) => events.filter((event) => event.time <= time).length,
    // The stretch a time lies in, by its first record: one with state where the time is on its edge, else one without.
    indexAt: (time) => {
      const inside = (k) => t[k] <= time && time <= t[k + 1];
      for (let k = 0; k < t.length; k += 2) if (valid[k] && inside(k)) return k;
      for (let k = 0; k < t.length; k += 2) if (inside(k)) return k;
      return 0;
    },
  };
}

/**
 * The saved sample of a stream before or after a place on the timeline. A place is a time and a side: every saved
 * sample is on the side "at", but the last sample of a segment that ends in a left limit, which is "before" its time.
 * At one time "before" comes first. Returns { time, side }, or null where there is none (or it cannot be read).
 */
export async function neighbourSample(run, streamId, time, direction, side = "at") {
  const store = run.store, segments = run.streams.get(streamId)?.segments ?? [];
  const here = { time, side };
  const later = (a, b) => a.time > b.time || (a.time === b.time && a.side === "at" && b.side === "before");
  try {
    for (const segment of direction > 0 ? segments : [...segments].reverse()) {
      if (direction > 0 ? segment.end < time : segment.start > time) continue;
      const chunks = store.descriptor(segment.timeId).chunks;
      for (const k of direction > 0 ? chunks.keys() : [...chunks.keys()].reverse()) {
        const chunk = chunks[k];
        if (direction > 0 ? chunk.time_max_s < time : chunk.time_min_s > time) continue;
        await store.read(chunk.resource);
        const values = store.chunk(segment.timeId, k);
        const placeOf = (n) => ({ time: values[n], side: segment.leftLimit && chunk.row_start + n === segment.rows - 1 ? "before" : "at" });
        if (direction > 0) {
          for (let n = 0; n < values.length; n += 1) if (later(placeOf(n), here)) return placeOf(n);
        } else for (let n = values.length - 1; n >= 0; n -= 1) if (later(here, placeOf(n))) return placeOf(n);
      }
    }
  } catch {
    return null;
  }
  return null;
}

export class SpatialPlayer extends Player {
  constructor() {
    super();
    this.side = "at";
    /** (time, direction) -> Promise of the time of the saved sample before or after, or null: the stream stepped along. */
    this.neighbour = null;
    this.stepping = 0;
  }

  /** Go to a time, on a side. A change of side alone moves the playhead too: the state shown is another. */
  seek(seconds, side = "at") {
    const next = Math.min(this.end, Math.max(this.start, Number.isFinite(seconds) ? seconds : this.start));
    if (next === this.time && side === this.side) return;
    this.time = next;
    this.side = side;
    this.emit("time");
  }

  /**
   * Step to the saved sample before or after the playhead, along the stream `neighbour` reads. A step back from just
   * after a boundary rests just before it first, so that the earlier segment's last sample can be looked at.
   */
  async step(direction) {
    if (!this.run || !this.neighbour) return;
    const mine = ++this.stepping;
    const found = await this.neighbour(this.time, direction, this.side);
    if (mine !== this.stepping || !found) return;
    this.pause();
    this.seek(found.time, found.side ?? "at");
  }

  play() {
    this.side = "at";
    super.play();
  }

  tick(milliseconds) {
    if (this.playing) this.side = "at";
    return super.tick(milliseconds);
  }

  /** The next or the previous event, compared exactly; `before` rests just before it. */
  toEvent(direction, { before = false } = {}) {
    const times = (this.run?.events ?? []).map((event) => event.time);
    const target = direction > 0 ? times.find((time) => time > this.time) : [...times].reverse().find((time) => time < this.time || (time === this.time && this.side === "at" && before));
    if (target === undefined) return false;
    this.pause();
    this.seek(target, before ? "before" : "at");
    return true;
  }
}
