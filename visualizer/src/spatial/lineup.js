// Two runs under one playhead (docs/spatial_replay_v2/SPECIFICATION.md, section 13.3: "Comparison defaults to equal
// physical time relative to each run's declared origin. Event alignment is optional and must state its offset/basis.
// Missing time support in one arm remains missing; do not stretch time to make curves line up").
//
//   - By default every run is read at the playhead's own time: equal time from each run's origin.
//   - Lined up at an event, the first run keeps the playhead's clock, and each other run is read shifted by a fixed
//     offset, so that its event and the first run's fall at one time of the playhead: the first run's event time less
//     its own is taken from the playhead's time, and its own added. Nothing is scaled: a second of the playhead is a
//     second of every run. A run whose own time then lies where it has no state shows none.
//   - The events offered are exact ones of one kind that every run has: the first of that kind in each, the second in
//     each, and so on. An event known only within an interval is no time, and lines nothing up.
//   - Times are numbers of 64 bits. The first run is read at the playhead's time itself. A run's own events, and any of
//     its own times the playhead is sent to (`stop`), are kept as the times the playhead stops at: there each run is
//     read at its own recorded time exactly, never at a sum that may round it by a last digit.
//
// It draws nothing, and runs in Node as it does in a browser.

/** The ways runs can be lined up: [{ id, kind, n, events }], one for the n-th exact event of a kind every run has (n from 0). */
export function lineupsOf(runs) {
  if (runs.length < 2) return [];
  const byKind = runs.map((run) => {
    const kinds = new Map();
    for (const event of run.events) {
      if (event.timing.kind !== "exact") continue;
      if (!kinds.has(event.kind)) kinds.set(event.kind, []);
      kinds.get(event.kind).push(event); // in the run's own order: by time, then by sequence
    }
    return kinds;
  });
  const found = [];
  for (const kind of byKind[0].keys()) {
    const lists = byKind.map((kinds) => kinds.get(kind) ?? []), count = Math.min(...lists.map((list) => list.length));
    for (let n = 0; n < count; n += 1) found.push({ id: `${kind}#${n + 1}`, kind, n, events: lists.map((list) => list[n]), of: Math.max(...lists.map((list) => list.length)) });
  }
  return found;
}

/** How each run's own time is read from the playhead's: at equal time (`choice` null), or lined up at a choice of `lineupsOf`. */
export class Lineup {
  constructor(choice = null, count = 2) {
    this.choice = choice;
    this.events = choice ? choice.events.map((event) => event.time) : null;
    this.pins = Array.from({ length: count }, () => new Map()); // a playhead time -> the run's own time it stands for, exactly
    this.at = (k, time) => this.stop(k, time); // for the timeline: each run's own time on the playhead
  }

  /** The time of run k that the playhead's time stands for. */
  timeOf(k, time) {
    if (!this.choice || k === 0) return time;
    return this.pins[k].get(time) ?? time - this.events[0] + this.events[k];
  }

  /** The playhead's time that stands for run k's own time `time`: where it is drawn on a chart or a timeline. */
  playheadOf(k, time) {
    return !this.choice || k === 0 ? time : time - this.events[k] + this.events[0];
  }

  /** The same, kept as a stop of the playhead, so that the run is read at its own time exactly there. */
  stop(k, time) {
    const at = this.playheadOf(k, time);
    if (this.timeOf(k, at) !== time) this.pins[k].set(at, time);
    return at;
  }

  /** How much later than the playhead's time each run is read, in seconds (a difference of the events' own times). */
  get offsets() {
    return this.events ? this.events.map((time) => time - this.events[0]) : null;
  }
}
