// Where a state changes, for the playhead's steps (src/spatial/playhead.js; docs/spatial_replay_v2/SPECIFICATION.md,
// sections 9.3 and 13.2): the times at which a held or a categorical quantity of one entity takes another value, and
// the places the playhead can rest at them.
//
//   changesOf(series)                     the times a series' state changes, from its saved samples alone
//   await sidesAt(run, series, time)      what the reader itself gives just before a time and at it
//   await neighbourChange(...)            the place before or after a place of the playhead, among some changes
//
// A place is a time and a side, as the playhead keeps it: "at" a change is the state from that time on, and "before"
// it the state the run had up to it. Times are compared exactly: a change is at the 64-bit time of the sample that
// saves it, and no slack is added to find the next one. Whether a change has a "before" to rest at is not worked out
// here: the reader is asked for the state on both sides (RunView.sample), and where it gives the same on both (a state
// kept at its samples only has no value between them) the step rests "at" it alone.
//
// It draws nothing, and runs in Node as it does in a browser.

import { changeRows } from "./series.js";

/**
 * The times at which a series' state changes, in order, each once: the time of every saved sample whose value is not
 * the value of the sample before it (a missing sample is a state of its own: no value). A cut saves a time twice, the
 * state just before it and the state at it: that is one change.
 */
export function changesOf(series) {
  const rows = changeRows(series), times = [];
  for (const row of rows) if (!times.length || times[times.length - 1] !== series.t[row]) times.push(series.t[row]);
  return Float64Array.from(times);
}

/** What a sample of the reader says, as one comparable thing: its value, or that there is none. */
const stateOf = (sample) => (sample.status === "unavailable" ? "none" : `value ${sample.value}`);

/**
 * The state of a series' entity just before a time and at it, as the reader gives them: { before, at, differ }. What
 * the two samples need is read first, through the run's store and with no seek of the run's own, so that the picture's
 * own reading is not disturbed.
 */
export async function sidesAt(run, series, time) {
  for (let tries = 0; tries < 4; tries += 1) {
    const needs = new Set(), keep = new Set();
    run.touch(series.trackId, time, "at", needs, keep);
    run.touch(series.trackId, time, "before", needs, keep);
    for (const name of needs) await run.store.read(name);
    // A series of one member of a quantity that lists members is asked of that member; a member is named to the
    // reader only of such a quantity, which gives no value of another track asked with one.
    const of = series.member == null ? { entity: series.place } : { entity: series.place, member: series.member };
    const at = run.sample(series.trackId, time, "at", of), before = run.sample(series.trackId, time, "before", of);
    if (at.status === "loading" || before.status === "loading") continue; // let go of meanwhile: read again
    return { before, at, differ: stateOf(before) !== stateOf(at) };
  }
  return { before: null, at: null, differ: false };
}

/**
 * The place before or after a place of the playhead, among changes. `changes` is a list of { time, sides }, in the
 * order of `time` and each time once: `time` is the playhead's own time of a change, and `sides()` resolves to whether
 * the state just before it is another than the state at it (asked only of the one or two changes a step looks at). At
 * one time "before" comes first. Returns { time, side }, or null where there is no change that way.
 */
export async function neighbourChange(changes, time, direction, side = "at") {
  // The first change not before the playhead's time.
  let low = 0, high = changes.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (changes[middle].time < time) low = middle + 1;
    else high = middle;
  }
  const here = low < changes.length && changes[low].time === time ? changes[low] : null;
  if (direction > 0) {
    // From just before a change, the change itself; else the next one, rested before it first where it has a before.
    if (here && side === "before") return { time, side: "at" };
    const next = changes[here ? low + 1 : low];
    if (!next) return null;
    return { time: next.time, side: (await next.sides()) ? "before" : "at" };
  }
  if (here && side === "at" && (await here.sides())) return { time, side: "before" };
  const previous = changes[low - 1];
  return previous ? { time: previous.time, side: "at" } : null;
}
