// A field's value along a chosen body's path, as a chart (revision 2.0, step 6; docs/spatial_replay_v2/FIELDS.md, "How the
// view would draw it": a value along a body's path). Where the run recorded it (a quantity `sampled_from` the field that
// lists the body), that is charted, as recorded, by the workbench. Where it did not, the viewer works it out: at each
// saved time of the field on a grid, the field's value (`run.field`, at level 0) at the body's place then (its recorded
// place, as the view gives it: PickedEntity.place), and nothing between saved times. The chart says that it is the
// viewer's own working out, stands apart from recorded series (on the card, under the field, never on the workbench among
// them), and reads no more than the reader's budget: where the bricks its places need would pass it, it stops there and
// says so. A saved row is charted only once its run's whole check has held it (spatial_checks.js): the working out waits
// for the check, and a run the check refused is charted not at all.

import { BUDGET } from "./spatial_field_grid.js";
import { entityId } from "./spatial_ids.js";
import { sampledFrom } from "../spatial/fields.js";

/** The track of a run that records a field's value as a body met it (`sampled_from` the field, listing the body), or null. */
export function recordedAlong(run, fieldId, bodyId) {
  for (const track of run.tracks.values()) if (sampledFrom(track) === fieldId && track.entities?.includes(bodyId)) return track;
  return null;
}

/** A place of the world in a field's frame at a time, or null where the frame has no place then. */
function inFieldFrame(run, field, place, time) {
  if (field.frame_id === "world") return place;
  const frame = run.frame(field.frame_id, time, "at");
  if (!frame.available) return null;
  // Back through the frame's place and turn: q* (p - position) q.
  const [x, y, z, w] = frame.orientation, p = place.map((value, a) => value - frame.position[a]);
  const tx = 2 * (-y * p[2] + z * p[1]), ty = 2 * (-z * p[0] + x * p[2]), tz = 2 * (-x * p[1] + y * p[0]);
  return [p[0] + w * tx + (-y * tz + z * ty), p[1] + w * ty + (-z * tx + x * tz), p[2] + w * tz + (-x * ty + y * tx)];
}

/**
 * The field's value along a body's path, worked out by the viewer: { series, read, stopped, why } where `series` has the
 * form of a chart's series (src/spatial/series.js), kept at its samples only (a value at each of the field's saved times
 * in an epoch on a grid, none between), `read` the bytes its places' bricks came to, `stopped` the time past which it was
 * not worked out (the budget), and `why` where there is nothing to chart. `view` is the lens (its inspector gives a
 * body's recorded place, its series store the field's saved times).
 */
export async function workedAlong(view, arm, field, bodyId, { budget = BUDGET } = {}) {
  const run = arm.run;
  // The field's saved times, segment after segment, as the reader gives them (`fieldTimes`): their chunks read first.
  let saved = run.fieldTimes(field.field_id);
  for (let tries = 0; saved.status === "loading" && tries < 4; tries += 1) {
    await Promise.all(saved.resources.map((name) => run.store.read(name)));
    saved = run.fieldTimes(field.field_id);
  }
  if (saved.status !== "times") return { why: saved.status === "loading" ? "the field's saved times could not be read" : "the field has no saved values on a grid in this run" };
  const body = view.inspector.find(entityId(run.id, bodyId));
  if (!body) return { why: `this run has no part ${JSON.stringify(bodyId)}` };
  const segments = saved.segments, times = saved.times;
  const n = times.length, t = new Float64Array(n), v = new Float64Array(n), ok = new Uint8Array(n), segs = new Int32Array(segments.length + 1), limits = new Uint8Array(segments.length);
  let at = 0;
  segments.forEach((segment, g) => {
    segs[g] = at;
    limits[g] = segment.leftLimit ? 1 : 0;
    at += segment.rows;
  });
  segs[segments.length] = n;
  let read = 0, stopped = null;
  const checks = view.checks ?? null;
  for (let k = 0; k < n; k += 1) {
    t[k] = times[k];
    const side = limitAt(segs, limits, k) ? "before" : "at";
    // Charted only where the run's whole check has held the field's saved row then (spatial_checks.js, `held`): it waits
    // for the check to hold it, and a run the check refused is charted not at all.
    if (checks && !checks.held(run, field.field_id, t[k], side)) {
      const time = t[k];
      if (!(await checks.until(run, () => checks.held(run, field.field_id, time, side)))) return { why: checks.refused(run) ? "the reader's whole check refused this run: nothing of it is charted" : "the reader's whole check of this run did not hold the field's saved rows, and none is charted" };
    }
    // The body's recorded place then: what the run's shapes need at that time, read as a seek reads it.
    await run.prepare(t[k], { side });
    const where = body.place(t[k], side);
    if (where.none || !where.at) continue;
    const place = inFieldFrame(run, field, where.at, t[k]);
    if (!place) continue;
    // Level 0's bricks about the place, at that saved time: counted against the budget before they are read.
    const epoch = field.epochs.find((item) => item.grid && item.start_s <= t[k] && (item.end_s === null || t[k] < item.end_s || (side === "before" && t[k] <= item.end_s)));
    if (!epoch) continue;
    const cell = [0, 1, 2].map((a) => Math.floor((place[a] - epoch.grid.low[a]) / epoch.grid.spacing[a])), box = { low: cell.map((c) => c - 1), high: cell.map((c) => c + 2) };
    let need = run.fieldNeeds(field.field_id, t[k], { side, level: 0, box });
    // The stream's times that place the rows, where they are not held: read first (a few bytes), then what they need.
    for (let round = 0; need.status === "loading" && round < 3; round += 1) {
      await run.prepareField(field.field_id, t[k], { side, level: 0, box, budget: Math.max(0, budget - read) });
      need = run.fieldNeeds(field.field_id, t[k], { side, level: 0, box });
    }
    if (need.status === "loading" || (need.status === "grid" && read + need.bytes > budget)) {
      stopped = t[k];
      break;
    }
    if (need.status === "grid" && need.bytes > 0) await run.prepareField(field.field_id, t[k], { side, level: 0, box, budget });
    read += need.status === "grid" ? need.bytes : 0;
    const member = view.fields?.of(arm)?.source.member ?? 0;
    let found = run.field(field.field_id, place, t[k], side, { level: 0, member });
    // While the run's whole check runs it lets go of the rows it has read, ours among them: read again, never a gap.
    for (let round = 0; found.status === "loading" && checks?.running(run) && round < 3; round += 1) {
      await run.prepareField(field.field_id, t[k], { side, level: 0, box, budget });
      found = run.field(field.field_id, place, t[k], side, { level: 0, member });
    }
    if (found.value !== undefined && (found.status === "saved" || found.status === "held")) {
      v[k] = found.value;
      ok[k] = 1;
    }
  }
  const series = { runId: run.id, trackId: `field:${field.field_id}@${bodyId}`, entity: bodyId, member: null, place: -1, n, t, v, ok, segs, limits, policies: segments.map(() => "sample_only"), held: false, sampleOnly: true, note: null };
  return { series, read, stopped };
}

/** Whether row k is a segment's last and the segment ends on the state just before its time (a left limit). */
function limitAt(segs, limits, k) {
  for (let g = 0; g < limits.length; g += 1) if (k === segs[g + 1] - 1) return Boolean(limits[g]);
  return false;
}
