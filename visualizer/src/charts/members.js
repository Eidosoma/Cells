// One member of a population read whole, for the charts (docs/spatial_replay_v2/POPULATIONS.md, "A chart of a
// population's track names its member"; VIEWER_AND_PACKAGER.md, section 8): every saved sample of one member of one
// track of a population, as arrays of 64-bit numbers, in the form a series of an entity has (src/spatial/series.js), so
// that every kernel a chart draws with reads it as it reads any series.
//
//   await memberSeries(series, run, trackId, "bodies:17")   // { t, v, ok, segs, limits, held, n, note, ... }
//
// A member has no place of its own in a track's rows: in each segment it stands at its row of the table of the
// segment's epoch, found by its number (the table's `numbers`, strictly increasing), and in a segment whose epoch's table
// does not list it, it has no value. Its life is its row of that table, the reader's own rule (RunView.population's
// reader: aliveAt): no value outside it, whatever the arrays hold. A masked sample is no value; a category is a number
// its quantity names. Nothing is made for any other member: one place of each row is copied.
//
// Kept in the store of series the view keeps (`series.cache`, under a key of its own), and let go with it. A series of
// a member costs what any series does: 9 bytes a sample, and its times once for every track of its stream.

import { ReplayProblem } from "../spatial/contract.js";
import { RANGE_LIMIT } from "../spatial/range.js";
import { emptySeries } from "../spatial/series.js";
import { numberOf, rowOf } from "../lenses/spatial_population.js";

/**
 * The bytes of a run's resources a member's chart is read from at most (POPULATIONS.md, "What the reader keeps": one
 * member's value over the whole run is one place of every row, so charting it reads the whole track; a chart of a member
 * is offered where that fits the reader's budget). The same bound as one member of a quantity's own range
 * (src/spatial/range.js, RANGE_LIMIT).
 */
export const MEMBER_LIMIT = RANGE_LIMIT;

/** The bytes of the resources a member's series of a population's track would read: every row of its values and its masks. */
export function memberBytes(run, trackId) {
  const track = run.tracks.get(trackId), store = run.store, names = new Set();
  if (!track || !store) return 0;
  for (const entry of track.entries.values()) for (const id of [entry?.arrays.value, entry?.arrays.validity].filter(Boolean)) for (const chunk of store.descriptor(id).chunks) names.add(chunk.resource);
  return [...names].reduce((sum, name) => sum + (store.index.resources[name]?.byte_length ?? 0), 0);
}

/** Whether a member's series of a population's track fits what a chart of a member reads (MEMBER_LIMIT). */
export const memberFits = (run, trackId) => memberBytes(run, trackId) <= MEMBER_LIMIT;

/** The numbers of one place of every row of an array of one segment, copied into `out` from row `at` on. */
async function copyPlace(store, id, place, out, at) {
  const descriptor = store.descriptor(id), chunks = descriptor.chunks, across = descriptor.shape.slice(1).reduce((product, size) => product * size, 1);
  for (const [k, chunk] of chunks.entries()) {
    // The chunk is copied in the turn its resource is found read: a seek of the picture may evict it right after.
    let view = store.chunk(id, k);
    for (let tries = 0; !view && tries < 4; tries += 1) {
      await store.read(chunk.resource);
      view = store.chunk(id, k);
    }
    if (!view) throw new ReplayProblem("resource.held", `${store.file}: the array ${JSON.stringify(id)} could not be held long enough to be read whole.`, store.file, `arrays.${id}`);
    for (let row = 0; row < chunk.row_count; row += 1) out[at + chunk.row_start + row] = view[row * across + place];
  }
}

/** An epoch's table, read whole through the run's store: what each resource it needs is read for, as often as it must be. */
async function tableOf(run, population, epochId) {
  const epoch = population.epochOf(epochId);
  for (let tries = 0; tries < 4; tries += 1) {
    const needs = new Set(), table = population.tableOf(epoch, needs, new Set());
    if (table !== undefined) return table;
    for (const name of needs) await run.store.read(name);
  }
  return null;
}

/** An empty series of a member, and why: the form `emptySeries` gives an entity's. */
const none = (run, trackId, memberId, note) => ({ ...emptySeries({ id: run.id, tracks: new Map() }, trackId, memberId, note), entity: memberId });

/**
 * One member of a population's track read whole (`memberId`, the member's id), kept in `series` (the view's store of
 * series, src/spatial/series.js) under a key of its own. Resolves to a series, never rejects: what could not be read is
 * said in its `note`, and it then has no sample.
 */
export function memberSeries(series, run, trackId, memberId) {
  const key = `${run.id}\n${trackId}\n@${memberId}`;
  if (!series.cache.has(key)) {
    series.cache.set(
      key,
      readMember(series, run, trackId, memberId).catch((error) => {
        if (error?.name === "AbortError") series.cache.delete(key);
        return none(run, trackId, memberId, String(error?.says || error?.message || error));
      })
    );
  }
  return series.cache.get(key);
}

async function readMember(series, run, trackId, memberId) {
  const track = run.tracks.get(trackId), store = run.store, population = track?.population ?? null, number = numberOf(memberId);
  if (!track || !store) return none(run, trackId, memberId, "This run did not save it.");
  if (!population) return none(run, trackId, memberId, "Its track is of no population the reader holds.");
  if (number === null) return none(run, trackId, memberId, `${JSON.stringify(memberId)} is no member's id, written the one way.`);
  if (track.onPoints || track.members || !(Object.keys(track.layout ?? {}).length === 1 && track.layout.value === 1)) return none(run, trackId, memberId, "Not one number for each member: it is not charted.");
  // One member's value over the run is one place of every row: past the reader's budget for it, it is not read at all.
  const bytes = memberBytes(run, trackId);
  if (bytes > MEMBER_LIMIT) return none(run, trackId, memberId, `One member's series of it is one place of every row of ${(bytes / 1e6).toFixed(1)} MB of the run's resources, past the ${MEMBER_LIMIT / 1048576} MiB a chart of one member reads: it is not charted here. A member's own tracks, where it has them, are charted as any entity's.`);
  const segments = (run.streams.get(track.stream)?.segments ?? []).filter((segment) => track.entries.get(segment.id));
  const n = segments.reduce((sum, segment) => sum + segment.rows, 0);
  const t = segments.length ? await series.timesOf(run, segments) : new Float64Array(0);
  const v = new Float64Array(n), ok = new Uint8Array(n);
  const segs = new Int32Array(segments.length + 1), limits = new Uint8Array(segments.length), policies = [];
  let at = 0, listed = false;
  for (const [g, segment] of segments.entries()) {
    const entry = track.entries.get(segment.id), table = await tableOf(run, population, entry.epoch);
    segs[g] = at;
    limits[g] = segment.leftLimit ? 1 : 0;
    policies.push(entry.policy.value);
    // Its row of the table of the segment's epoch: none where the table does not list it, and then no value here.
    const place = table ? rowOf(table.numbers, number) : -1;
    if (place >= 0) {
      listed = true;
      await copyPlace(store, entry.arrays.value, place, v, at);
      if (entry.arrays.validity) await copyPlace(store, entry.arrays.validity, place, ok, at);
      else ok.fill(1, at, at + segment.rows);
      // No value outside its life, by the reader's own rule; a segment's left-limit sample on the side before.
      for (let row = at; row < at + segment.rows; row += 1) if (ok[row] && population.aliveAt(number, t[row], limits[g] && row === at + segment.rows - 1 ? "before" : "at") !== true) ok[row] = 0;
    }
    at += segment.rows;
  }
  segs[segments.length] = n;
  if (!listed) return none(run, trackId, memberId, `No table of the population ${JSON.stringify(population.id)} in this run lists ${memberId}.`);
  // A category is a number its quantity names, where it is not masked: the reader's own rule, held here too.
  if (track.categories) {
    for (let row = 0; row < n; row += 1) {
      if (!ok[row] || Object.hasOwn(track.categories, String(v[row]))) continue;
      throw new ReplayProblem("quantity.category", `${run.entry.view}: the categorical track ${JSON.stringify(trackId)} stores ${v[row]}, which its categories (${Object.keys(track.categories).join(", ")}) do not name.`, run.entry.view, `tracks.${trackId}`);
    }
  }
  return { runId: run.id, trackId, entity: memberId, member: null, place: -1, n, t, v, ok, segs, limits, policies, held: policies.length > 0 && policies.every((policy) => policy === "hold"), sampleOnly: policies.includes("sample_only"), note: null };
}
