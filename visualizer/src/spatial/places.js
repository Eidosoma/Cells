// An entity's recorded places read whole, for the path a body has taken (src/lenses/spatial_path.js;
// docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 10): every saved sample of where one entity of one run was,
// as arrays of 64-bit numbers, and the kernels that work on them.
//
//   placeSource(run, entityId)        // which track records where the entity is in the world, or why none does
//   await readPlaces(run, source)     // { n, t, xyz, ok, segs, spans, limits, joins, stretches, ... }: its saved places
//   await readPlacesMany(run, sources) // the same for many entities (or members) at once, each chunk read once for all
//   rowAt(places, time, side)         // the last saved place at or before a time, on a side of it
//   stretchesOf(places)               // the unbroken stretches: rows that a straight line may join
//
// What is read is what the reader's own rules give (src/spatial/package.js), as for a series (src/spatial/series.js):
// a resource is held to its digest and a chunk to its checks as it is first read; a masked sample is no place; and
// there is no place of an entity outside its lifetime. Nothing here draws, and nothing here makes up a place between
// two saved samples.
//
// Whose places. An entity has a path where the run records where it is in the world, by the rule the view already has
// for a recorded place (src/lenses/spatial_inspector.js), kept to places given in the world: a `position` track that
// records the entity in the world's frame, or the origin of the entity's own frame where a `rigid_pose` moves that
// frame in the world. An illustration is no recorded place; a place given in a frame that itself moves, or that hangs
// from another by a phase, is not read here: its places in the world would be composed, not saved.
//
// What breaks a path. A straight line joins two saved places that follow one another only where the run itself has the
// body between them: both are places (not masked, and of an entity alive), both lie in one segment of the track's
// stream (a boundary is where the run says its state may jump), and, where the track interpolates, they are no
// further apart in time than the gap the track allows (`max_gap_s`: beyond it the reader gives the body no place
// between them). `stretches` are the runs of rows so joined.
//
// A path is copied out of the run's store as each chunk is read, in the same turn of the event loop, so that the store
// may let go of the chunk while the picture plays. Held, it costs 24 bytes a place, 8 for its time, and one for its
// mask where the track has masks or the entity a lifetime.

import { ReplayProblem, memberNumber, memberParts } from "./contract.js";

/** Copy `width` numbers a row, from the `first` of each row on, out of an array of the store into `out` from row `at` on. */
async function copyRows(store, id, first, width, out, at) {
  const descriptor = store.descriptor(id), chunks = descriptor.chunks, across = descriptor.shape.slice(1).reduce((product, size) => product * size, 1);
  for (const [k, chunk] of chunks.entries()) {
    // The chunk is copied in the turn its resource is found read: a seek of the picture may evict it right after.
    let view = store.chunk(id, k);
    for (let tries = 0; !view && tries < 4; tries += 1) {
      await store.read(chunk.resource);
      view = store.chunk(id, k);
    }
    if (!view) throw new ReplayProblem("resource.held", `${store.file}: the array ${JSON.stringify(id)} could not be held long enough to be read whole.`, store.file, `arrays.${id}`);
    const start = (at + chunk.row_start) * width;
    if (across === width && first === 0) out.set(view, start);
    else for (let row = 0; row < chunk.row_count; row += 1) for (let n = 0; n < width; n += 1) out[start + row * width + n] = view[row * across + first + n];
  }
}

const said = (run, id) => `“${run.entities.get(id)?.label ?? id}”`;

/**
 * Which track records where an entity is in the world: { entity, track, role, place, label } (the track, the array of
 * it that holds places, and the entity's place in each row), or { none } with the reason in words, to follow
 * "No path is drawn of …:".
 */
export function placeSource(run, entityId) {
  // A member of a population (revision 2.0, step 6: the views' ask): its places on its population's position track, read
  // at its row of each entry's epoch's table (readPlaces): { entity, track, role, member: its number, place: -1, label }.
  const parts = memberParts(entityId), number = parts && run.populations?.has(parts[0]) ? memberNumber(parts[1]) : null;
  if (number !== null) {
    const track = [...run.tracks.values()].find((one) => one.kind === "position" && one.population?.id === parts[0]);
    if (!track) return { none: `the run records no place of the member ${JSON.stringify(entityId)}: no position track of its population` };
    if (track.declared.origin?.kind === "illustrative") return { none: `the position of the member ${JSON.stringify(entityId)}, “${track.label}”, is an illustration` };
    if (track.frame && track.frame !== "world") return { none: `the position of the member ${JSON.stringify(entityId)} is given in the frame “${track.frame}”, not in the world: its places in the world are not saved as they stand` };
    return { entity: entityId, track, role: "value", member: number, place: -1, label: track.label };
  }
  const entity = run.entities.get(entityId);
  if (!entity) return { none: `the run has no part ${JSON.stringify(entityId)}` };
  // A population's position track lists no entity (its rows are its members', reached above by a member's id): passed by.
  const position = [...run.tracks.values()].find((track) => track.kind === "position" && track.entities?.includes(entityId));
  if (position) {
    if (position.declared.origin?.kind === "illustrative") return { none: `the position of ${said(run, entityId)}, “${position.label}”, is an illustration` };
    if (position.frame && position.frame !== "world") return { none: `the position of ${said(run, entityId)} is given in the frame “${position.frame}”, not in the world: its places in the world are not saved as they stand` };
    return { entity: entityId, track: position, role: "value", place: position.entities.indexOf(entityId), label: position.label };
  }
  const found = entity.frame_id ? run.frames.get(entity.frame_id) : null, frame = found?.sound ? found.frame : null;
  const pose = frame?.pose_track_id ? run.tracks.get(frame.pose_track_id) : null;
  if (!frame || !pose || pose.kind !== "rigid_pose") return { none: `the run records no place of its own for ${said(run, entityId)}: no position, and no pose that moves its frame` };
  if (frame.origin?.kind === "illustrative" || pose.declared.origin?.kind === "illustrative") return { none: `the place of ${said(run, entityId)} is an illustration` };
  if (frame.parent_frame_id !== "world") return { none: `the frame of ${said(run, entityId)} is moved in the frame “${frame.parent_frame_id}”, not in the world: its places in the world are not saved as they stand` };
  return { entity: entityId, track: pose, role: "position", place: pose.frames.indexOf(frame.frame_id), label: pose.label };
}

/** The entities of a run that have a path: [{ id, label }], in the order the run declares them. */
export function pathEntities(run) {
  return [...run.entities.values()].filter((entity) => !placeSource(run, entity.id).none).map((entity) => ({ id: entity.id, label: entity.label ?? entity.id }));
}

/** Saved places with none in them, and why. */
export function noPlaces(run, entityId, note) {
  return { runId: run.id, entity: entityId, trackId: null, stream: null, n: 0, t: new Float64Array(0), xyz: new Float64Array(0), ok: null, segs: new Int32Array(1), spans: [], limits: new Uint8Array(0), joins: new Float64Array(0), stretches: new Int32Array(0), low: [0, 0, 0], high: [0, 0, 0], note };
}

/**
 * An entity's saved places read whole (`source` as `placeSource` gives it). Resolves to
 *
 *   { n, t, xyz, ok, segs, spans, limits, joins, stretches, low, high, note }
 *     t          each saved place's time, one segment after another
 *     xyz        each saved place, three numbers a row, in the run's length unit and the world's frame
 *     ok         1 where the row is a place, 0 where it is masked or the entity is not alive; null: every row is one
 *     segs       where each segment's rows begin, and the count of all rows last
 *     spans      each segment's own support: { start, end, endInclusive }, as the reader holds it
 *     limits     1 for a segment whose last row is the state just before its end (a left-limit sample)
 *     joins      for each segment, the longest time two places may be apart and still be joined (Infinity: any)
 *     stretches  the unbroken stretches, [first row, row after the last] each (`stretchesOf`)
 *     low, high  the least and the greatest of each coordinate among the places
 *     note       null, or why nothing could be read
 */
export async function readPlaces(run, source) {
  const { track, role, place, entity } = source, store = run.store, member = source.member !== undefined;
  if (!store || (place < 0 && !member)) return noPlaces(run, entity, "This run did not save it.");
  // A member's place in each segment: its row of the entry's epoch's table (-1: not in it, and no place there).
  const rows = member ? new Map((await run.memberRows(entity, track.id)).map((item) => [item.segment, item.row])) : null;
  const segments = (run.streams.get(track.stream)?.segments ?? []).filter((segment) => track.entries.get(segment.id));
  const n = segments.reduce((sum, segment) => sum + segment.rows, 0);
  const masked = segments.some((segment) => track.entries.get(segment.id).arrays.validity);
  const t = new Float64Array(n), xyz = new Float64Array(3 * n);
  let ok = masked ? new Uint8Array(n).fill(1) : null;
  const segs = new Int32Array(segments.length + 1), limits = new Uint8Array(segments.length), joins = new Float64Array(segments.length), spans = [];
  let at = 0;
  for (const [g, segment] of segments.entries()) {
    const entry = track.entries.get(segment.id), policy = entry.policy?.[role];
    segs[g] = at;
    limits[g] = segment.leftLimit ? 1 : 0;
    spans.push({ start: segment.start, end: segment.end, endInclusive: segment.endInclusive });
    // Two places further apart than the track allows are not joined where the track interpolates between samples:
    // the reader gives the body no place there. A held place, or one read at its samples alone, has no such bound.
    joins[g] = policy === "linear" && Number.isFinite(entry.policy?.max_gap_s) ? entry.policy.max_gap_s : Infinity;
    await copyRows(store, segment.timeId, 0, 1, t, at);
    const here = member ? rows.get(segment.id) ?? -1 : place;
    if (here >= 0) {
      await copyRows(store, entry.arrays[role], 3 * here, 3, xyz, at);
      if (entry.arrays.validity) await copyRows(store, entry.arrays.validity, here, 1, ok, at);
    } else (ok ??= new Uint8Array(n).fill(1)).fill(0, at, at + segment.rows);
    at += segment.rows;
  }
  segs[segments.length] = n;
  if (member) {
    // A member's life, from its population's tables: no place outside it.
    const life = await run.lifeOf(entity);
    if (life && (life.birth_s !== null || life.death_s !== null)) {
      ok ??= new Uint8Array(n).fill(1);
      for (let g = 0; g < segments.length; g += 1) {
        for (let row = segs[g]; row < segs[g + 1]; row += 1) {
          const before = limits[g] && row === segs[g + 1] - 1, time = t[row], { birth_s: birth, death_s: death } = life;
          if (!(before ? (birth === null || birth < time) && (death === null || time <= death) : (birth === null || birth <= time) && (death === null || time < death))) ok[row] = 0;
        }
      }
    }
  }
  // No place of an entity outside its lifetime, whatever the arrays hold (specification, section 6.2). A segment's
  // left-limit sample is the state just before its time, and is judged on that side.
  const life = run.read?.lives?.get(entity);
  if (!member && (!life || life.birth_s !== null || life.death_s !== null)) {
    ok ??= new Uint8Array(n).fill(1);
    for (let g = 0; g < segments.length; g += 1) for (let row = segs[g]; row < segs[g + 1]; row += 1) if (!run.lives(entity, t[row], limits[g] && row === segs[g + 1] - 1 ? "before" : "at")) ok[row] = 0;
  }
  const places = { runId: run.id, entity, trackId: track.id, stream: track.stream, n, t, xyz, ok, segs, spans, limits, joins, stretches: null, low: [Infinity, Infinity, Infinity], high: [-Infinity, -Infinity, -Infinity], note: null };
  for (let row = 0; row < n; row += 1) {
    if (ok && !ok[row]) continue;
    for (let axis = 0; axis < 3; axis += 1) {
      const value = xyz[3 * row + axis];
      if (value < places.low[axis]) places.low[axis] = value;
      if (value > places.high[axis]) places.high[axis] = value;
    }
  }
  if (!(places.low[0] <= places.high[0])) (places.low = [0, 0, 0]), (places.high = [0, 0, 0]);
  places.stretches = stretchesOf(places);
  return places;
}

/**
 * Many entities' saved places at once (the reader's speed round, point 5: the trails of many bodies): for each of
 * `sources` (as `placeSource` gives them), the object `readPlaces` gives it, the same numbers in arrays of its own. The
 * entities whose places one track holds in one array (every body on one pose track, or one position track) are read
 * in one pass: each segment's resources asked for together, then each chunk of its times, of the array and of its mask
 * read once and each entity's columns copied out of it with its stride, in the same turn. The members of a population
 * on one track are read so too (the reader's speed round, again): each member's row of each segment's epoch's table
 * found as `readPlaces` finds it (memberRows: the tables read once, and held), then each chunk read once and each
 * member's columns at its row copied out of it, and its life from its population's tables held as `readPlaces` holds it.
 * Resolves to the list, in the order of `sources`.
 */
export async function readPlacesMany(run, sources) {
  const out = new Array(sources.length), store = run.store, groups = new Map(), crowds = new Map(), grouped = new Set();
  for (const [k, source] of sources.entries()) {
    if (source.none || !store) continue;
    const member = source.member !== undefined;
    if (!member && !(source.place >= 0)) continue;
    const key = `${source.track.id}\n${source.role}`, into = member ? crowds : groups;
    if (!into.has(key)) into.set(key, []);
    into.get(key).push(k);
    grouped.add(k);
  }
  // A source that names none (placeSource's { none }) gives null.
  for (const [k, source] of sources.entries()) if (!grouped.has(k)) out[k] = source.none ? null : await readPlaces(run, source);
  for (const members of groups.values()) {
    const { track, role } = sources[members[0]];
    const segments = (run.streams.get(track.stream)?.segments ?? []).filter((segment) => track.entries.get(segment.id));
    const n = segments.reduce((sum, segment) => sum + segment.rows, 0);
    const masked = segments.some((segment) => track.entries.get(segment.id).arrays.validity);
    const t = new Float64Array(n), xyz = members.map(() => new Float64Array(3 * n)), ok = members.map(() => (masked ? new Uint8Array(n).fill(1) : null));
    const segs = new Int32Array(segments.length + 1), limits = new Uint8Array(segments.length), joins = new Float64Array(segments.length), spans = [];
    let at = 0;
    for (const [g, segment] of segments.entries()) {
      const entry = track.entries.get(segment.id), policy = entry.policy?.[role];
      segs[g] = at;
      limits[g] = segment.leftLimit ? 1 : 0;
      spans.push({ start: segment.start, end: segment.end, endInclusive: segment.endInclusive });
      joins[g] = policy === "linear" && Number.isFinite(entry.policy?.max_gap_s) ? entry.policy.max_gap_s : Infinity;
      const arrays = [segment.timeId, entry.arrays[role], ...(entry.arrays.validity ? [entry.arrays.validity] : [])];
      // Every resource of the segment's chunks asked for together, then each chunk read once for every entity.
      await Promise.all([...new Set(arrays.flatMap((id) => store.descriptor(id).chunks.map((chunk) => chunk.resource)))].map((name) => store.read(name)));
      await copyRows(store, segment.timeId, 0, 1, t, at);
      await copyColumns(store, entry.arrays[role], members.map((k) => 3 * sources[k].place), 3, xyz, at);
      if (entry.arrays.validity) await copyColumns(store, entry.arrays.validity, members.map((k) => sources[k].place), 1, ok, at);
      at += segment.rows;
    }
    segs[segments.length] = n;
    for (const [m, k] of members.entries()) out[k] = placesOf(run, sources[k].entity, track, { n, t: Float64Array.from(t), xyz: xyz[m], ok: ok[m], segs: Int32Array.from(segs), spans: spans.map((span) => ({ ...span })), limits: Uint8Array.from(limits), joins: Float64Array.from(joins) });
  }
  for (const members of crowds.values()) {
    const { track, role } = sources[members[0]];
    // Each member's row of each segment's epoch's table (-1: not in it, and no place there), as readPlaces finds it.
    const rows = [];
    for (const k of members) rows.push(new Map((await run.memberRows(sources[k].entity, track.id)).map((item) => [item.segment, item.row])));
    const segments = (run.streams.get(track.stream)?.segments ?? []).filter((segment) => track.entries.get(segment.id));
    const n = segments.reduce((sum, segment) => sum + segment.rows, 0);
    const masked = segments.some((segment) => track.entries.get(segment.id).arrays.validity);
    const t = new Float64Array(n), xyz = members.map(() => new Float64Array(3 * n)), ok = members.map(() => (masked ? new Uint8Array(n).fill(1) : null));
    const segs = new Int32Array(segments.length + 1), limits = new Uint8Array(segments.length), joins = new Float64Array(segments.length), spans = [];
    let at = 0;
    for (const [g, segment] of segments.entries()) {
      const entry = track.entries.get(segment.id), policy = entry.policy?.[role];
      segs[g] = at;
      limits[g] = segment.leftLimit ? 1 : 0;
      spans.push({ start: segment.start, end: segment.end, endInclusive: segment.endInclusive });
      joins[g] = policy === "linear" && Number.isFinite(entry.policy?.max_gap_s) ? entry.policy.max_gap_s : Infinity;
      const here = rows.map((found) => found.get(segment.id) ?? -1), present = [...here.keys()].filter((m) => here[m] >= 0);
      const arrays = [segment.timeId, ...(present.length ? [entry.arrays[role], ...(entry.arrays.validity ? [entry.arrays.validity] : [])] : [])];
      await Promise.all([...new Set(arrays.flatMap((id) => store.descriptor(id).chunks.map((chunk) => chunk.resource)))].map((name) => store.read(name)));
      await copyRows(store, segment.timeId, 0, 1, t, at);
      if (present.length) {
        await copyColumns(store, entry.arrays[role], present.map((m) => 3 * here[m]), 3, present.map((m) => xyz[m]), at);
        if (entry.arrays.validity) await copyColumns(store, entry.arrays.validity, present.map((m) => here[m]), 1, present.map((m) => ok[m]), at);
      }
      for (const [m, row] of here.entries()) if (row < 0) (ok[m] ??= new Uint8Array(n).fill(1)).fill(0, at, at + segment.rows);
      at += segment.rows;
    }
    segs[segments.length] = n;
    for (const [m, k] of members.entries()) {
      // A member's life, from its population's tables: no place outside it (as readPlaces holds it).
      let mine = ok[m];
      const life = await run.lifeOf(sources[k].entity);
      if (life && (life.birth_s !== null || life.death_s !== null)) {
        mine ??= new Uint8Array(n).fill(1);
        for (let g = 0; g < segments.length; g += 1) {
          for (let row = segs[g]; row < segs[g + 1]; row += 1) {
            const before = limits[g] && row === segs[g + 1] - 1, time = t[row], { birth_s: birth, death_s: death } = life;
            if (!(before ? (birth === null || birth < time) && (death === null || time <= death) : (birth === null || birth <= time) && (death === null || time < death))) mine[row] = 0;
          }
        }
      }
      out[k] = placesOf(run, sources[k].entity, track, { n, t: Float64Array.from(t), xyz: xyz[m], ok: mine, segs: Int32Array.from(segs), spans: spans.map((span) => ({ ...span })), limits: Uint8Array.from(limits), joins: Float64Array.from(joins) }, true);
    }
  }
  return out;
}

/** Copy, for each of `firsts`, `width` numbers a row from that place of each row on, out of an array of the store into its
 *  own of `outs` from row `at` on: each chunk read once for all of them, in the turn it is found read. */
async function copyColumns(store, id, firsts, width, outs, at) {
  const descriptor = store.descriptor(id), across = descriptor.shape.slice(1).reduce((product, size) => product * size, 1);
  for (const [k, chunk] of descriptor.chunks.entries()) {
    let view = store.chunk(id, k);
    for (let tries = 0; !view && tries < 4; tries += 1) {
      await store.read(chunk.resource);
      view = store.chunk(id, k);
    }
    if (!view) throw new ReplayProblem("resource.held", `${store.file}: the array ${JSON.stringify(id)} could not be held long enough to be read whole.`, store.file, `arrays.${id}`);
    for (const [m, first] of firsts.entries()) {
      const out = outs[m], start = (at + chunk.row_start) * width;
      for (let row = 0; row < chunk.row_count; row += 1) for (let n = 0; n < width; n += 1) out[start + row * width + n] = view[row * across + first + n];
    }
  }
}

/** One entity's places, from its rows copied out (readPlacesMany): its lifetime held (a declared entity's; a member's is
 *  held by its caller), its least and greatest, its stretches, as `readPlaces` makes them. */
function placesOf(run, entity, track, { n, t, xyz, ok, segs, spans, limits, joins }, member = false) {
  const life = member ? null : run.read?.lives?.get(entity);
  if (!member && (!life || life.birth_s !== null || life.death_s !== null)) {
    ok ??= new Uint8Array(n).fill(1);
    for (let g = 0; g < spans.length; g += 1) for (let row = segs[g]; row < segs[g + 1]; row += 1) if (!run.lives(entity, t[row], limits[g] && row === segs[g + 1] - 1 ? "before" : "at")) ok[row] = 0;
  }
  const places = { runId: run.id, entity, trackId: track.id, stream: track.stream, n, t, xyz, ok, segs, spans, limits, joins, stretches: null, low: [Infinity, Infinity, Infinity], high: [-Infinity, -Infinity, -Infinity], note: null };
  for (let row = 0; row < n; row += 1) {
    if (ok && !ok[row]) continue;
    for (let axis = 0; axis < 3; axis += 1) {
      const value = xyz[3 * row + axis];
      if (value < places.low[axis]) places.low[axis] = value;
      if (value > places.high[axis]) places.high[axis] = value;
    }
  }
  if (!(places.low[0] <= places.high[0])) (places.low = [0, 0, 0]), (places.high = [0, 0, 0]);
  places.stretches = stretchesOf(places);
  return places;
}

/**
 * The unbroken stretches of saved places: an Int32Array of [first row, row after the last] for each. Two rows that
 * follow one another are in one stretch where both are places, both lie in one segment, and their times are no
 * further apart than the segment's `joins`. A place with no neighbour to join is a stretch of one row.
 */
export function stretchesOf(places) {
  const { n, t, ok, segs, joins } = places, found = [];
  for (let g = 0; g + 1 < segs.length; g += 1) {
    let first = -1;
    for (let row = segs[g]; row < segs[g + 1]; row += 1) {
      const here = !ok || ok[row] === 1;
      if (first >= 0 && (!here || t[row] - t[row - 1] > joins[g])) {
        found.push(first, row);
        first = -1;
      }
      if (here && first < 0) first = row;
    }
    if (first >= 0) found.push(first, segs[g + 1]);
  }
  return Int32Array.from(n ? found : []);
}

/**
 * The last saved row at or before a time, on a side of it: -1 where none is. The segment is chosen as the reader
 * chooses it (RunView.segmentAt): on the side `at`, the segment whose support holds the time; on the side `before`,
 * the one that reaches the time from before it. So at a boundary the side `before` ends on the earlier segment's last
 * row (its left-limit sample, where it has one), and the side `at` on the first row of the segment that begins there;
 * on an ordinary saved sample both sides end on that sample. A time in no segment ends on the last row before it.
 */
export function rowAt(places, time, side = "at") {
  const { t, segs, spans } = places;
  let g = -1;
  if (side === "before") {
    for (let k = spans.length - 1; k >= 0 && g < 0; k -= 1) if (spans[k].start < time && time <= spans[k].end) g = k;
  }
  if (g < 0 && side !== "before") g = spans.findIndex((span) => span.start <= time && (time < span.end || (time === span.end && span.endInclusive)));
  if (g < 0) {
    // In no segment on that side: every row of the segments that ended before the time.
    for (let k = spans.length - 1; k >= 0 && g < 0; k -= 1) if (spans[k].end <= time) g = k;
    return g < 0 ? -1 : segs[g + 1] - 1;
  }
  // The last row of that segment whose time is not after the time; none there: the last row of the segments before.
  let low = segs[g], high = segs[g + 1];
  while (low < high) {
    const middle = (low + high) >> 1;
    if (t[middle] <= time) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}
