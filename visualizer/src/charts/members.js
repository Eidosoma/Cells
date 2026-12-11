// What one member of a population's track costs to chart (docs/spatial_replay_v2/POPULATIONS.md, "A chart of a
// population's track names its member"; VIEWER_AND_PACKAGER.md, section 8). A member's series itself is the reader's own
// (src/spatial/series.js, `series.read(run, trackId, "bodies:17")`, at its row of each segment's epoch's table and within
// its life, by `run.memberRows` and `run.lifeOf`): the view's own reading of it went once the reader read it (revision
// 2.0, the view on the reader's own calls).

import { RANGE_LIMIT } from "../spatial/range.js";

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
