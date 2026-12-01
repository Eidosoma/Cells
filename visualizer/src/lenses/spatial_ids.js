// The ids by which the page names what can be chosen in the spatial replay's view (src/lenses/spatial.js): an entity of
// a run, `spatial:<run>:<entity>`, and a point of a curve, `spatial-point:<run>:<curve track>:<point>`. A run's id and a
// track's id are ids, with no colon, and stand first; an entity's id and a point's id may be any words, and are the tail.

export const entityId = (runId, entity) => `spatial:${runId}:${entity}`;
export const pointId = (runId, trackId, point) => `spatial-point:${runId}:${trackId}:${point}`;

/** An id read: { runId, entityId } for an entity, { runId, trackId, pointId } for a point of a curve, or null. */
export function parseId(id) {
  const point = /^spatial-point:([^:]+):([^:]+):(.+)$/.exec(id || "");
  if (point) return { runId: point[1], trackId: point[2], pointId: point[3] };
  const [, runId, entity] = /^spatial:([^:]+):(.+)$/.exec(id || "") || [];
  return runId ? { runId, entityId: entity } : null;
}
