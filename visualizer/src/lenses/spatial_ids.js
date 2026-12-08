// The ids by which the page names what can be chosen in the spatial replay's view (src/lenses/spatial.js): an entity of
// a run, `spatial:<run>:<entity>`; a point of a curve, `spatial-point:<run>:<curve track>:<point>`; and a face of a
// surface, `spatial-face:<run>:<domain>:<epoch>:<place>`, by the epoch it is a face of and its place among that epoch's
// faces (an epoch's face ids, where it lists them, may be given to other faces in another epoch). A run's id, a track's,
// a domain's and an epoch's are ids, with no colon, and stand first; an entity's id and a point's id may be any words,
// and are the tail.

export const entityId = (runId, entity) => `spatial:${runId}:${entity}`;
export const pointId = (runId, trackId, point) => `spatial-point:${runId}:${trackId}:${point}`;
export const faceId = (runId, domainId, epochId, place) => `spatial-face:${runId}:${domainId}:${epochId}:${place}`;

/**
 * An id read: { runId, entityId } for an entity, { runId, trackId, pointId } for a point of a curve, { runId, domainId,
 * epochId, place } for a face of a surface, or null.
 */
export function parseId(id) {
  const face = /^spatial-face:([^:]+):([^:]+):([^:]+):(0|[1-9][0-9]*)$/.exec(id || "");
  if (face) return { runId: face[1], domainId: face[2], epochId: face[3], place: Number(face[4]) };
  const point = /^spatial-point:([^:]+):([^:]+):(.+)$/.exec(id || "");
  if (point) return { runId: point[1], trackId: point[2], pointId: point[3] };
  const [, runId, entity] = /^spatial:([^:]+):(.+)$/.exec(id || "") || [];
  return runId ? { runId, entityId: entity } : null;
}
