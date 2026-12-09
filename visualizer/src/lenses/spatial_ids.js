// The ids by which the page names what can be chosen in the spatial replay's view (src/lenses/spatial.js): an entity of
// a run, `spatial:<run>:<entity>`; a point of a curve, `spatial-point:<run>:<curve track>:<point>`; a face of a
// surface, `spatial-face:<run>:<domain>:<epoch>:<place>`, by the epoch it is a face of and its place among that epoch's
// faces (an epoch's face ids, where it lists them, may be given to other faces in another epoch); and a place of a field
// given by a rule, `spatial-field:<run>:<field>:<x>,<y>,<z>`, the place in the field's frame that a press on its slice
// or its level surface probes (src/lenses/spatial_field.js), each number written as JavaScript writes it, which reads
// back as the same 64 bits. A run's id, a track's, a domain's, an epoch's and a field's are ids, with no colon, and stand
// first; an entity's id and a point's id may be any words, and are the tail.

export const entityId = (runId, entity) => `spatial:${runId}:${entity}`;
export const pointId = (runId, trackId, point) => `spatial-point:${runId}:${trackId}:${point}`;
export const faceId = (runId, domainId, epochId, place) => `spatial-face:${runId}:${domainId}:${epochId}:${place}`;
export const fieldId = (runId, field, place) => `spatial-field:${runId}:${field}:${place.map(String).join(",")}`;

/** A number as JavaScript writes one (String(number)), read back; NaN for any other words. */
const written = (words) => (/^-?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/.test(words) ? Number(words) : NaN);

/**
 * An id read: { runId, entityId } for an entity, { runId, trackId, pointId } for a point of a curve, { runId, domainId,
 * epochId, place } for a face of a surface, { runId, fieldId, at } for a place of a field (`at`: three finite numbers),
 * or null.
 */
export function parseId(id) {
  const field = /^spatial-field:([^:]+):([^:]+):([^,:]+),([^,:]+),([^,:]+)$/.exec(id || "");
  if (field) {
    const at = field.slice(3, 6).map(written);
    return at.every(Number.isFinite) ? { runId: field[1], fieldId: field[2], at } : null;
  }
  const face = /^spatial-face:([^:]+):([^:]+):([^:]+):(0|[1-9][0-9]*)$/.exec(id || "");
  if (face) return { runId: face[1], domainId: face[2], epochId: face[3], place: Number(face[4]) };
  const point = /^spatial-point:([^:]+):([^:]+):(.+)$/.exec(id || "");
  if (point) return { runId: point[1], trackId: point[2], pointId: point[3] };
  const [, runId, entity] = /^spatial:([^:]+):(.+)$/.exec(id || "") || [];
  return runId ? { runId, entityId: entity } : null;
}
