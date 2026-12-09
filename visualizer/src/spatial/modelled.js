// What models a part, and a body's model, as the reader keeps them (revision 2.0, step 8: docs/spatial_replay_v2/
// MODELLED_PARTS.md and BODY_MODELS.md). The validators have held every field before a reader reads it (check.js), so
// these read a sound view; what is not there is null or empty, never guessed. Nothing is resolved here: a piece's id is
// kept as the run wrote it, and the view looks it up in its own library. The view's card asked for these in its own
// spelling (docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 15): ReplayPackage.source, RunView.modelledBy,
// RunView.modelledEntry (the card's run.entry, a name the run's manifest entry holds), RunView.entitiesOfType, with
// RunView.physical, RunView.bodyModel and pairedEntries beside them.

import { NAMES } from "./contract.js";

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const isWords = (value) => typeof value === "string" && value.trim().length > 0;
const own = (object, key) => isObject(object) && Object.hasOwn(object, key);

/** A run's physical approximations, each an object with an id, in the order the run wrote them. */
export function entriesOf(view) {
  const list = view?.detail?.physical_approximation;
  return Array.isArray(list) ? list.filter((entry) => isObject(entry) && isWords(entry.id)) : [];
}

/** The manifest's declaration of each parameter, by its id: { parameter_id, label, unit }. */
export function declarationsOf(manifest) {
  const list = Array.isArray(manifest?.parameters) ? manifest.parameters : [];
  return new Map(list.filter((item) => isObject(item) && typeof item.parameter_id === "string").map((item) => [item.parameter_id, item]));
}

/**
 * One physical approximation as the reader keeps it: { id, label, applies, says, entry, pieces, parameters, reads, sets }.
 * `pieces` are [{ id, role }] as written; `parameters` [{ parameter_id, value, source, declaration }], each with the
 * manifest's declaration ({ parameter_id, label, unit }) of its parameter; `reads` { tracks, fields } and `sets` { tracks,
 * event_kinds }, each list empty where not given. `entry` is the run's own object, every other field of it as written.
 */
export function physicalOf(entry, declarations) {
  const list = (object, key) => (own(object, key) && Array.isArray(object[key]) ? [...object[key]] : []);
  return {
    id: entry.id,
    label: isWords(entry.label) ? entry.label : null,
    applies: entry.applies_to,
    says: entry.says,
    entry,
    pieces: list(entry, "pieces").map((piece) => ({ id: piece.id, role: piece.role })),
    parameters: list(entry, "parameters").map((item) => ({ parameter_id: item.parameter_id, value: item.value, source: item.source, declaration: declarations.get(item.parameter_id) ?? null })),
    reads: { tracks: list(entry.reads, "tracks"), fields: list(entry.reads, "fields") },
    sets: { tracks: list(entry.sets, "tracks"), event_kinds: list(entry.sets, "event_kinds") },
  };
}

/** The tracks that record an entity (its id among their entities) and its own declared shapes, in the view's order. */
export function partOf(view, entityId) {
  const tracks = (Array.isArray(view?.tracks) ? view.tracks : []).filter((track) => isObject(track) && Array.isArray(track.entity_ids) && track.entity_ids.includes(entityId)).map((track) => track.track_id);
  const shapes = (Array.isArray(view?.representations) ? view.representations : []).filter((shape) => isObject(shape) && shape.entity_id === entityId).map((shape) => shape.representation_id);
  return { entityId, trackIds: tracks, shapeIds: shapes };
}

/**
 * The entries that apply to an entity, to one of its tracks or to one of its shapes, each with which: [{ entry, run,
 * entity, tracks, shapes }], `run` true where the entry speaks of the whole run (and the rest empty), else `entity` whether
 * it names the entity and `tracks` and `shapes` those of its own it names. In the run's order.
 */
export function modelledBy(view, entityId) {
  const part = partOf(view, entityId);
  return entriesOf(view).flatMap((entry) => {
    const to = entry.applies_to;
    if (to === "run") return [{ entry, run: true, entity: false, tracks: [], shapes: [] }];
    if (!isObject(to)) return [];
    const entity = Array.isArray(to.entities) && to.entities.includes(entityId);
    const tracks = Array.isArray(to.tracks) ? part.trackIds.filter((id) => to.tracks.includes(id)) : [];
    const shapes = Array.isArray(to.representations) ? part.shapeIds.filter((id) => to.representations.includes(id)) : [];
    return entity || tracks.length || shapes.length ? [{ entry, run: false, entity, tracks, shapes }] : [];
  });
}

/** The declared entities of a type, their ids in the run's order. */
export function entitiesOfType(view, type) {
  return (Array.isArray(view?.entities) ? view.entities : []).filter((entity) => isObject(entity) && entity.type === type && typeof entity.id === "string").map((entity) => entity.id);
}

/**
 * Two runs' physical approximations set beside each other (MODELLED_PARTS.md, "Two runs that model one thing at
 * different detail"): entries of one id correspond, as entities and tracks of one id do, with no entry in the
 * comparison's `pairs`. { paired: [{ id, a, b }], only: [{ id, run: "a" | "b", entry }] }, in the first run's order,
 * then the second's.
 */
export function pairedEntries(viewA, viewB) {
  const a = entriesOf(viewA), b = entriesOf(viewB), inB = new Map(b.map((entry) => [entry.id, entry])), inA = new Set(a.map((entry) => entry.id));
  const paired = a.filter((entry) => inB.has(entry.id)).map((entry) => ({ id: entry.id, a: entry, b: inB.get(entry.id) }));
  const only = [...a.filter((entry) => !inB.has(entry.id)).map((entry) => ({ id: entry.id, run: "a", entry })), ...b.filter((entry) => !inA.has(entry.id)).map((entry) => ({ id: entry.id, run: "b", entry }))];
  return { paired, only };
}

/**
 * A body's model as the view's binding needs it (BODY_MODELS.md; VIEWER_AND_PACKAGER.md, section 9), or null where the run
 * declares none for the entity: { id, entity, kind, taxon, origin, pose: { frame }, shape: { representation, standsFor },
 * turning: [{ entity, frame, role, leaves, foot, state }], places: [{ track, place, of, display }] }. `taxon` is a whole
 * number or null; a turning part's `state` its categorical track or null; a place's `of` ("body" or "turning") the
 * registry's. Each binding replaces one of the convention's guesses (src/bodies/binding.js; the report of step 8 lists which).
 */
export function bodyModelOf(view, entityId) {
  const list = Array.isArray(view?.body_models) ? view.body_models : [];
  const found = list.find((model) => isObject(model) && model.entity_id === entityId);
  if (!found) return null;
  const kind = NAMES.body_kinds[found.kind], ports = isObject(found.ports) ? found.ports : {};
  return {
    id: found.body_model_id,
    entity: found.entity_id,
    kind: found.kind,
    taxon: own(found, "taxon") ? found.taxon : null,
    origin: found.origin,
    pose: own(ports, "pose") ? { frame: ports.pose.frame_id } : null,
    shape: own(ports, "shape") ? { representation: ports.shape.representation_id, standsFor: ports.shape.stands_for } : null,
    turning: (Array.isArray(ports.turning) ? ports.turning : []).map((part) => ({ entity: part.entity_id, frame: part.frame_id, role: part.role, leaves: part.leaves, foot: part.foot, state: own(part, "state_track_id") ? part.state_track_id : null })),
    places: (Array.isArray(ports.places) ? ports.places : []).map((item) => ({ track: item.track_id, place: item.place, of: kind?.places?.[item.place]?.of ?? null, display: item.display })),
  };
}

/**
 * What made the package, where the manifest's `provenance.source` has one of the recorder's three forms
 * (MODELLED_PARTS.md, "The revision a run was made at", answer 5): { form: "snapshot", git_revision, clean, patch_sha256,
 * snapshot_manifest_sha256, snapshot_name }, { form: "checkout", says } or { form: "producer", name, revision, clean,
 * patch_sha256, says }; anything else is passed over: null. Each form is held to the keys and the forms the recorder
 * writes (src/cells/records/spatial_replay.py), as the view's card held it (spatial_modelled.js, sourceOf). The validators
 * read no field of provenance.
 */
export function sourceOf(manifest) {
  const source = manifest?.provenance?.source;
  if (!isObject(source)) return null;
  const keys = Object.keys(source), only = (allowed) => keys.every((key) => allowed.includes(key));
  const hex = (value, n) => typeof value === "string" && new RegExp(`^[0-9a-f]{${n}}$`).test(value);
  const short = (value) => typeof value === "string" && value.trim().length > 0 && value.length <= 200 && !/[\n\r]/.test(value);
  if (source.frozen_snapshot === false && only(["frozen_snapshot", "says"]) && isWords(source.says)) return { form: "checkout", says: source.says };
  if (source.frozen_snapshot === true && only(["frozen_snapshot", "git_revision", "clean", "patch_sha256", "snapshot_manifest_sha256", "snapshot_name"]) && hex(source.git_revision, 40) && typeof source.clean === "boolean" && hex(source.patch_sha256, 64) && hex(source.snapshot_manifest_sha256, 64) && short(source.snapshot_name)) {
    return { form: "snapshot", git_revision: source.git_revision, clean: source.clean, patch_sha256: source.patch_sha256, snapshot_manifest_sha256: source.snapshot_manifest_sha256, snapshot_name: source.snapshot_name };
  }
  if (source.engine === false && only(["engine", "name", "revision", "clean", "patch_sha256", "says"]) && short(source.name) && short(source.revision) && typeof source.clean === "boolean" && (source.patch_sha256 === undefined || hex(source.patch_sha256, 64)) && (source.says === undefined || isWords(source.says))) {
    return { form: "producer", name: source.name, revision: source.revision, clean: source.clean, patch_sha256: source.patch_sha256 ?? null, says: source.says ?? null };
  }
  return null;
}
