// The binding of a run's bodies to a body model (docs/spatial_replay_v2/BODY_MODELS.md; DECISIONS.md, decision 15, c).
//
// A binding says which entity and which track of a run feed which port of a model (src/bodies/body_model.js). A run
// that lists `body_models` (body_model@1) declares its bindings itself, one entry for each body, and the view reads each
// entry as the reader keeps it (RunView.bodyModels, src/spatial/modelled.js): `bindByEntries`. Each field of an entry
// replaces one of the convention's guesses (BODY_MODELS.md, "What the convention could not know"):
//   entity              which entity is the body (1), in place of the one entity a recorded pose moves;
//   pose.frame          the frame a rigid pose moves, in place of the body's frame found by that pose;
//   shape               the declared shape the model stands in place of, and so the one it hides (7), in place of the
//                       first capsule of the body and every shape of a bound entity; `standsFor`, which surface of the
//                       body that shape is (2), in place of the cell membrane taken;
//   taxon               the organism whose sizes the picture takes (3), in place of the viewer's bound of a factor of two;
//   turning[].role      what each part is (4), in place of every frame hung by a phase taken as a flagellum;
//   turning[].leaves    which way along its axis the part leaves the body (5), in place of the end that faces away;
//   turning[].foot      whether the part stands on its mount or is placed by the kind's rule (10), in place of the mount
//                       read from the frame's origin;
//   turning[].state     the part's categorical state, in place of the first quantity with categories that records it;
//   places[]            which quantity is shown at which place, and how (6), in place of any quantity of the body on the
//                       envelope and any of the parts on the threads.
// A thread's form (8) and a state's words (9) are answered by no field.
//
// The convention (`bindByConvention`) stays for a run that lists none, and only for it; what it binds is marked
// `guessed`, and the view says on the page that it guessed. Its rules, read from the run's own declarations:
//   the body           the one entity whose frame a recorded rigid pose moves in the world;
//   how it lies        the capsule the run declares for that entity in that frame, where it declares one;
//   its turning parts  the entities whose frames hang from the body's frame by a phase attachment, in the order the
//                      run declares their frames, each on the mount and about the axis the package gives;
//   a schematic mount  a turning part whose frame the run declares an illustration: a model may place its foot;
//   a part's state     the first quantity with categories that the run records for that entity;
//   a place's value    a quantity of one number recorded for the body at a place of the body; one recorded for the
//                      turning parts at a place of theirs.
//
// Nothing here reads an array, and nothing here names a kind of body's drawing: a model says for itself whether a
// binding fits it (BodyModel.misfit), and the registry which model draws a declared kind (registry.js).

/** How many of a run's length units make one micrometre, by the unit the run declares. */
export const PER_MICRON = Object.freeze({ m: 1e-6, mm: 1e-3, um: 1, nm: 1e3 });

/**
 * The bounds a model may hold a binding to, for want of a declaration. They are this viewer's own choices and no
 * source's, so they stand here with the rest of the convention and are said as such in a refusal's words:
 *   sizeFactor  the body's declared size may be this many times larger or smaller, at most, than the size the model's
 *               own file draws its body: held where the viewer chose the species (no taxon declared), never where the
 *               run names its organism;
 *   mountGive   a turning part's mount may stand off the body's declared surface by this share of its radius.
 */
export const CONVENTION = Object.freeze({ sizeFactor: 2, mountGive: 0.1 });

/**
 * Bindings that could not be made: why, in words that can follow "This run cannot be drawn with the model:".
 * `noBody` is true where the run has no entity that a recorded pose moves: it has no body at all, and a view may then
 * offer it no model and list none, where every other refusal is to be listed with its reason.
 */
const refuse = (why, noBody = false, declared = false) => ({ refused: why, noBody, declared, bodies: [], refusals: [] });

const said = (items) => items.map((item) => `“${item.label ?? item.id}”`).join(", ");

/**
 * A run's bindings: its entries where it lists `body_models` (bindByEntries), the convention's where it lists none
 * (bindByConvention). Either way
 *
 *   { declared, guessed, unit, perMicron,
 *     bodies: [Binding],                 one for each body a model may draw, in the run's order
 *     refusals: [{ entity, label, why }], each entry the viewer cannot bind, with why in words
 *     entities }                         the ids of every entity bound, each body's first
 *
 * or { refused, noBody, declared } with the reason, where no body can be bound at all. A Binding is
 *
 *   { declared, guessed, id, kind, taxon, unit, perMicron, entity (its label),
 *     body: { entity, frame, pose, capsule, standsFor },  the body's entity, its frame, its pose track and the shape it
 *                                                         stands in place of (the run's own record), and the surface of
 *                                                         the body that shape is
 *     turning: [{ entity, frame, phase, state, attachment, schematic, leaves, role }],
 *                                                         each part's entity, frame, phase track, state track or null,
 *                                                         the package's phase attachment, whether its foot is the model's
 *                                                         to place, which way it leaves along its axis (+1, -1, or null
 *                                                         where the convention reads it), and what it is
 *     places: Map(track id -> { place, of, display }) | null,  what the entry shows where; null under the convention
 *     entities }                                          its own bound entities, the body's first
 */
export function bindRun(run) {
  const listed = typeof run.bodyModels === "function" ? run.bodyModels() : [];
  if (listed.length) return bindByEntries(run, listed);
  const one = bindByConvention(run);
  if (one.refused) return { ...one, declared: false, bodies: [], refusals: [] };
  return { declared: false, guessed: true, unit: one.unit, perMicron: one.perMicron, bodies: [one], refusals: [], entities: one.entities };
}

/** The unit the run's lengths are in and how many make a micrometre, or a refusal. */
function unitOf(run, declared) {
  const unit = run.view?.coordinates?.length_unit, perMicron = PER_MICRON[unit];
  return perMicron ? { unit, perMicron } : refuse(`its lengths are in “${unit}”, a unit this viewer has no size for`, false, declared);
}

/** A run's bodies as each of its `body_models` entries binds them (listed: what RunView.bodyModels gives). */
export function bindByEntries(run, listed = run.bodyModels()) {
  const units = unitOf(run, true);
  if (units.refused) return units;
  const { unit, perMicron } = units, bodies = [], refusals = [];
  for (const entry of listed) {
    if (!entry) continue;
    const entity = run.entities.get(entry.entity), label = entity?.label ?? entry.entity;
    const no = (why) => refusals.push({ entity: entry.entity, label, why });
    const frame = run.frames.get(entry.pose?.frame)?.frame ?? null, pose = frame?.pose_track_id ? run.tracks.get(frame.pose_track_id) : null;
    if (!frame || !pose) {
      no(`its entry names the frame “${entry.pose?.frame}”, which no recorded pose of this run moves`);
      continue;
    }
    if (pose.declared?.origin?.kind === "illustrative") {
      no(`the pose of ${said([entity ?? { id: entry.entity }])} is an illustration, not a recorded state`);
      continue;
    }
    const capsule = run.shapes.get(entry.shape?.representation) ?? null;
    const turning = [];
    for (const part of entry.turning) {
      const hung = run.frames.get(part.frame)?.frame, attachment = hung?.phase_attachment;
      if (!attachment) continue; // the validators hold every bound frame to have one: a stand-in that lacks it binds no part
      turning.push({ entity: part.entity, frame: part.frame, phase: attachment.track_id, state: part.state, attachment, schematic: part.foot === "placed", illustrated: hung.origin?.kind === "illustrative", leaves: part.leaves === "-axis" ? -1 : 1, role: part.role });
    }
    const places = new Map(entry.places.map((item) => [item.track, { place: item.place, of: item.of, display: item.display }]));
    bodies.push({
      declared: true, guessed: false, id: entry.id, kind: entry.kind, taxon: entry.taxon ?? null, unit, perMicron, label,
      body: { entity: entry.entity, frame: frame.frame_id, pose: pose.id, capsule, standsFor: entry.shape?.standsFor ?? null },
      turning, places, entities: [entry.entity, ...turning.map((part) => part.entity)],
    });
  }
  if (!bodies.length && refusals.length) return { ...refuse(refusals.map((item) => `${item.label}: ${item.why}`).join("; "), false, true), refusals };
  return { declared: true, guessed: false, unit, perMicron, bodies, refusals, entities: bodies.flatMap((one) => one.entities) };
}

/**
 * A run that lists no `body_models`, bound by the convention above: its one body's Binding, marked `guessed`, or
 * { refused, noBody } with why. A run with two posed entities is refused, since nothing says which is meant.
 */
export function bindByConvention(run) {
  const units = unitOf(run, false);
  if (units.refused) return units;
  const { unit, perMicron } = units;
  const frames = [...run.frames.values()].filter((found) => found.sound).map((found) => found.frame);
  const posed = frames.filter((frame) => frame.pose_track_id && frame.parent_frame_id === "world" && run.tracks.get(frame.pose_track_id)?.kind === "rigid_pose");
  const entities = [...run.entities.values()];
  const bodies = entities.filter((entity) => posed.some((frame) => frame.frame_id === entity.frame_id));
  if (!bodies.length) return refuse("no entity's frame is moved in the world by a recorded pose, so it has no body for a model to be moved by", true);
  if (bodies.length > 1) return refuse(`${bodies.length} of its entities are each moved by a recorded pose (${said(bodies)}), and the convention binds one body and cannot tell which: a run names its bodies' models by listing body_models`);
  const entity = bodies[0], frame = posed.find((item) => item.frame_id === entity.frame_id), pose = run.tracks.get(frame.pose_track_id);
  if (pose.declared?.origin?.kind === "illustrative") return refuse(`the pose of ${said([entity])} is an illustration, not a recorded state`);
  const shapes = [...run.shapes.values()];
  const capsule = shapes.find((shape) => shape.entity_id === entity.id && shape.frame_id === frame.frame_id && shape.kind === "capsule") ?? null;
  // A part's state: the first quantity with categories recorded for it.
  const states = [...run.tracks.values()].filter((track) => track.kind === "quantity" && track.categories);
  const turning = [];
  for (const hung of frames) {
    if (!hung.phase_attachment || hung.parent_frame_id !== frame.frame_id) continue;
    const part = entities.find((item) => item.frame_id === hung.frame_id);
    const phase = run.tracks.get(hung.phase_attachment.track_id);
    if (!part || phase?.kind !== "phase" || phase.declared?.origin?.kind === "illustrative") continue;
    turning.push({ entity: part.id, frame: hung.frame_id, phase: phase.id, state: states.find((track) => track.entities?.includes(part.id))?.id ?? null, attachment: hung.phase_attachment, schematic: hung.origin?.kind === "illustrative", illustrated: hung.origin?.kind === "illustrative", leaves: null, role: null });
  }
  return {
    declared: false, guessed: true, id: null, kind: null, taxon: null, unit, perMicron, label: entity.label ?? entity.id,
    body: { entity: entity.id, frame: frame.frame_id, pose: pose.id, capsule, standsFor: null },
    turning, places: null, entities: [entity.id, ...turning.map((part) => part.entity)],
  };
}

/**
 * Which port's places a quantity is shown at, for one body's binding: "body" or "turning", else null. An entry says it
 * (`places`: the quantity's own place, of the body or of its parts); the convention takes any quantity of one number
 * recorded for the body at the body's place and any recorded for a turning part at theirs. `track` is the reader's.
 */
export function placeOf(binding, track) {
  if (!binding || binding.refused || !track) return null;
  if (binding.places) {
    const found = binding.places.get(track.id);
    return found && (track.entities?.includes(found.of === "body" ? binding.body.entity : null) || (found.of === "turning" && binding.turning.some((part) => track.entities?.includes(part.entity)))) ? found.of : null;
  }
  // A quantity of entities only: one on a curve's points or on a surface's faces or vertices has no place on a model.
  if (track.kind !== "quantity" || track.onPoints || (track.axis ?? "entity") !== "entity") return null;
  // A quantity of a population lists no entities: the convention binds declared entities, and no member is one of them.
  if (!track.entities) return null;
  if (track.entities.includes(binding.body.entity)) return "body";
  return binding.turning.some((part) => track.entities.includes(part.entity)) ? "turning" : null;
}

/** The place an entry shows a quantity at ({ place, of, display }), or null: for the convention, none is declared. */
export const placeNamed = (binding, trackId) => binding?.places?.get(trackId) ?? null;
