// The binding of a run to a body model, by convention (docs/spatial_replay_v2/DECISIONS.md, decision 15, c).
//
// A binding says which entity and which track of a run feed which port of a model (src/bodies/body_model.js). At the
// contract's next revision a package names its model and declares its bindings itself
// (docs/spatial_replay_v2/BODY_MODELS.md). Until then the viewer's user chooses the model, and this file binds it by
// the convention written here. The convention lives nowhere else: when a package declares its bindings, this file is
// deleted and `bindByConvention` gives way to a reader of the declaration that returns the same Binding.
//
// The convention, read from the run's own declarations and from nothing else:
//   the body           the one entity whose frame a recorded rigid pose moves in the world;
//   how it lies        the capsule the run declares for that entity in that frame, where it declares one: its axis is
//                      the body's long axis, and its length and radius are the run's own size of the body;
//   its turning parts  the entities whose frames hang from the body's frame by a phase attachment, in the order the
//                      run declares their frames, each on the mount and about the axis the package gives;
//   a schematic mount  a turning part whose frame the run declares an illustration (its origin's kind): the run then
//                      records that the part turns and by how much, and not where it stands on the body, so a model
//                      may place the part's foot itself. A frame of any other origin (simulated, reconstructed,
//                      prescribed, empirical, observed) states a place, and a model never moves it;
//   a part's state     the first quantity with categories that the run records for that entity, where there is one;
//   a place's value    a quantity of one number recorded for the body can be shown at a place of the body; one
//                      recorded for the turning parts, at a place of the turning parts.
//
// What the convention cannot know is listed in the proposal: which of several posed entities is the body, which shell
// of a body the run's capsule stands for, which way along its axis a turning part's thread leaves the body, where on
// the body a part with a schematic mount stands, and whether a quantity belongs at the place it is shown.
//
// Nothing here reads an array, and nothing here names a kind of body: a model says for itself whether a binding fits
// it (BodyModel.misfit).

/** How many of a run's length units make one micrometre, by the unit the run declares. */
export const PER_MICRON = Object.freeze({ m: 1e-6, mm: 1e-3, um: 1, nm: 1e3 });

/**
 * The bounds a model may hold a binding to, for want of a declaration. They are this viewer's own choices and no
 * source's, so they stand here with the rest of the convention and are said as such in a refusal's words:
 *   sizeFactor  the body's declared size may be this many times larger or smaller, at most, than the size the model's
 *               own file draws its body;
 *   mountGive   a turning part's mount may stand off the body's declared surface by this share of its radius.
 */
export const CONVENTION = Object.freeze({ sizeFactor: 2, mountGive: 0.1 });

/**
 * A binding that could not be made: why, in words that can follow "This run cannot be drawn with the model:".
 * `noBody` is true where the run has no entity that a recorded pose moves: it has no body at all, and a view may then
 * offer it no model and list none, where every other refusal is to be listed with its reason.
 */
const refuse = (why, noBody = false) => ({ refused: why, noBody });

const said = (items) => items.map((item) => `“${item.label ?? item.id}”`).join(", ");

/**
 * Bind a run (an opened RunView, src/spatial/package.js) by the convention above:
 *
 *   { unit, perMicron,
 *     body: { entity, frame, pose, capsule },          the entity's id, its frame's id, its pose track's id, and the
 *                                                      capsule declared for it (the run's own shape record) or null
 *     turning: [{ entity, frame, phase, state, attachment, schematic }],
 *                                                      each part's entity, frame, phase track, state track or null,
 *                                                      the package's own phase attachment (mount, axis, rest), and
 *                                                      whether the run declares that mount an illustration
 *     entities }                                       the ids of every entity bound, the body's first
 *
 * or { refused, noBody } with the reason, where the run has no one body to bind.
 */
export function bindByConvention(run) {
  const unit = run.view?.coordinates?.length_unit, perMicron = PER_MICRON[unit];
  if (!perMicron) return refuse(`its lengths are in “${unit}”, a unit this viewer has no size for`);
  const frames = [...run.frames.values()].filter((found) => found.sound).map((found) => found.frame);
  const posed = frames.filter((frame) => frame.pose_track_id && frame.parent_frame_id === "world" && run.tracks.get(frame.pose_track_id)?.kind === "rigid_pose");
  const entities = [...run.entities.values()];
  const bodies = entities.filter((entity) => posed.some((frame) => frame.frame_id === entity.frame_id));
  if (!bodies.length) return refuse("no entity's frame is moved in the world by a recorded pose, so it has no body for a model to be moved by", true);
  if (bodies.length > 1) return refuse(`${bodies.length} of its entities are each moved by a recorded pose (${said(bodies)}), and the convention binds one body and cannot tell which`);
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
    turning.push({ entity: part.id, frame: hung.frame_id, phase: phase.id, state: states.find((track) => track.entities?.includes(part.id))?.id ?? null, attachment: hung.phase_attachment, schematic: hung.origin?.kind === "illustrative" });
  }
  return { unit, perMicron, body: { entity: entity.id, frame: frame.frame_id, pose: pose.id, capsule }, turning, entities: [entity.id, ...turning.map((part) => part.entity)] };
}

/**
 * Which port's places a quantity can be shown at, by the convention: "body" where the run records it for the body,
 * "turning" where it records it for a turning part, else null. `track` is the reader's track of a quantity.
 */
export function placeOf(binding, track) {
  // A quantity of entities only: one on a curve's points or on a surface's faces or vertices has no place on a model.
  if (!binding || binding.refused || track?.kind !== "quantity" || track.onPoints || (track.axis ?? "entity") !== "entity") return null;
  // A quantity of a population lists no entities: the convention binds declared entities, and no member is one of them.
  if (!track.entities) return null;
  if (track.entities.includes(binding.body.entity)) return "body";
  return binding.turning.some((part) => track.entities.includes(part.entity)) ? "turning" : null;
}
