// The camera presets a view of the spatial replay may list (camera_presets@1; docs/spatial_replay_v2/SHAPES.md): each
// { preset_id, label, frame_id, position, target, up }, in the named frame, `world` or one the run declares. What the
// card offers, and where a preset puts the camera at a time, in the run's world and in the picture. Functions only: the
// lens holds which preset is chosen and drives the camera (src/lenses/spatial.js).

import { apply, rotate } from "../spatial/math.js";

/**
 * The presets of the arms shown, as the card offers them: { id, arm, preset, label }. With two arms each is named by its
 * run as well, since each is a view of its own run's picture.
 */
export function presetsOf(arms) {
  return arms.flatMap((arm) => (arm.run.view?.camera_presets ?? []).map((preset) => ({ id: `${arm.run.id}/${preset.preset_id}`, arm, preset, label: arms.length > 1 ? `${preset.label} · ${arm.label}` : preset.label })));
}

/**
 * Where a preset puts the camera in its run's world at a time, on a side, in the run's length unit and 64-bit numbers:
 * { position, target, up } (up a unit vector), its frame's place then applied to the preset's; or { none } with the
 * reason, where the frame has no state at the time.
 */
export function presetPose(run, preset, time, side = "at") {
  const frame = run.frame(preset.frame_id, time, side);
  if (!frame.available) return { none: frame.reason };
  return { position: apply(frame, preset.position), target: apply(frame, preset.target), up: rotate(frame.orientation, preset.up) };
}

/**
 * A point of an arm's world (in its run's length unit) in the picture: about the arm's origin at the time (`origin`), at
 * the picture's scale, beside the other arm by the arm's own offset; into `out` (a three.js vector).
 */
export function inPicture(point, origin, scale, offset, out) {
  return out.set((point[0] - origin[0]) * scale + offset, (point[1] - origin[1]) * scale, (point[2] - origin[2]) * scale);
}

/** Whether a preset's frame moves: one that is not the world and not fixed, or one fixed to a frame that moves. */
export function moves(run, frameId) {
  for (let id = frameId, steps = 0; id && id !== "world" && steps < 64; steps += 1) {
    const frame = run.frames.get(id)?.frame;
    if (!frame) return false;
    if (!frame.static) return true;
    id = frame.parent_frame_id;
  }
  return false;
}
