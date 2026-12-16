// A package's camera presets on the page (revision 2.0, step 7: docs/spatial_replay_v2/PRESENTATION.md, the document's
// `camera_presets` and "How the view would draw it"; SHAPES.md, "How the view used one"): what the card offers, where a
// preset puts the camera in the picture at a time, and the camera held there until the visitor moves it. A preset is a
// place to look from that the package suggests, never something the run recorded: a move of the camera leaves it.
//
//   presetsOf(arms, presets)       what the card offers: { id, arm, preset, label } for each run shown that declares
//                                  the preset's frame (`world`, or a frame of its own)
//   presetPose(run, preset, time)  where the preset stands in the run's world at a time: { position, target, up }, or
//                                  { none } with the reason where its frame has no state then
//   pictureOf(pose, place, out)    where that puts the camera in the picture
//   PresetCamera                   the one the hints hold (spatial_hints.js): `choose`, `leave`, `words`; it drives the
//                                  camera from a tick of its own on the stage (core/stage.js, onTick), never through the
//                                  lens's frame, and gives the camera the page's up back whenever it lets a preset go;
//                                  and `holdUp`, an up the page's address gives (`up`: spatial_link.js), held until the
//                                  visitor moves the camera and then turned back to the page's as a preset's is
//
// With a part kept in the middle, the camera looks at the picture's middle, where that part is drawn, from the preset's
// own direction, distance and up: the part stays in the middle, seen as the preset sees it (a preset in the world's frame
// pressed on the card lets go of the part first, so that it shows what it was made to show: spatial_hints.js,
// choosePreset; VIEWER_AND_PACKAGER.md, section 19.11). With none, the camera stands
// at the preset's place and looks at its target. A preset given in a frame that moves goes with the frame, read at the
// time its run is read at. The rig's limits hold: where a preset stands farther off or nearer than the view lets the
// camera come, it stands at the limit on the preset's line of sight, and the card says so.

import * as T from "../three.js";
import { apply, rotate } from "../spatial/math.js";

/** The page's up: the camera's whenever no preset is held. */
export const PAGE_UP = Object.freeze([0, 1, 0]);
const FLIGHT_MS = 700; // the camera's flight to a preset pressed, where the page does not ask for reduced motion
const UP_MS = 400; // and the way its up turns back to the page's, once a preset is left

/** Whether a run declares a frame: the world, or one of its own frames. */
export const declaresFrame = (run, frameId) => frameId === "world" || Boolean(run?.frames?.has(frameId));

/**
 * The presets the card offers for the arms shown, each in each run shown that declares its frame: { id, arm, preset,
 * label }, `id` the run's and the preset's ("<run>/<preset>"). With two arms each is named by its run as well, since it
 * looks at that run's picture.
 */
export function presetsOf(arms, presets) {
  return arms.flatMap((arm) => (presets ?? []).filter((preset) => declaresFrame(arm.run, preset.frame_id)).map((preset) => ({ id: `${arm.run.id}/${preset.preset_id}`, arm, preset, label: arms.length > 1 ? `${preset.label} · ${arm.label}` : preset.label })));
}

/**
 * Where a preset stands in its run's world at a time, on a side, in the run's length unit: { position, target, up }, its
 * frame's place then applied to the preset's own; or { none } with the reason, where the frame has no state then.
 */
export function presetPose(run, preset, time, side = "at") {
  const frame = run.frame(preset.frame_id, time, side);
  if (!frame.available) return { none: frame.reason ?? "its frame has no state then" };
  return { position: apply(frame, preset.position), target: apply(frame, preset.target), up: rotate(frame.orientation, preset.up) };
}

/**
 * Where a pose puts the camera in the picture, written into `out` ({ position, target, up }, three.js vectors). `place`
 * is { origin, scale, offset, centred }: where the arm's picture is centred in its world (the run's length unit), the
 * picture's units for one of the run's, the arm's place beside the other, and whether a part is kept in the middle.
 */
export function pictureOf(pose, { origin, scale, offset, centred }, out) {
  const [p, q] = [pose.position, pose.target];
  if (centred) {
    // The part kept in the middle is drawn at the arm's own middle: the camera looks there, from the preset's way.
    out.target.set(offset, 0, 0);
    out.position.set(offset + (p[0] - q[0]) * scale, (p[1] - q[1]) * scale, (p[2] - q[2]) * scale);
  } else {
    out.target.set(offset + (q[0] - origin[0]) * scale, (q[1] - origin[1]) * scale, (q[2] - origin[2]) * scale);
    out.position.set(offset + (p[0] - origin[0]) * scale, (p[1] - origin[1]) * scale, (p[2] - origin[2]) * scale);
  }
  out.up.set(pose.up[0], pose.up[1], pose.up[2]).normalize();
  return out;
}

const same = (rig, held) => rig.target.x === held.x && rig.target.y === held.y && rig.target.z === held.z && rig.distance === held.distance && rig.azimuth === held.azimuth && rig.polar === held.polar;

/**
 * The camera preset chosen, on the page: one at a time. `chosen` is what the card offers ({ id, arm, preset, label },
 * presetsOf) or null; `left` says which one the visitor's move (or a change of the view) let go, and why; `waiting` a
 * preset chosen that is not yet placed (the lens is not at rest until it is).
 */
export class PresetCamera {
  /** `view` is the lens; `presets()` gives the package's presets (the hints'). */
  constructor(view, presets) {
    this.view = view;
    this.presets = presets;
    this.chosen = null;
    this.left = null; // { label, why }
    this.waiting = false;
    this.held = null; // the rig's view as this last set it: any other is the visitor's
    this.flight = null; // { position, target, up, elapsed }: from where the camera stood, while it lasts
    this.upEase = null; // { from, elapsed, duration }: the camera's up turning back to the page's
    this.clamped = false; // the preset's place lies past the rig's limits: the camera stands at the limit
    this.released = false; // the card's press let go of a part kept in the middle for this preset (a preset in the world's frame)
    this.none = null; // why the preset's frame has no state at the time shown, where it has none
    this.upHeld = null; // the rig's view where the address's up was given (holdUp): a move from it turns the up back
    this.made = null; // the vectors one placing writes into, made once
    this.stop = null; // the stage's tick, while one is needed
  }

  /** What the card offers for the arms shown. */
  offered() {
    return this.view.built ? presetsOf(this.view.arms, this.presets()) : [];
  }

  /** Whether the camera is still on its way somewhere, or a preset chosen is not yet placed. */
  get pending() {
    return Boolean(this.view.active && this.view.stage?.rig && (this.waiting || this.flight || this.upEase));
  }

  /** Whether the camera moves at once: where the page asks for reduced motion, or for still pictures (the rig's `instant`). */
  get still() {
    return Boolean(this.view.stage?.reducedMotion || this.view.stage?.rig?.instant);
  }

  /**
   * Look from a preset (its id in `offered()`), at once or by a flight (`fly`, never where the page asks for reduced
   * motion). One the arms shown do not offer is not chosen. Returns whether one is chosen. `choice` may be given whole
   * (the hints choose before the arms are built: the arms shown, presetsOf).
   */
  choose(id, { fly = true, choice = null } = {}) {
    const found = choice ?? this.offered().find((item) => item.id === id) ?? null;
    if (!found) return false;
    const stage = this.view.stage, camera = stage?.camera, rig = stage?.rig;
    this.chosen = found;
    this.left = null;
    this.released = false; // a part kept in the middle let go for it (the hints' choosePreset says so after this)
    this.none = null;
    this.clamped = false;
    this.held = null;
    this.upEase = null;
    this.upHeld = null; // a preset chosen holds its own up
    this.waiting = true;
    this.flight = fly && camera && rig && !this.still ? { position: camera.position.clone(), target: rig.target.clone(), up: camera.up.clone(), elapsed: 0 } : null;
    this.listen();
    stage?.invalidate?.();
    return true;
  }

  /** Let the preset chosen go (`why`, in words, for the card; null says nothing): the camera stays, its up turns back to the page's. */
  leave(why = null) {
    if (this.chosen && why) this.left = { label: this.chosen.preset.label, why };
    this.chosen = this.held = this.flight = null;
    this.released = false;
    this.waiting = false;
    this.none = null;
    this.clamped = false;
    const camera = this.view.stage?.camera;
    if (camera && !(camera.up.x === PAGE_UP[0] && camera.up.y === PAGE_UP[1] && camera.up.z === PAGE_UP[2])) {
      this.upEase = { from: camera.up.clone(), elapsed: this.still || !this.view.active ? UP_MS : 0, duration: UP_MS };
      this.listen();
    }
    if (why) this.view.onChrome?.(); // the card says which preset was left, and why
  }

  /**
   * An up the page's address gives (`up`: spatial_link.js, as a link to a view seen from a preset carries it), with no
   * preset chosen: the camera takes it where it stands now, and keeps it until the visitor moves the camera, when it turns
   * back to the page's over UP_MS, as at a preset left; leaving the view gives the page's up at once.
   */
  holdUp(up) {
    const camera = this.view.stage?.camera, rig = this.view.stage?.rig;
    if (!camera || !rig || this.chosen) return;
    camera.up.set(up[0], up[1], up[2]).normalize();
    camera.lookAt(rig.target);
    camera.updateMatrixWorld();
    this.upEase = null;
    this.upHeld = { x: rig.target.x, y: rig.target.y, z: rig.target.z, distance: rig.distance, azimuth: rig.azimuth, polar: rig.polar };
    this.listen();
    this.view.stage.invalidate?.();
  }

  /** The card's words of the preset chosen or left, or null. */
  words() {
    if (this.chosen) {
      const other = this.view.arms.length > 1 ? `It looks at ${this.chosen.arm.label}'s picture. ` : "";
      const far = this.clamped ? "It stands as far off, or as near, as the view lets the camera come, on the preset's line of sight. " : "";
      const none = this.none ? `Its frame has no state at this time (${String(this.none).replace(/\.$/, "")}): the camera stays where it stood. ` : "";
      const kept = this.released ? "It shows the place it was made to show: the part kept in the middle was let go (“Keep in the middle” on the card keeps one again). " : "";
      return `The camera looks from “${this.chosen.preset.label}”, a place the package suggests. ${other}${kept}${far}${none}A move of the camera leaves it.`;
    }
    if (this.left) return `The camera no longer looks from “${this.left.label}”: ${this.left.why}.`;
    return null;
  }

  listen() {
    if (this.stop || !this.view.stage?.onTick) return;
    this.stop = this.view.stage.onTick((dt) => this.tick(dt));
  }

  unlisten() {
    this.stop?.();
    this.stop = null;
  }

  /** At each frame drawn (after the rig's own step): the visitor's move leaves the preset; else the camera is placed. */
  tick(dt) {
    const view = this.view, stage = view.stage, camera = stage?.camera, rig = stage?.rig;
    if (!camera || !rig) return false;
    if (!view.active) {
      // The view was left: the other views keep the page's up, at once, and the stage's own projection.
      if (this.chosen) this.leave("the view was left, and comes back to its own opening view");
      stage.setDrawInto?.(false);
      this.upEase = this.upHeld = null;
      camera.up.set(...PAGE_UP);
      camera.lookAt(rig.target);
      camera.updateMatrixWorld();
      this.unlisten();
      return false;
    }
    if (this.chosen && view.built) {
      if (!view.arms.includes(this.chosen.arm) || !this.chosen.arm.scene) this.leave("the runs shown changed");
      else if (this.held && !same(rig, this.held)) this.leave("the camera was moved");
      else this.aim(dt);
    } else if (this.upHeld && !same(rig, this.upHeld)) {
      // The address's up, held until the camera was moved: turned back to the page's, as at a preset left.
      this.upHeld = null;
      this.leave(null);
    }
    const easing = this.easeUp(dt);
    if (!this.chosen && !this.upEase && !this.upHeld) this.unlisten();
    return Boolean(this.flight) || easing;
  }

  /** Put the camera where the preset chosen puts it at the playhead, through the rig, so that a move begins from it. */
  aim(dt) {
    const view = this.view, stage = view.stage, camera = stage.camera, rig = stage.rig, choice = this.chosen;
    const arm = choice.arm, time = view.timeOf(arm), side = view.player.side, pose = presetPose(arm.run, choice.preset, time, side);
    const was = this.none;
    this.none = pose.none ?? null;
    if (was !== this.none) view.onChrome?.();
    if (pose.none) return void (this.waiting = false);
    const out = (this.made ??= { position: new T.Vector3(), target: new T.Vector3(), up: new T.Vector3(), line: new T.Vector3() });
    pictureOf(pose, { origin: view.originOf(arm, time, side), scale: view.scale * view.unitScale(arm), offset: arm.offset ?? 0, centred: Boolean(view.follow) }, out);
    // What the preset frames across the whole window is drawn, smaller, into the room the page's cards leave, the camera
    // where the preset puts it (core/stage.js, setDrawInto): from now until the view is fitted again or left, so that the
    // visitor's first move makes nothing jump (VIEWER_AND_PACKAGER.md, section 18.28).
    stage.setDrawInto?.(true);
    const flight = this.flight;
    if (flight) {
      flight.elapsed += dt;
      const t = Math.min(1, flight.elapsed / FLIGHT_MS), e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      out.position.lerpVectors(flight.position, out.position, e);
      out.target.lerpVectors(flight.target, out.target, e);
      out.line.copy(out.up);
      out.up.lerpVectors(flight.up, out.line, e);
      if (out.up.lengthSq() < 1e-12) out.up.copy(out.line);
      out.up.normalize();
      if (t >= 1) this.flight = null;
    }
    // The rig's view of that place: about the target, at its distance, at the azimuth and the polar angle it holds.
    const line = out.line.subVectors(out.position, out.target), distance = line.length() || 1e-6;
    const before = this.held;
    camera.up.copy(out.up);
    rig.flight = null;
    rig.velocity.azimuth = rig.velocity.polar = 0;
    rig.target.copy(out.target);
    rig.distance = distance;
    rig.azimuth = Math.atan2(line.x, line.z);
    rig.polar = Math.acos(Math.max(-1, Math.min(1, line.y / distance)));
    const asked = [rig.distance, rig.polar];
    rig.apply(); // within its limits: past them, at the limit on the preset's line
    const clamped = !this.flight && (rig.distance !== asked[0] || rig.polar !== asked[1]);
    this.held = { x: rig.target.x, y: rig.target.y, z: rig.target.z, distance: rig.distance, azimuth: rig.azimuth, polar: rig.polar };
    camera.updateMatrixWorld();
    const first = this.waiting;
    this.waiting = false;
    if (clamped !== this.clamped || first) {
      this.clamped = clamped;
      // At a frame's tick: the card's words of the camera, once, after this frame is drawn.
      if (view.chromeSoon) view.chromeSoon();
      else view.onChrome?.();
    }
    if (!before || !same(rig, before) || this.flight) stage.invalidate?.();
    // The lens is told where the camera now stands, in this frame (VIEWER_AND_PACKAGER.md, section 19.12): its own step
    // (watch) ran before this one, from where the camera stood before, and a preset placed without a flight draws no frame
    // after this one. Without it every body stayed at the level the camera before had asked for (a large body seen
    // from the preset drawn as a silhouette) until the next move.
    view.watch?.();
  }

  /** The camera's up turned back to the page's, over UP_MS, about the rig's target. Returns whether it is still turning. */
  easeUp(dt) {
    const ease = this.upEase, camera = this.view.stage?.camera;
    if (!ease || !camera) return false;
    ease.elapsed += dt;
    const t = Math.min(1, ease.elapsed / ease.duration);
    camera.up.copy(ease.from).lerp(new T.Vector3(...PAGE_UP), t);
    if (camera.up.lengthSq() < 1e-12 || t >= 1) camera.up.set(...PAGE_UP);
    camera.up.normalize();
    camera.lookAt(this.view.stage.rig.target);
    camera.updateMatrixWorld();
    if (t >= 1) this.upEase = null;
    this.view.stage.invalidate?.();
    // The lens is told of the turn in this frame, as aim tells it of a place (VIEWER_AND_PACKAGER.md, section 19.12): its
    // own step ran before this one, and the turn's last step draws no frame after it. Without it the words over the
    // picture stayed where the camera before the last step would have put them, mid-picture.
    this.view.watch?.();
    return Boolean(this.upEase);
  }

  dispose() {
    const camera = this.view.stage?.camera;
    if (camera && this.view.active) camera.up.set(...PAGE_UP);
    this.chosen = this.flight = this.upEase = this.upHeld = null;
    this.unlisten();
  }
}
