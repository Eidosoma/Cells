// The spatial replay's view: a play package of the v2 contract, played in three dimensions in the Experiments tab's
// place (docs/spatial_replay_v2/SPECIFICATION.md, section 13).
//
// It shows what the package recorded and what the package says of it, and nothing else:
//   - every shape is placed by the reader (src/spatial/package.js) from recorded state at the playhead's time, on its
//     side ("at", or "before" an event); a shape with no state at that time is not drawn;
//   - the words are the package's own: its experiment, its runs, its quantities with their units, its events;
//   - a package whose numbers are invented says so on the picture and in the legend (schema/QUANTITY_LAYERS.md,
//     rule 6), and a shape drawn for context says it is an illustration (rule 11);
//   - two runs are two arms, side by side, under one playhead at equal time from each run's own origin.
//
// It names no species and no model.

import * as T from "../three.js";
import { h, svg } from "../ui/dom.js";
import { mountStyles } from "../ui/entry_views.js";
import { sharpness } from "../layers/machine_motion.js";
import { makeEnvironment, makeStudio } from "../core/environment.js";
import { openPackage } from "../spatial/package.js";
import { stagingRefusal } from "../spatial/staging.js";
import { SpatialPlayer, neighbourSample, timelineRun } from "../spatial/playhead.js";
import { rangeOf } from "../spatial/range.js";
import { ArmScene, boundsOf } from "./spatial_scene.js";
import { colourChoices, scaleOf } from "./spatial_colour.js";

const MICRONS = { m: 1e6, mm: 1e3, um: 1, nm: 1e-3 };
const RADIUS = 3.2; // the picture's units an arm's shapes reach from its centre
const GAP = RADIUS * 2.5; // from one arm's centre to the next's
const FILL = 0.62; // how much of the screen's half height, or half width, the arms reach across in the opening view
/**
 * The look this view asks of the stage (core/look.js): studio reflections, filmic light, and contact shade where parts
 * come close, reaching less than a tenth of the room between two arms, so that one run never shades another. While
 * colour carries a quantity, filmic light and contact shade are left out, so that a colour is the legend's.
 */
const LOOK = { rich: true, filmic: true, exposure: 1.05, contact: true, reach: 0.4, shade: 0.5 };
const SERIES_LIMIT = 200_000; // samples of one quantity the card's chart reads; a longer one is not charted here yet
const SURVEY_LIMIT = 16 << 20; // bytes of a run's arrays under which the picture is fitted to the whole run, not to its start alone
const TURN = 2 * Math.PI;
/**
 * What this view draws so far. The reader may read more (src/spatial/package.js, SUPPORTED): a package that requires a
 * capability the picture cannot show is named and not played, never played with that part left out in silence.
 */
export const DRAWS = Object.freeze(["raw_binary@1", "phase_attachment@1", "entity_quantity@1", "events@1", "rigid_pose@1", "position@1", "direction@1", "lifetimes@1", "curve_geometry@1", "material_frames@1", "curve_quantity@1"]);
/**
 * What a track holds for each entity, read from its own arrays and never from its kind alone: "number" (a phase, a
 * quantity of one number), "vector" (a position, a direction, a quantity of three components), "pose", or "other"
 * (what the card gives no one value for: a curve, a quantity along a curve).
 */
function holds(track) {
  const layout = track.layout ?? { value: 1 }, roles = Object.keys(layout);
  if (track.kind === "rigid_pose") return "pose";
  if (track.kind === "curve") return "curve";
  if (track.kind === "material_frames") return "frames";
  if (track.onPoints || track.declared.association === "material_point") return "along";
  if (!("value" in layout) || roles.length !== 1) return "other";
  return layout.value === 1 ? "number" : layout.value === 3 ? "vector" : "other";
}
/** Whether the card can chart a track: one number, of one entity. */
const charts = (track) => holds(track) === "number" && track.entities.length === 1;
const MARK = "#c2478f"; // a mark that turns with a recorded angle: told from both arms' colours and from the grey of an illustration

const number = (value) => {
  if (!Number.isFinite(value)) return "";
  if (value === 0) return "0";
  const size = Math.abs(value);
  return size >= 1e5 || size < 1e-3 ? value.toExponential(3) : value.toLocaleString("en-US", { maximumSignificantDigits: 5 });
};
const seconds = (value) => `${number(value)} s`;
// The three declarations of detail a run makes of itself (specification, section 10.3), and the card's words for each.
const DETAIL = [["physical_approximation", "How it is modelled"], ["recording_reduction", "How it was recorded"], ["rendering_representation", "How it is drawn"]];
const stopped = (text) => String(text).replace(/\.?$/, ".");
const STATUS = { saved: "a saved sample", held: "held from the sample before", interpolated: "between two saved samples", loading: "being read" };

export class SpatialLens {
  /**
   * `resolver` gives the package's files (src/spatial/resolver.js); `name` is what the page calls the package until
   * its own title is read. `back` is called by nobody here: the page's own control leaves the view.
   */
  constructor(stage, labels, { resolver, name = "Experiment", autoplay = true, local = false, root = null, document = globalThis.document } = {}) {
    this.stage = stage;
    /** Whether the page is its own server's (tools/serve.mjs). On any other page a package marked private is refused. */
    this.local = local;
    this.labels = labels;
    this.id = "spatial";
    this.name = name;
    this.wantsLeftRoom = true;
    this.root = new T.Group();
    this.pickRoots = [this.root];
    this.player = new SpatialPlayer();
    this.autoplay = autoplay && !stage?.reducedMotion;
    this.arms = []; // { run, scene, offset, label }
    this.runs = [];
    this.follow = null; // an entity id whose frame the picture is centred on, or null
    this.plot = null; // the track charted
    this.series = new Map(); // "<run>\n<track>" -> { points, note } once read
    this.status = "Reading the experiment";
    this.failed = null;
    this.selected = null;
    this.colourChoice = null; // the quantity chosen to colour by (its track's id), or null
    this.colouring = null; // once its range is read: { trackId, track, ranges, scale }
    this.colourToken = 0;
    this.reading = false;
    this.colourRefusal = null; // why the quantity last chosen cannot colour the picture, where it cannot
    this.shown = { time: null, side: null, at: 0 };
    this.onTime = () => this.active && this.show();
    this.player.addEventListener("time", this.onTime);
    this.wake = () => this.stage?.invalidate?.();
    this.player.addEventListener("state", this.wake);
    mountStyles("spatial", { shadow: STYLES }, { root, document });
    this.ready = this.open(resolver);
  }

  // ------------------------------------------------------------ reading the package

  async open(resolver) {
    try {
      this.pkg = await openPackage(resolver, { supports: DRAWS });
      if (this.pkg.manifest) this.name = this.pkg.experiment.title || this.name;
      if (!this.pkg.level || this.pkg.blocked) return this.fail(this.pkg.blocked || "The package cannot be read.", this.pkg.problems);
      // A package that may not be staged is not played on a public page either, whatever else is true of it (section 13.1).
      const refused = this.local ? null : stagingRefusal(this.pkg.manifest, "This package");
      if (refused) return this.fail(refused);
      this.runs = await Promise.all(this.pkg.runs.map((entry) => this.pkg.openRun(entry.run_id)));
      const unread = this.runs.find((run) => run.blocked);
      if (unread) return this.fail(`${unread.label}: ${unread.blocked}`, unread.problems);
      // The picks a check refused are no runs: each is read for its reason alone, and one that cannot be read says so.
      this.refusals = await Promise.all(this.pkg.refused.map((entry) => this.pkg.refusal(entry.run_id).catch((error) => ({ run_id: entry.run_id, case_id: entry.case_id, reason: null, unread: String(error?.says || error?.message || error) }))));
      this.setArms(this.runs.slice(0, 2).map((run) => run.id));
      this.status = null;
    } catch (error) {
      this.fail(String(error?.says || error?.message || error), error?.code ? [{ code: error.code, says: error.says }] : []);
    }
    this.onChrome?.();
    return this;
  }

  fail(words, problems = []) {
    this.failed = { words, problems };
    this.status = null;
    this.onChrome?.();
    return this;
  }

  /** Show these runs as the arms, side by side, under one playhead. */
  setArms(ids) {
    this.built = false; // until the new runs' scenes are made: nothing is placed meanwhile
    for (const arm of this.arms) {
      if (!arm.scene) continue;
      this.root.remove(arm.scene.group);
      arm.scene.dispose();
    }
    const runs = ids.map((id) => this.runs.find((run) => run.id === id)).filter(Boolean);
    this.arms = runs.map((run) => ({ run, scene: null, label: run.label }));
    this.series.clear();
    const keep = this.player.playing, time = this.player.run ? this.player.time : null;
    this.player.load(timelineRun(runs));
    this.player.neighbour = (at, direction, side) => neighbourSample(runs[0], this.stepStream(), at, direction, side);
    if (time !== null) this.player.seek(time);
    const chartable = [...(runs[0]?.tracks.values() ?? [])].filter(charts);
    this.plot = chartable.some((track) => track.id === this.plot) ? this.plot : (chartable.find((track) => track.kind === "quantity")?.id ?? chartable[0]?.id ?? null);
    // The picture is fitted once where the shapes are is read: over five times of a small run, so that what moves stays
    // in the picture; at the start alone of a run too large to read through for that.
    const survey = async (run) => {
      const bytes = Object.values(run.store.index.resources).reduce((sum, entry) => sum + entry.byte_length, 0);
      const found = [];
      for (const part of bytes <= SURVEY_LIMIT ? [1, 0.75, 0.5, 0.25, 0] : [0]) {
        const time = run.start + part * (run.end - run.start);
        await run.prepare(time);
        const bounds = boundsOf(run, time);
        if (bounds) found.push(bounds);
      }
      return found; // the start is read last: it is the first state shown
    };
    Promise.all(runs.map(survey)).then((surveyed) => {
      if (this.arms.some((arm, k) => arm.run !== runs[k])) return;
      this.build(surveyed);
      if (keep || (this.autoplay && this.active)) this.player.play();
      else this.show(true); // a time asked for while the package was read: what it needs is read now
    });
  }

  /** Make the picture. `surveyed` holds, for each arm, where its shapes were at the times looked at ({ centre, radius } each). */
  build(surveyed) {
    const runs = this.arms.map((arm) => arm.run);
    // Each arm is drawn about the middle of where its shapes were at those times, and all at one scale: the widest arm's.
    const bounds = surveyed.map((found) => {
      if (!found.length) return null;
      const low = [0, 1, 2].map((n) => Math.min(...found.map((item) => item.centre[n] - item.radius))), high = [0, 1, 2].map((n) => Math.max(...found.map((item) => item.centre[n] + item.radius)));
      const centre = low.map((value, n) => (value + high[n]) / 2);
      return { centre, radius: Math.max(...found.map((item) => Math.hypot(item.centre[0] - centre[0], item.centre[1] - centre[1], item.centre[2] - centre[2]) + item.radius)) };
    });
    const extent = Math.max(...bounds.map((found) => found?.radius ?? 0), 0);
    this.unit = runs[0]?.view.coordinates.length_unit ?? "nm";
    this.scale = extent > 0 ? RADIUS / extent : 1;
    this.arms.forEach((arm, k) => (arm.centre = bounds[k]?.centre ?? [0, 0, 0]));
    // The quantity that coloured the arms before is read again for these: its scale is theirs, both together.
    const wanted = this.colourChoice;
    this.colouring = null;
    this.makeScenes();
    this.built = true;
    if (wanted && colourChoices(runs).some((choice) => choice.id === wanted && choice.offered)) this.setColour(wanted);
    else this.colourChoice = null;
    if (this.wanted) {
      this.player.pause();
      this.player.seek(this.wanted.time, this.wanted.side);
      this.autoplay = false;
      this.wanted = null;
    }
    if (this.active) {
      this.fit();
      this.light(); // for these arms: with two, the key light has no part across their row
      this.names();
      this.show(true);
    }
    this.onChrome?.();
  }

  /** Each arm's scene, made anew: at the scale and the places of the picture, coloured by the quantity chosen, if any. */
  makeScenes() {
    const colours = this.colours();
    this.arms.forEach((arm, k) => {
      if (arm.scene) {
        this.root.remove(arm.scene.group);
        arm.scene.dispose();
      }
      arm.scene = new ArmScene(arm.run, { scale: this.scale, colours, numbers: this.stage?.numbers ?? null, dark: Boolean(this.stage?.palette?.dark), colouring: this.colouring });
      arm.offset = (k - (this.arms.length - 1) / 2) * GAP;
      arm.scene.group.position.x = arm.offset;
      this.root.add(arm.scene.group);
    });
    this.seen = null; // the screen the scenes were last told of: they are told again at the next frame
  }

  colours() {
    const palette = this.stage?.palette ?? {};
    return { simulated: new T.Color(palette.accent || "#2f8f83"), context: new T.Color(palette.ghost || palette.muted || "#8a94a0"), mark: new T.Color(MARK) };
  }

  // ------------------------------------------------------------ colour by value

  /** What the arms shown can be coloured by (src/lenses/spatial_colour.js). */
  colourChoices() {
    return this.built ? colourChoices(this.arms.map((arm) => arm.run)) : [];
  }

  /**
   * Colour the picture by a quantity (its track's id), or by none (null). Its range is read from every arm shown, so
   * that the arms share one scale; until it is, the picture stays as it was, and the page waits for it (`pending`).
   */
  setColour(id) {
    const token = ++this.colourToken;
    this.colourChoice = id || null;
    if (!this.colourChoice) {
      this.reading = false;
      this.colourRefusal = null;
      if (this.colouring) {
        this.colouring = null;
        this.recolour();
      }
      this.onChrome?.();
      return Promise.resolve();
    }
    this.reading = true;
    this.onChrome?.();
    const arms = this.arms;
    this.colourRefusal = null;
    return Promise.all(arms.map((arm) => (arm.run.tracks.has(id) ? rangeOf(arm.run, id) : { count: 0, low: Infinity, high: -Infinity, codes: new Set(), note: null }))).then((ranges) => {
      if (token !== this.colourToken || arms !== this.arms) return; // another choice, or other arms, came meanwhile
      this.reading = false;
      const track = arms.map((arm) => arm.run.tracks.get(id)).find(Boolean);
      // A range that could not be read is no range: the picture is not coloured on a scale its values may lie outside.
      const unread = ranges.map((range, k) => (range.note ? `${arms[k].label}: ${range.note.replace(/\.$/, "")}` : null)).filter(Boolean);
      if (unread.length) {
        this.colourChoice = null;
        this.colourRefusal = `${track.label} cannot colour the picture here: its range was not read (${unread.join("; ")}).`;
        if (this.colouring) {
          this.colouring = null;
          this.recolour();
        }
      } else {
        this.colouring = { trackId: id, track, ranges, scale: this.scaleFor(track, ranges) };
        this.recolour();
      }
      this.onChrome?.();
    });
  }

  scaleFor(track, ranges) {
    return scaleOf(track, ranges, { dark: Boolean(this.stage?.palette?.dark), palette: this.stage?.palette ?? null, arms: this.arms });
  }

  /** The scenes made again for the colouring as it now is, with the look that fits it, and the state shown again. */
  recolour() {
    if (!this.built) return;
    this.makeScenes();
    if (this.active) {
      this.dress();
      this.light();
      this.show(true);
    }
    this.stage?.invalidate?.();
  }

  /** The stream stepped along by the timeline's keys: the charted track's, else the first. */
  stepStream() {
    const run = this.arms[0]?.run;
    return run?.tracks.get(this.plot)?.stream ?? [...(run?.streams.keys() ?? [])][0] ?? null;
  }

  /** For the page's word on what it is busy with (src/core/busy.js): the package is being read; a state is on its way. */
  get loading() {
    return !this.built && !this.failed;
  }

  get pending() {
    return Boolean(this.waiting) || Boolean(this.reading);
  }

  // ------------------------------------------------------------ the lens's life

  activate() {
    const { stage } = this;
    this.active = true;
    stage.scene.add(this.root);
    stage.rig.limits = { minDistance: 1.5, maxDistance: 80, minPolar: 0.05, maxPolar: Math.PI - 0.05 };
    // The sun as the other views left it, given back on leaving: this view lets it cast shadows between the parts.
    const sun = stage.sun;
    if (sun) this.sunBefore ??= { cast: sun.castShadow, position: sun.position.clone(), target: sun.target?.position.clone(), bias: sun.shadow.bias, normalBias: sun.shadow.normalBias, intensity: sun.shadow.intensity, box: ["left", "right", "top", "bottom", "near", "far"].map((key) => sun.shadow.camera[key]) };
    this.dress();
    this.light();
    this.stopLook ??= stage.look?.onChange?.(() => this.active && this.light());
    if (this.built) {
      this.fit();
      this.names();
      this.show(true);
      if (this.autoplay) this.player.play();
    }
  }

  deactivate() {
    const { stage } = this;
    this.autoplay = this.player.playing;
    this.player.pause();
    this.active = false;
    stage.dress?.({ rich: false }); // the other views keep the look they had
    stage.scene.remove(this.root);
    if (stage.scene) stage.scene.environment = null;
    const sun = stage.sun, before = this.sunBefore;
    if (sun && before) {
      sun.castShadow = before.cast;
      sun.position.copy(before.position);
      if (before.target) sun.target.position.copy(before.target);
      Object.assign(sun.shadow, { bias: before.bias, normalBias: before.normalBias, intensity: before.intensity });
      ["left", "right", "top", "bottom", "near", "far"].forEach((key, k) => (sun.shadow.camera[key] = before.box[k]));
      sun.shadow.camera.updateProjectionMatrix();
      this.sunBefore = null;
    }
    stage.applyPalette?.();
    this.labels.clear();
  }

  dispose() {
    this.player.removeEventListener("time", this.onTime);
    this.player.removeEventListener("state", this.wake);
    if (this.active) this.deactivate();
    this.stopLook?.();
    for (const arm of this.arms) arm.scene?.dispose();
    this.studio?.dispose?.();
    this.environment?.dispose?.();
  }

  applyPalette() {
    const colours = this.colours(), dark = Boolean(this.stage?.palette?.dark);
    // A scale's colours are the theme's own: made again for it, and the state painted again.
    if (this.colouring) this.colouring.scale = this.scaleFor(this.colouring.track, this.colouring.ranges);
    for (const arm of this.arms) {
      arm.scene?.setColours(colours);
      arm.scene?.setTheme(dark);
      arm.scene?.setScale(this.colouring?.scale ?? null);
    }
    if (this.active) {
      this.light();
      this.show(true);
    }
    this.stage?.invalidate?.();
  }

  /** The look asked of the stage while the view is shown (LOOK): without filmic light and contact shade while colour carries a quantity. */
  dress() {
    const plain = Boolean(this.colouring);
    this.stage?.dress?.({ ...LOOK, filmic: LOOK.filmic && !plain, contact: LOOK.contact && !plain });
  }

  /**
   * The light: the studio's reflections where the look draws them (else soft plain surroundings), a key light from
   * above that casts soft shadows between the parts themselves, and no floor or surface for any shadow to fall on. With
   * two arms the key has no part across the arms' row, so that no shadow falls from one run onto the other.
   */
  light() {
    const { stage } = this;
    if (!stage?.renderer || !stage.scene) return; // a stand-in stage has no renderer to prepare surroundings with
    const dark = stage.palette?.dark;
    const studio = stage.look?.on?.("reflections") ? (this.studio ??= makeStudio(stage.renderer)) : null;
    this.environment ??= makeEnvironment(stage.renderer);
    stage.scene.environment = studio || this.environment;
    // Less fill than key, so that each form has its light side and its shade.
    stage.scene.environmentIntensity = dark ? 0.7 : 0.78;
    if (stage.sky) stage.sky.intensity = dark ? 0.6 : 0.78;
    const sun = stage.sun;
    if (!sun) return;
    sun.intensity = dark ? 2.5 : 2.4;
    const wide = this.arms.length > 1, far = 60;
    const toward = new T.Vector3(wide ? 0 : -0.5, 1, 0.55).normalize();
    sun.position.copy(toward).multiplyScalar(far);
    sun.target.position.set(0, 0, 0);
    sun.target.updateMatrixWorld();
    sun.castShadow = true;
    // The light's picture covers every arm with room to spare: each reaches RADIUS from its centre, more as it moves.
    const cover = Math.hypot(wide ? ((this.arms.length - 1) / 2) * GAP + RADIUS * 1.5 : RADIUS * 1.5, RADIUS * 1.5);
    Object.assign(sun.shadow.camera, { left: -cover, right: cover, top: cover, bottom: -cover, near: far - 2 * cover, far: far + 2 * cover });
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.bias = -0.0003;
    sun.shadow.normalBias = 0.015;
    // While colour carries a quantity, a shadow darkens it less, so that a shaded part is not read as another value.
    sun.shadow.intensity = this.colouring ? 0.5 : 0.82;
  }

  /**
   * The opening view: the arms side by side, seen a little from above, as far off as lets them reach across FILL of the
   * room the page's cards leave (its height, or its width where that is the tighter).
   */
  fit() {
    const { stage } = this;
    const { left = 0, right = 0, bottom = 0 } = stage.insets || {};
    const tall = Math.max(120, stage.height - bottom), across = Math.max(120, stage.width - left - right);
    const half = Math.tan((stage.camera.fov * Math.PI) / 360), aspect = across / tall;
    const reach = this.arms.length > 1 ? ((this.arms.length - 1) / 2) * GAP + RADIUS : RADIUS;
    const distance = Math.min(stage.rig.limits?.maxDistance ?? 80, Math.max(RADIUS / (FILL * half), reach / (FILL * half * aspect)));
    stage.rig.setView({ target: new T.Vector3(), distance, azimuth: 0, polar: 1.12 });
    this.fitted = { room: this.room(), distance };
  }

  /** What the opening view is fitted to: the page's size and what its cards cover. */
  room() {
    const { width, height, insets = {} } = this.stage;
    return [width, height, insets.left || 0, insets.right || 0, insets.bottom || 0].join("/");
  }

  /**
   * Each frame: where the room the cards leave has changed while the camera still stands where it was fitted, the
   * view is fitted again; where the camera or the screen has changed, each arm is told, so that its marks keep their
   * size on the screen and its forms the tessellation their size there needs.
   */
  watch() {
    const stage = this.stage, camera = stage?.camera;
    if (!camera || !this.built) return;
    if (this.fitted && this.fitted.room !== this.room() && Math.abs(stage.rig.distance - this.fitted.distance) < 1e-6 && stage.rig.azimuth === 0 && stage.rig.polar === 1.12) this.fit();
    const p = camera.position, seen = this.seen;
    if (seen && seen[0] === p.x && seen[1] === p.y && seen[2] === p.z && seen[3] === camera.fov && seen[4] === stage.height) return;
    this.seen = [p.x, p.y, p.z, camera.fov, stage.height];
    for (const arm of this.arms) arm.scene?.setView({ camera, height: stage.height });
    stage.invalidate?.();
  }

  names() {
    this.labels.clear();
    this.tags = [];
    // What the picture says of itself for as long as it shows: that the numbers are invented (rule 6).
    if (this.pkg?.example) {
      const note = this.labels.add({ text: this.pkg.example.says, anchor: new T.Vector3(0, RADIUS * (this.arms.length > 1 ? 1.42 : 1.15), 0), priority: 980, kind: "note label-region label-example", lift: 10 }); // above the picture, clear of the bar: the timeline stands below it
      note.boost = 1000;
      this.tags.push(note);
    }
    if (this.arms.length < 2) return;
    for (const arm of this.arms) this.tags.push(this.labels.add({ id: `spatial:${arm.run.id}`, text: arm.label, anchor: new T.Vector3(arm.offset, RADIUS * 1.08, 0), priority: 700, lift: 6 }));
  }

  // ------------------------------------------------------------ the state at the playhead

  /** Where the picture is centred in an arm's world, in the run's length unit: the followed entity's frame, or the middle of the arm's shapes at the start. */
  originOf(arm, time, side) {
    const frameId = this.follow ? arm.run.entities.get(this.follow)?.frame_id : null;
    const frame = frameId ? arm.run.frame(frameId, time, side) : null;
    return frame?.available ? frame.position : arm.centre;
  }

  /**
   * Place every arm at the playhead. Where an arm has not read what the time needs, it is asked for, and no arm is
   * placed until every arm has it: two arms are never shown at two times. What comes for a time the playhead has left
   * is not shown.
   */
  show(jumped = false) {
    if (!this.built || this.arms.some((arm) => !arm.scene)) return;
    const time = this.player.time, side = this.player.side;
    const moved = this.player.playing && !jumped && this.shown.time !== null && this.shown.side === "at" && side === "at" ? { from: this.shown.time, to: time } : null;
    const ready = this.arms.map((arm) => {
      const needs = new Set(), keep = new Set();
      for (const id of arm.run.tracks.keys()) arm.run.touch(id, time, side, needs, keep);
      return { arm, waits: needs.size > 0, keep };
    });
    this.waiting = ready.some((item) => item.waits);
    if (this.waiting) {
      for (const { arm, waits } of ready) {
        if (!waits) continue;
        arm.run.prepare(time, { side }).then((found) => {
          if (found.current && this.active && this.player.time === time && this.player.side === side) this.show(true);
        });
      }
      this.readout();
      return;
    }
    for (const { arm, keep } of ready) {
      arm.run.store.evict(keep); // playing through a long run holds no more than its budget
      this.sharpen(arm, moved);
      arm.scene.place(time, side, this.originOf(arm, time, side));
      if (this.player.playing) this.prefetch(arm.run, time);
    }
    this.shown = { time, side };
    this.readout();
    this.stage?.invalidate?.();
  }

  /**
   * How sharply each turning frame's marks are drawn: from the angle the recorded phase sweeps over the stretch of the
   * run this drawn frame covers, summed without sign, so that a reversal inside the stretch is not lost (section 13.4).
   * A jump of the playhead is no motion, and neither is a pause: the marks are then sharp.
   */
  sharpen(arm, moved) {
    for (const [id, found] of arm.run.frames) {
      const attachment = found.frame.phase_attachment;
      if (!attachment) continue;
      let turns = 0;
      if (moved && moved.to > moved.from) {
        const STEPS = 8;
        let before = arm.run.sample(attachment.track_id, moved.from);
        for (let k = 1; k <= STEPS && before; k += 1) {
          const now = arm.run.sample(attachment.track_id, moved.from + ((moved.to - moved.from) * k) / STEPS);
          // Within one segment only: across a boundary the two values are not one motion.
          if (before.value !== undefined && now.value !== undefined && before.segment === now.segment) turns += Math.abs(now.value - before.value) / TURN;
          before = now;
        }
      }
      arm.scene.setSharpness(id, sharpness(turns, 1));
    }
  }

  /** Ask for what the run needs a little ahead of the playhead, so that playing does not wait at a resource's edge. */
  prefetch(run, time) {
    const ahead = Math.min(run.end, time + this.player.speed * 1.5), needs = new Set();
    for (const id of run.tracks.keys()) run.touch(id, ahead, "at", needs, new Set());
    for (const name of needs) run.store.read(name).catch(() => {});
  }

  update(dt, time, real) {
    if (!this.active) return false;
    this.player.tick(real ?? dt);
    this.watch();
    return this.player.playing || Boolean(this.waiting);
  }

  /** Go to a time of the run, paused. Asked before the package is read, it is made once the run is there. */
  seek(time, side = "at") {
    if (!this.built) return void (this.wanted = { time, side });
    this.player.pause();
    this.player.seek(time, side);
  }

  scaleInfo() {
    return this.built ? { micronsPerUnit: MICRONS[this.unit] / this.scale, note: this.follow ? "centred on the part kept in the middle" : "" } : null;
  }

  // ------------------------------------------------------------ what can be chosen and read

  has(id) {
    const [, runId, entityId] = /^spatial:([^:]+):(.+)$/.exec(id || "") || [];
    return Boolean(this.arms.find((arm) => arm.run.id === runId)?.run.entities.has(entityId));
  }

  setSelection(id) {
    this.selected = this.has(id) ? id : null;
  }

  // What the page asks of every view and this one has no use for.
  setHover() {}

  setIsolate() {}

  setSpecies() {}

  setAtlas() {}

  goToScale() {}

  focus() {}

  entities() {
    return this.sections().flatMap((section) => section.entities);
  }

  sections() {
    return this.arms.map((arm) => ({ label: this.arms.length > 1 ? arm.label : "Parts", entities: [...arm.run.entities.values()].map((entity) => this.describe(`spatial:${arm.run.id}:${entity.id}`)).filter(Boolean) }));
  }

  /**
   * What a track says at the playhead of one of its entities, in words: its value with its unit and how it was got, or
   * why there is none. A position, a heading and a pose's place are given as (x, y, z).
   */
  valueWords(run, track, entity = 0) {
    const time = this.player.time, side = this.player.side, unit = track.unit && track.unit !== "1" ? ` ${track.unit}` : "";
    const triple = (values, suffix = "") => `(${values.map(number).join(", ")})${suffix}`;
    const what = holds(track);
    let sample, text;
    if (what === "pose") {
      sample = run.pose(track.id, time, side, { entity });
      text = sample.position ? triple(sample.position, ` ${run.view.coordinates.length_unit}`) : null;
    } else if (what === "vector") {
      sample = run.vector(track.id, time, side, { entity });
      text = sample.value ? triple(sample.value, track.kind === "position" ? ` ${run.view.coordinates.length_unit}` : track.kind === "direction" ? "" : unit) : null;
    } else if (what === "number") {
      sample = run.sample(track.id, time, side, { entity });
      // A category is said by its word, never as a number.
      text = sample.value === undefined ? null : track.declared.quantity?.role === "categorical" ? (sample.label ?? track.declared.quantity.categories?.[String(sample.value)] ?? `Category ${sample.value}`) : `${number(sample.value)}${unit}`;
    } else if (what === "curve") {
      // A curve has no one value: the card says how many points it has in the epoch the time lies in.
      const found = run.curve(track.id, time, side);
      if (found.status === "loading") return { text: "…", title: "Being read" };
      const given = (found.valid ?? []).filter(Boolean).length;
      return found.ids ? { text: `${given} of ${found.ids.length} points`, title: `The points of its epoch ${found.epoch}; a point that is missing at this time is not drawn.` } : { text: "No value", title: found.reason || "" };
    } else if (what === "frames") return { text: "A frame at each point", title: "How the curve's material is turned at each point, drawn as a tick on its tube." };
    else return { text: "A value at each point", title: "Its values at the curve's points are in the curve's own panel." };
    if (sample.status === "unavailable") return { text: "No value", title: sample.reason };
    if (sample.status === "loading") return { text: "…", title: "Being read" };
    return { text, title: `${STATUS[sample.status]}${sample.sampleTime !== undefined ? `, saved at ${seconds(sample.sampleTime)}` : ""}` };
  }

  describe(id) {
    if (!this.has(id)) return null;
    const [, runId, entityId] = /^spatial:([^:]+):(.+)$/.exec(id);
    const arm = this.arms.find((item) => item.run.id === runId), run = arm.run, entity = run.entities.get(entityId);
    const shapes = [...run.shapes.values()].filter((shape) => shape.entity_id === entityId);
    const tracks = [...run.tracks.values()].filter((track) => track.entities.includes(entityId));
    const drawn = shapes.length ? shapes.map((shape) => `${shape.kind}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`).join(", ") : "Not drawn";
    const facts = [
      ["Run", arm.label],
      ["Run time", `${seconds(this.player.time)}${this.player.side === "before" ? ", just before the event" : ""}`],
      ["Kind", entity.type],
      ["Counted as", { individual: "One individual", aggregate: "An aggregate of many", context: "Context" }[entity.instance_kind]],
      ["Drawn as", drawn],
      ...tracks.map((track) => [track.label, `${this.valueWords(run, track, entityId).text} · ${track.declared.origin.kind}`]),
    ];
    // A value recorded at each point of this entity's curve, point by point, by the points' own ids.
    for (const track of tracks.filter((item) => holds(item) === "along")) {
      const found = run.along(track.id, this.player.time, this.player.side);
      if (!found.values) continue;
      const shown = found.ids.slice(0, 12).map((id, k) => `${id}: ${found.values[k] === null ? "missing" : (found.labels?.[k] ?? (Array.isArray(found.values[k]) ? `(${found.values[k].map(number).join(", ")})` : number(found.values[k])))}`);
      facts.push([`${track.label}, point by point`, `${shown.join(" · ")}${found.ids.length > 12 ? ` · and ${found.ids.length - 12} more` : ""}`]);
    }
    const life = entity.lifetime;
    if (life.birth_s !== null || life.death_s !== null) facts.push(["Its life in the run", `${life.birth_s === null ? "From the start" : `From ${seconds(life.birth_s)}`} ${life.death_s === null ? "to the end" : `until ${seconds(life.death_s)}`} · ${run.alive(entityId, this.player.time, this.player.side) ? "alive at the time shown" : "not alive at the time shown"}`]);
    const frame = entity.frame_id ? run.frames.get(entity.frame_id)?.frame : null;
    if (frame?.phase_attachment) {
      const words = run.tracks.get(frame.phase_attachment.track_id)?.declared.direction_words;
      if (words) facts.push(["A positive angle turns", `${words.positive}, seen from ${words.seen_from}`]);
      if (frame.origin?.says) facts.push(["Where it is drawn", frame.origin.says]);
    }
    facts.push(...this.detailFacts(run, entityId, tracks, shapes));
    return {
      id,
      label: entity.label,
      eyebrow: this.name,
      kind: "part",
      plain: this.pkg.example ? `${this.pkg.example.says}. Nothing here is a finding.` : shapes.some((shape) => shape.origin?.kind === "illustrative") ? "Its shape is an illustration: the run records its motion and its quantities, not its form." : "",
      facts,
      sources: [],
    };
  }

  /**
   * What the run declares of its own detail for one entity (section 10.3): the entries that speak of the whole run, of
   * this entity, of one of its tracks or of one of its shapes, in the run's own words. Nothing is added to them but
   * the fields a reader should not miss: the model, what it holds for, the precision, and what is context only.
   */
  detailFacts(run, entityId, tracks, shapes) {
    const detail = run.view.detail ?? {};
    const named = (list, ids) => Array.isArray(list) && list.some((id) => ids.includes(id));
    const trackIds = tracks.map((track) => track.id), shapeIds = shapes.map((shape) => shape.representation_id);
    const applies = (entry) => entry.applies_to === "run" || named(entry.applies_to?.entities, [entityId]) || named(entry.applies_to?.tracks, trackIds) || named(entry.applies_to?.representations, shapeIds);
    const words = (entry) =>
      [stopped(entry.says), entry.model ? stopped(`Model: ${entry.model}`) : "", entry.validity ? stopped(`It holds for: ${entry.validity}`) : "", entry.precision ? stopped(`Precision: ${entry.precision}`) : "", entry.stage === "packaging" ? "Made when the package was packed, not by the run." : "", entry.context_only ? "Shown for context only." : ""].filter(Boolean).join(" ");
    return DETAIL.flatMap(([key, label]) => {
      const said = (detail[key] ?? []).filter(applies).map(words);
      return said.length ? [[label, said.join(" ")]] : [];
    });
  }

  // ------------------------------------------------------------ the card

  /** Read one track of one arm whole, for the chart: its saved samples as [time, value], a gap as null. */
  readSeries(run, trackId) {
    const key = `${run.id}\n${trackId}`;
    if (!this.series.has(key)) this.series.set(key, this.readWhole(run, trackId)); // read once: who asks meanwhile waits for the same reading
    return this.series.get(key);
  }

  async readWhole(run, trackId) {
    const track = run.tracks.get(trackId), store = run.store;
    const out = { points: [], note: null };
    const segments = run.streams.get(track?.stream)?.segments ?? [];
    const total = segments.reduce((sum, segment) => sum + (track.entries.get(segment.id) ? segment.rows : 0), 0);
    if (total > SERIES_LIMIT) return (out.note = "Too many samples to chart here yet."), out;
    try {
      for (const segment of segments) {
        const entry = track.entries.get(segment.id);
        if (!entry) continue;
        const ids = [segment.timeId, entry.arrays.value, ...(entry.arrays.validity ? [entry.arrays.validity] : [])];
        for (const id of ids) for (const chunk of store.descriptor(id).chunks) await store.read(chunk.resource);
        if (out.points.length) out.points.push(null); // a boundary: the line is not drawn across it
        for (let row = 0; row < segment.rows; row += 1) {
          const time = store.row(segment.timeId, row), value = store.row(entry.arrays.value, row), flag = entry.arrays.validity ? store.row(entry.arrays.validity, row) : null;
          out.points.push(flag && !flag.values[flag.offset] ? null : [time.values[time.offset], value.values[value.offset]]);
        }
      }
    } catch (error) {
      out.note = String(error?.says || error?.message || error);
      if (error?.name === "AbortError") this.series.delete(`${run.id}\n${trackId}`); // cut short: read again when asked
    }
    return out;
  }

  chart() {
    const track = this.arms[0]?.run.tracks.get(this.plot);
    if (!track || !charts(track)) return null;
    const W = 220, H = 64, PAD = 4;
    const start = this.player.start, end = this.player.end;
    const x = (time) => PAD + ((W - 2 * PAD) * (time - start)) / (end - start || 1);
    const pic = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${track.label} over the run` });
    const caption = h("figcaption", {}, track.label);
    const cursor = svg("line", { class: "sp-cursor", x1: x(this.player.time), x2: x(this.player.time), y1: 2, y2: H - 2 });
    this.moveCursor = (time) => {
      cursor.setAttribute("x1", x(time));
      cursor.setAttribute("x2", x(time));
    };
    Promise.all(this.arms.map((arm) => this.readSeries(arm.run, this.plot))).then((all) => {
      const values = all.flatMap((series) => series.points.filter(Boolean).map((point) => point[1]));
      if (!values.length) return caption.append(` · ${all.find((series) => series.note)?.note || "nothing saved"}`);
      const low = Math.min(...values), high = Math.max(...values);
      const y = (value) => H - PAD - ((H - 2 * PAD) * (value - low)) / (high - low || 1);
      const held = track.entries.values().next().value?.policy.value === "hold";
      all.forEach((series, k) => {
        let d = "", pen = false;
        for (const point of series.points) {
          if (!point) {
            pen = false;
            continue;
          }
          // A held value is drawn as steps; any other as the saved samples joined, which is what they are.
          d += pen ? (held ? `H${x(point[0]).toFixed(2)}V${y(point[1]).toFixed(2)}` : `L${x(point[0]).toFixed(2)} ${y(point[1]).toFixed(2)}`) : `M${x(point[0]).toFixed(2)} ${y(point[1]).toFixed(2)}`;
          pen = true;
        }
        pic.insertBefore(svg("path", { class: `sp-line sp-arm-${k}`, d, fill: "none" }), cursor);
      });
      caption.textContent = `${track.label} · ${number(low)}${low === high ? "" : ` to ${number(high)}`}${track.unit && track.unit !== "1" ? ` ${track.unit}` : ""}`;
    });
    for (const event of this.player.run?.events ?? []) pic.append(svg("line", { class: "sp-event", x1: x(event.time), x2: x(event.time), y1: H - 9, y2: H - 2 }));
    // An event known only within an interval is drawn as the stretch it lies in, never as a point.
    for (const span of this.player.run?.intervals ?? []) pic.append(svg("rect", { class: "sp-interval", x: x(span.earliest), width: Math.max(1, x(span.latest) - x(span.earliest)), y: 2, height: H - 4 }));
    pic.append(cursor);
    pic.addEventListener("click", (event) => {
      const box = pic.getBoundingClientRect(); // `event.x` is where the press was in the window, as the box is given
      this.seek(start + ((end - start) * Math.min(1, Math.max(0, (event.x - box.left) / box.width - PAD / W))) / (1 - (2 * PAD) / W));
    });
    return h("figure", { class: "sp-chart" }, caption, pic, h("div", {}, h("span", {}, seconds(start)), h("span", {}, seconds(end))));
  }

  /** The values at the playhead: one row for each track, one column for each arm. Its cells are kept, and filled by `readout`. */
  table() {
    const tracks = [...(this.arms[0]?.run.tracks.values() ?? [])];
    this.cells = [];
    const head = this.arms.length > 1 ? h("div", { class: "sp-row sp-head" }, h("span", {}), ...this.arms.map((arm, k) => h("span", { class: `sp-arm-${k}` }, arm.label))) : null;
    return h(
      "div",
      { class: "sp-values", role: "table", "aria-label": "Values at the time shown", style: `--sp-arms:${this.arms.length}` },
      head,
      ...tracks.map((track) => {
        const cells = this.arms.map(() => h("strong", {}, ""));
        this.cells.push({ track, cells });
        // A track of one number for one entity can be charted: its name is the control that charts it.
        const charted = charts(track);
        const name = charted ? h("button", { class: "sp-name", type: "button", "aria-pressed": String(track.id === this.plot), title: track.declared.quantity?.meaning || track.label, onclick: () => this.setPlot(track.id) }, track.label) : h("span", { class: "sp-name sp-plain" }, track.label);
        return h("div", { class: "sp-row", role: "row" }, name, ...cells);
      })
    );
  }

  /** Fill the card's values and move its cursor: what follows the playhead without drawing the card again. */
  readout() {
    for (const { track, cells } of this.cells ?? []) {
      this.arms.forEach((arm, k) => {
        const mine = arm.run.tracks.get(track.id);
        // A track of many entities has no one value: each part's own is in its panel.
        const said = !mine ? { text: "Not recorded", title: "" } : mine.entities.length > 1 ? { text: `${mine.entities.length} parts`, title: "Choose a part to read its own value." } : this.valueWords(arm.run, mine);
        if (cells[k].textContent !== said.text) cells[k].textContent = said.text;
        cells[k].title = said.title;
      });
    }
    this.moveCursor?.(this.player.time);
    if (this.sideNote) this.sideNote.hidden = this.player.side !== "before";
  }

  /**
   * What each run shown says of its own completion where it is not complete, in words: that it stopped or failed, the
   * run's own reason, and the stretch it has state for. A partial or failed run is never shown as a whole one.
   */
  completionWords() {
    return this.arms
      .filter((arm) => arm.run.view.completion.status !== "complete")
      .map((arm) => {
        const completion = arm.run.view.completion, spans = completion.valid_intervals.map((span) => `${seconds(span.start_s)} to ${seconds(span.end_s)}`).join(" and ");
        const what = completion.status === "failed" ? "failed" : "is not complete";
        return `${arm.label}: the run ${what}${completion.reason ? ` (${completion.reason.replace(/\.$/, "")})` : ""}. It has state from ${spans || "no time at all"}, of ${seconds(arm.run.end - arm.run.start)}.`;
      });
  }

  /** The picks a check refused before they ran, each with its reason. They are no runs, and nothing of them is drawn. */
  refusedWords() {
    return (this.refusals ?? []).map((pick) =>
      pick.reason
        ? `${pick.run_id}: a check refused this pick before it ran (${pick.reason.replace(/\.$/, "")}). It is no run, and nothing of it is shown.`
        : `${pick.run_id}: a check refused this pick before it ran. Its record cannot be read (${pick.unread.replace(/\.$/, "")}).`
    );
  }

  setPlot(id) {
    this.plot = id;
    this.onChrome?.();
  }

  /**
   * "Colour by": nothing (the picture's own tones), or a quantity the runs shown record on drawn parts or on a drawn
   * curve's points. One that cannot colour the picture is listed, not offered, with the reason (rule 5).
   */
  colourControl() {
    const choices = this.colourChoices();
    if (!choices.length) return null;
    const words = (choice) => `${choice.label}${choice.unit ? ` (${choice.unit})` : ""}${choice.offered ? "" : `: ${choice.why}`}`;
    const refused = this.colourRefusal ? h("p", { class: "sp-refused", role: "status" }, this.colourRefusal) : null;
    return [h(
      "label",
      { class: "sp-choice sp-colour" },
      h("span", {}, "Colour by"),
      h(
        "select",
        { class: "run-select", "aria-label": "Colour by", "aria-busy": this.reading ? "true" : null, onchange: (event) => this.setColour(event.target.value) },
        h("option", { value: "", selected: !this.colourChoice }, "Nothing"),
        ...choices.map((choice) => h("option", { value: choice.id, selected: this.colourChoice === choice.id, disabled: !choice.offered, title: choice.why || choice.label }, words(choice)))
      )
    ), refused];
  }

  setFollow(id) {
    this.follow = id || null;
    this.show(true);
    this.onChrome?.();
  }

  controls() {
    const experiment = this.pkg?.experiment ?? {};
    if (this.failed) {
      return h(
        "div",
        { class: "sp-controls" },
        experiment.question ? h("p", { class: "sp-question" }, experiment.question) : null,
        h("p", { class: "sp-failed", role: "status" }, this.failed.words),
        this.failed.problems.length ? h("ul", { class: "sp-problems" }, ...this.failed.problems.slice(0, 12).map((problem) => h("li", {}, h("code", {}, problem.code), ` ${problem.says}`))) : null
      );
    }
    if (!this.built) return h("div", { class: "sp-controls" }, h("p", { class: "sp-standing" }, "Reading the experiment."));
    const run = this.arms[0].run;
    const followable = [...run.entities.values()].filter((entity) => entity.frame_id);
    const events = this.player.run.events, intervals = this.player.run.intervals ?? [];
    this.sideNote = h("p", { class: "sp-side", role: "status", hidden: this.player.side !== "before" }, "Shown just before the event: the state the run had up to that time.");
    const judged = experiment.judgement?.judged ? `Judged: ${experiment.judgement.answer}` : "Not judged";
    queueMicrotask(() => this.readout()); // its cells are filled once it stands
    return h(
      "div",
      { class: "sp-controls" },
      h("p", { class: "sp-question" }, experiment.question),
      h("p", { class: "sp-standing" }, `${experiment.status} · ${judged}`),
      ...this.completionWords().map((words) => h("p", { class: "sp-completion", role: "status" }, words)),
      ...this.refusedWords().map((words) => h("p", { class: "sp-refused", role: "status" }, words)),
      this.runs.length > 2
        ? h(
            "div",
            { class: "sp-arms" },
            ...[0, 1].map((k) =>
              h("label", { class: "sp-choice" }, h("span", {}, k ? "Beside it" : "Run"), h("select", { class: "run-select", onchange: (event) => this.setArms(this.arms.map((arm, n) => (n === k ? event.target.value : arm.run.id)).filter((id, n, all) => id && all.indexOf(id) === n)) }, ...(k ? [h("option", { value: "", selected: !this.arms[1] }, "Nothing")] : []), ...this.runs.map((item) => h("option", { value: item.id, selected: this.arms[k]?.run === item }, item.label))))
            )
          )
        : null,
      // Above the values: in sight when the legend takes its room for a scale.
      this.colourControl(),
      this.table(),
      this.sideNote,
      this.chart(),
      h(
        "div",
        { class: "sp-steps", role: "group", "aria-label": "Saved samples" },
        h("button", { type: "button", onclick: () => this.player.step(-1) }, "Sample before"),
        h("button", { type: "button", onclick: () => this.player.step(1) }, "Sample after")
      ),
      events.length || intervals.length
        ? h(
            "div",
            { class: "sp-events", role: "group", "aria-label": "Events of the run" },
            // An event known only within an interval has no time to go to: it is said as the stretch it lies in.
            ...intervals.map((span) => h("p", { class: "sp-interval-row" }, `Some time between ${seconds(span.earliest)} and ${seconds(span.latest)} · ${span.label}`)),
            ...events.map((event) =>
              h(
                "div",
                { class: "sp-event-row" },
                h("button", { type: "button", class: "sp-event-go", title: event.says, onclick: () => (this.player.pause(), this.player.seek(event.time, "at")) }, `${seconds(event.time)} · ${event.label}`),
                event.exact ? h("button", { type: "button", class: "sp-event-before", "aria-label": `Just before: ${event.label}`, onclick: () => (this.player.pause(), this.player.seek(event.time, "before")) }, "Just before") : null
              )
            )
          )
        : null,
      followable.length
        ? h("label", { class: "sp-choice" }, h("span", {}, "Keep in the middle"), h("select", { class: "run-select", "aria-label": "Keep in the middle", onchange: (event) => this.setFollow(event.target.value) }, h("option", { value: "", selected: !this.follow }, "The run's own origin"), ...followable.map((entity) => h("option", { value: entity.id, selected: this.follow === entity.id }, entity.label))))
        : null
    );
  }

  chrome() {
    const pkg = this.pkg, experiment = pkg?.experiment ?? {};
    // The package's own terms, as it states them: who may see it, and its licence.
    const terms = pkg?.licence ? [{ name: `The package's own files · ${pkg.visibility === "private" ? "private" : "public"}`, licence: pkg.licence }] : [];
    const card = { heading: this.name, organism: (pkg?.manifest?.subjects ?? []).map((subject) => subject.label).join(" · "), stats: [], own: () => [this.controls()], sources: terms };
    if (this.failed || !this.built) return { card, status: this.failed ? this.failed.words : this.status, stamp: experiment.status || "", quiet: true };
    const illustrated = this.arms.some((arm) => [...arm.run.shapes.values()].some((shape) => shape.origin?.kind === "illustrative"));
    const unplaced = this.arms.reduce((sum, arm) => sum + (arm.scene?.unplaced ?? 0), 0);
    const all = this.arms.flatMap((arm) => [...arm.run.shapes.values()]);
    const recorded = all.some((shape) => shape.kind !== "marker" && shape.origin?.kind !== "illustrative");
    const drawnAs = all.some((shape) => shape.kind !== "marker" && shape.origin?.kind === "illustrative");
    const points = all.some((shape) => shape.kind === "marker" && !this.arms.some((arm) => arm.scene?.rings.some((ring) => ring.shape === shape)));
    // While colour carries a quantity, the swatches of the finishes are drawn without a tone of their own: the colour is the quantity's.
    const colouring = this.colouring, form = colouring ? "-form" : "";
    // A mark that keeps its own tone while its part is coloured keeps its own swatch too.
    const kept = colouring && this.arms.some((arm) => arm.scene?.shapes.some((shape, i) => shape.kind === "marker" && !arm.scene.covered[i]));
    const markForm = colouring && !kept ? "-form" : "";
    // While colour carries a quantity the scale takes the legend's room: each key keeps to one short line there.
    const items = [
      ...(recorded ? [{ label: colouring ? "Recorded shape: glossy" : "A shape the run records: smooth and glossy", swatch: `sp-simulated${form}`, passive: true }] : []),
      ...(drawnAs ? [{ label: colouring ? "Illustration: not a run" : "Illustration: not a run. Matte, with fine rings", swatch: `sp-context${form}`, passive: true }] : []),
      // A mark that keeps its own tone on a coloured part says so by its swatch, which keeps the mark's tone.
      ...(this.arms.some((arm) => arm.scene?.rings.length) ? [{ label: colouring ? "A turning mark" : "A mark that turns with a recorded angle", swatch: `sp-mark${markForm}`, passive: true }] : []),
      ...(points ? [{ label: colouring ? "A point: no size in the run" : "A point: it has no size in the run", swatch: `sp-mark${markForm}`, passive: true }] : []),
    ];
    const colourNotes = [];
    if (colouring) {
      const scenes = this.arms.map((arm) => arm.scene).filter(Boolean);
      const coloured = scenes.flatMap((scene) => scene.shapes.filter((shape, i) => scene.covered[i]));
      const faded = scenes.some((scene) => scene.shapes.some((shape, i) => !scene.covered[i] && shape.kind !== "marker"));
      items.push({ label: "No value at this time", swatch: "sp-blank", passive: true });
      if (faded) items.push({ label: "Glass: not recorded here", swatch: "sp-faded", passive: true });
      if (coloured.some((shape) => shape.origin?.kind === "illustrative" && shape.kind !== "marker")) colourNotes.push("A coloured illustration: its colour is the recorded quantity, its form an illustration.");
      if (coloured.some((shape) => shape.kind === "tube" || shape.kind === "polyline") && colouring.track.onPoints) colourNotes.push("Along a tube, each point's value colours the half of each link beside it.");
    } else if (this.reading) colourNotes.push("Reading the range of the quantity chosen.");
    // That the numbers are invented is said in the legend's own box, first, as on the picture (rule 6); `legend.example`
    // gives the same words to the card where a narrow window folds the legend away.
    const notes = pkg.example ? [`${pkg.example.says}.`] : [];
    notes.push(...colourNotes);
    // While colour carries a quantity, the scale takes the room: the notes keep to what the colour needs, so that the
    // card above the legend keeps its values and its controls in sight.
    if (colouring) {
      if (unplaced) notes.push("A part with no recorded state at this time is not drawn.");
      const look = this.stage?.look?.says?.();
      if (look) notes.push(look);
      return this.chromeWith(card, experiment, { title: "Reading the picture", items, note: { text: notes.join(" ") }, example: pkg.example ? pkg.example.says : null, scale: colouring.scale.legend });
    }
    if (illustrated) notes.push("A shape marked as an illustration is drawn for context. The run records its motion and its quantities, not its form.");
    if (this.arms.length > 1) notes.push("The runs are side by side at equal time from each run's own start.");
    if (unplaced) notes.push("A part with no recorded state at this time is not drawn.");
    if (all.some((shape) => shape.kind === "tube" || shape.kind === "polyline")) notes.push("A curve is drawn through its recorded points and no smoother: straight from one point to the next and round at each; nothing is drawn to a point that is missing.");
    if (all.some((shape) => shape.kind === "heading_glyph")) notes.push("A heading is drawn the same all the way round: the run records where the part points, not how it is turned about that line.");
    if (all.some((shape) => shape.kind === "marker")) notes.push("A mark keeps one size on the screen, the picture's own, and shows faintly through a part in front of it.");
    if (this.arms.some((arm) => [...arm.run.entities.values()].some((entity) => entity.lifetime.birth_s !== null || entity.lifetime.death_s !== null))) notes.push("A part is drawn only while it is alive in the run.");
    notes.push("Light and shadow are the picture's own.");
    const look = this.stage?.look?.says?.();
    if (look) notes.push(look);
    return this.chromeWith(card, experiment, { title: "Reading the picture", items, note: { text: notes.join(" ") }, example: pkg.example ? pkg.example.says : null });
  }

  /** What the page shows round the picture once it stands: the card, the legend (with a scale, where colour carries a quantity: src/ui/legend.js) and the timeline. */
  chromeWith(card, experiment, legend) {
    return {
      card,
      stamp: experiment.status || "",
      quiet: true, // the timeline stands where the page's hint would
      legend,
      timeline: {
        player: this.player,
        stops: true,
        slack: 0,
        eventWord: "event",
        read: (time) => ({ now: `${seconds(time)}${this.player.side === "before" ? ", just before" : ""}`, of: ` of ${seconds(this.player.end - this.player.start)}` }),
      },
    };
  }
}

const STYLES = `
.sp-controls{display:grid;gap:8px;font-size:12px}
.sp-question{margin:0;font-size:13px;line-height:1.35}
.sp-standing,.sp-side{margin:0;color:var(--muted);line-height:1.4;font-size:11px}
.sp-side{border-left:2px solid #c2478f;padding-left:7px;color:var(--fg)}
.sp-completion,.sp-refused{margin:0;line-height:1.4;font-size:12px;border-left:2px solid var(--st-failed);padding-left:7px}
.sp-failed{margin:0;line-height:1.4}
.sp-problems{margin:0;padding-left:16px;display:grid;gap:4px;overflow-wrap:anywhere}
.sp-problems code{font-size:11px}
.sp-values{display:grid;gap:3px;font-variant-numeric:tabular-nums}
.sp-row{display:grid;grid-template-columns:minmax(0,1.2fr) repeat(var(--sp-arms,1),minmax(0,1fr));gap:6px;align-items:baseline}
.sp-row strong{text-align:right;font-weight:600}
.sp-head span{font-size:11px;font-weight:650;text-align:right;color:var(--muted)}
.sp-name{all:unset;cursor:pointer;color:var(--muted);text-align:left}
.sp-name[aria-pressed="true"]{color:var(--fg);font-weight:650}
.sp-name.sp-plain{cursor:default}
.sp-name:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.sp-chart{margin:2px 0}.sp-chart figcaption{font-size:11px;font-weight:650;color:var(--muted)}
.sp-chart svg{width:100%;height:64px;display:block;cursor:pointer}
.sp-chart>div{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
.sp-line{stroke-width:1.8;stroke-linejoin:round}
.sp-controls{--sp-arm-0:var(--accent);--sp-arm-1:#c5771f}
.sp-line.sp-arm-0{stroke:var(--sp-arm-0)}.sp-line.sp-arm-1{stroke:var(--sp-arm-1)}
.sp-head .sp-arm-0{color:var(--sp-arm-0)}.sp-head .sp-arm-1{color:var(--sp-arm-1)}
.sp-cursor{stroke:currentColor;stroke-width:1}.sp-event{stroke:currentColor;stroke-width:1;opacity:.55}
.sp-interval{fill:currentColor;opacity:.12}.sp-interval-row{margin:0;font-size:12px;line-height:1.4;color:var(--muted)}
.sp-steps,.sp-event-row,.sp-arms{display:flex;gap:5px}
.sp-steps button,.sp-event-row button{border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:5px 7px;font:inherit;cursor:pointer}
.sp-steps button{flex:1}.sp-event-go{flex:1;text-align:left}
.sp-events{display:grid;gap:4px}
.sp-choice{display:grid;gap:3px;flex:1}.sp-choice>span{font-size:11px;font-weight:650;color:var(--muted)}
.sp-controls .run-select{width:100%;min-width:0}
.view:has(.sp-controls){max-height:calc(100% - 148px);overflow:auto}
.swatch-sp-simulated{background:radial-gradient(circle at 34% 30%,color-mix(in srgb,var(--accent) 35%,#fff) 0 16%,var(--accent) 58%,color-mix(in srgb,var(--accent) 78%,#000))}
.swatch-sp-context{background:repeating-linear-gradient(0deg,var(--ghost) 0 2px,color-mix(in srgb,var(--ghost) 60%,#000) 2px 3px)}
.swatch-sp-mark{background:radial-gradient(circle at 35% 32%,#f0a6cf 0 14%,#c2478f 52%);border-radius:50%}
.swatch-sp-simulated-form{background:radial-gradient(circle at 34% 30%,#fff 0 16%,var(--plate-edge) 58%,var(--muted))}
.swatch-sp-context-form{background:repeating-linear-gradient(0deg,var(--plate-edge) 0 2px,var(--muted) 2px 3px)}
.swatch-sp-mark-form{background:radial-gradient(circle at 35% 32%,#fff 0 14%,var(--muted) 56%);border-radius:50%}
.swatch-sp-blank{background:repeating-linear-gradient(90deg,var(--muted) 0 3px,color-mix(in srgb,var(--muted) 55%,var(--bg)) 3px 6px)}
.swatch-sp-faded{background:color-mix(in srgb,var(--ghost) 22%,transparent);box-shadow:inset 0 0 0 1.5px color-mix(in srgb,var(--ghost) 70%,transparent)}
.sp-colour select[aria-busy="true"]{opacity:.7}
`;
