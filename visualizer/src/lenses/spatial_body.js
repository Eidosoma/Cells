// A run's bodies drawn with one of the viewer's body models, in the spatial replay's view (src/lenses/spatial.js;
// docs/spatial_replay_v2/DECISIONS.md, decision 15; BODY_MODELS.md; VIEWER_AND_PACKAGER.md, sections 9 and 17).
//
//   BodyChoice   the lens's one: which model the visitor chose under "Drawn as" (none: the runs' own recorded shapes),
//                which models fit the runs shown and why another does not, and each arm's BodyScene, kept for as long
//                as its run is shown, so that a change of colour or of scale builds no model again. A run's bodies are
//                bound by its `body_models` entries where it lists them (src/bodies/binding.js, bindRun), and by the
//                viewer's convention only where it lists none, which the page then says is a guess
//   BodyScene    one arm's: one model (src/bodies/) for every body of the run that it binds, however many, placed at
//                each frame from the package's reader: each body by its frame, each turning part by its own, which
//                the recorded phase turns. A part whose foot is the model's to place keeps that turn, and stands where
//                the model put its foot on the body (BodyModel.moveFoot), not on the declared mount
//   the words    what the picture, the legend and a part's panel say of a model drawn (BodyChoice.names, bodyLegend,
//                BodyChoice.wordsOf), and what a press on a part of the picture that no port binds says (`pictured`)
//
// What stays the view's own and is never a model's: the rule for a part that turns too fast to be followed (the
// lens's sharpness and SweptBody, src/lenses/spatial_swept.js: a model only says what its part sweeps); which
// quantity colours which place, on which scale (src/lenses/spatial_colour.js); and the marks that say what is the
// run's and what is an illustration (schema/QUANTITY_LAYERS.md, rules 6 and 11).
//
// What a frame costs here, for b bodies with n turning parts in all: one read of the frames the scene places
// (RunView.framesAt with the scene's list, made once, through the scene: ArmScene.frameOf; the reader reads each pose
// track and each phase track that places them once for it), b + n views of the scene's buffers taken, one row of each
// state track and of the quantity that colours a place (RunView.entitiesAt, every entity at once), b + n matrices
// composed by the model, and the swept forms placed of the parts that turn fast,
// each from where its part's drawing begins (BodyModel.sweptFrom). Nothing is made at a frame but what the reader itself
// returns. A body none of whose turns can be seen (judge: a few pixels on the screen, under UNSEEN_PIXELS for its parts'
// whole room, or wholly off it), not drawn whole and held by nothing the visitor chose, is placed whole and drawn as
// itself, but the lens reads no angle of its parts for their sharpness and nothing it sweeps is shown or placed.

import * as T from "../three.js";
import { focalOf } from "../core/focal.js";
import { bindRun, placeNamed, placeOf } from "../bodies/binding.js";
import { MOST_BEADS, PLACE_DISPLAYS, signedOf } from "../bodies/body_model.js";
import { senseAt, senseRuns, sideOf, threadState } from "../bodies/filament_forms.js";
import { bodyChoices, modelOfKind } from "../bodies/registry.js";
import { placeSource, readPlacesMany } from "../spatial/places.js";
import { Series } from "../spatial/series.js";
import { finishMaterial, ringSpacing, setTheme } from "./spatial_finish.js";
import { loadBeside } from "./protein_shelves.js";
import { scaleOf } from "./spatial_colour.js";
import { entityId } from "./spatial_ids.js";
import { SweptBatch, SweptBody } from "./spatial_swept.js";

/** How opaque the form a thread sweeps is drawn, as glass: faint, so that the body behind it still reads. */
const SHEATH = 0.3;
/**
 * The widest, in pixels drawn (the page's pixels times the stage's ratio of drawn pixels to them), that the whole room a
 * body's turning part sweeps (BodyModel.turnRoom: a thread's helix across, both sides of its axis) may be for no turn of
 * the part to be seen, sharp or blurred: the width of the line one drawn pixel wide that a far thread is drawn as, which
 * then covers all it sweeps. Judged at the body's nearest reach to the camera. The picture's own bound (for
 * bodies-in-medium's rods, 2.5 µm long with a room of 0.43 µm, a body under about 5.8 drawn pixels long: 2.9 of the page's
 * pixels where the stage draws two for each), open to the lead.
 */
export const UNSEEN_PIXELS = 1;
/** How near the camera may come while a model is drawn, in the picture's units: near enough for a machine at a part's foot. */
export const MODEL_CLOSEST = 0.03;
/** How far below the top of the screen, in pixels, the picture's words are held while a model is drawn: under the bar and the page's own line. */
const PINNED_AT = 150;
/**
 * On a window narrower than this the picture's words of a model take two lines (spatial_legend.js, .label-model wraps
 * them inside the window), and are held lower by that much more, so that the upper line stays clear of the page's controls.
 */
const WRAPS_UNDER = 664, WRAPPED_LOWER = 29;
/** On a window narrower than this the page's controls take a second row, which ends this far under the bar (viewer.js, styles.js). */
const TWO_ROWS_UNDER = 760, SECOND_ROW = 56;
/** How far down the picture its own words are to start, in pixels, to stand clear of the bar and of the controls under it. */
export const clearAtHead = (labels, stage) => (labels?.keepClear?.top || 0) + (stage.width < TWO_ROWS_UNDER ? SECOND_ROW : 0);
/** What the picture, the legend and a panel all say of a model drawn (rule 11). */
export const ILLUSTRATION = "An illustration, not recorded by the run";
/**
 * What the picture says of a body drawn by the viewer's model (sections 9 and 17, BODY_MODELS.md): its form is the model's,
 * an illustration, and where it is and how it moves is the run's; said so that no reader takes it to be about the run
 * itself (13 December 2026: "Illustration: not a run" read as if the replay were none). The same words over the picture
 * and first in the legend's notes; the key and a part's panel say the same in their own few words.
 */
export const formWords = (many, species) => (many ? `The bodies' form is the viewer's model of ${species}, an illustration; where they are and how they move is the run's` : `The body's form is the viewer's model of ${species}, an illustration; where it is and how it moves is the run's`);
/** What the page says where a run names no model and the viewer's convention bound it. */
export const GUESSED = "The run names no model of its body: the viewer bound it by its own convention, a guess";
/** The word the page's address gives for the runs' own recorded shapes, where a package would open drawn by its model (`body=shapes`). */
export const SHAPES = "shapes";
const NO_SAMPLES = Object.freeze([{ count: 1, low: 0, high: 0, codes: new Set(), note: null }]);
const UP = new T.Vector3(0, 1, 0);

/**
 * The page's id of a part a model draws that no port binds (a body's hairs, the drum at a thread's foot): what it is,
 * and the entity of the run it is drawn on, `spatial-model:<run>:<what>:<entity>`. It names no part of the run, and a
 * press on it opens no card of the run: it says that it is the picture's own (BodyChoice.pictured).
 */
export const ownPartId = (runId, what, entity) => `spatial-model:${runId}:${what}:${entity}`;
/** An id of a part of the picture's own read: { runId, what, entity }, or null. */
export function parseOwnId(id) {
  const found = /^spatial-model:([^:]+):([a-z]+):(.+)$/.exec(id || "");
  return found ? { runId: found[1], what: found[2], entity: found[3] } : null;
}

export class BodyScene {
  /**
   * `run` is an opened RunView; `choice` a model and a species' sizes for it (src/bodies/registry.js); `bindings` what
   * of the run feeds its ports, one for each body the model draws (each fits it). `numbers` is the stage's shared set of
   * the resting look (none without a stage).
   */
  constructor(run, choice, bindings, { numbers = null, dark = false, threads = "forms" } = {}) {
    this.run = run;
    this.choice = choice;
    this.bindings = bindings;
    this.numbers = numbers;
    this.dark = dark;
    // In a replay what moves is the run's: the model's crowd does not jostle and its membrane does not shimmer
    // (schema/QUANTITY_LAYERS.md, rule 12). Light through thin parts and surface grain follow the page's look.
    const still = numbers ? { ...numbers, drift: { value: 0 }, shimmer: { value: 0 } } : null;
    // Its threads in their forms where the species' file gives them (section 19), unless the visitor asked for them rigid.
    const model = (this.model = new choice.model({ params: choice.params, bindings, dress: { numbers: still, dark }, threads }));
    // The motors' turning and the bodies' places, read once for the threads' forms (readMotors): null until asked.
    this.motors = null;
    this.changed = null; // given by the view: what to do once they are read (draw again, say it in the legend)
    model.pick = (entity) => entityId(run.id, entity);
    model.own = (what, entity) => ownPartId(run.id, what, entity);
    this.group = new T.Group();
    this.group.add(model.root);
    // Which body and which part each bound entity is, and the shape each body's model stands in place of.
    this.bodyIndex = new Map(bindings.map((binding, b) => [binding.body.entity, b]));
    this.partIndex = new Map(model.turning.map((part, p) => [part.entity, p]));
    // Each turning part by its frame's id; and, for each body, whether its middle stands within the window by its length
    // (`seenAt`), whether no turn of its parts can be seen (`unseen`, judged at each placing: judge), and whether the
    // visitor holds it or one of its parts (`held`: chosen, under the pointer, kept in the middle or marked; hold).
    this.frameParts = new Map(model.turning.map((part, p) => [part.frame, p]));
    this.seenAt = new Uint8Array(model.bodies);
    this.unseen = new Uint8Array(model.bodies);
    this.held = new Uint8Array(model.bodies);
    const places = (port) => choice.model.placesOf(port)[0]?.id ?? null;
    this.places = { body: places("body"), turning: places("turning") };
    // What each turning part sweeps, drawn by the view's own rule: made for a scale, when the scene gives one.
    this.swept = model.turning.map(() => null);
    this.scale = null;
    this.wanted = 0; // the level of detail the screen last asked for
    this.later = null; // given by the view where it can build a level after a frame: (this scene) => void
    // Each turning part's recorded state, where the run records one: its tones are a category's, as colour by value gives them.
    this.stateIds = [...new Set(model.turning.map((part) => part.state).filter(Boolean))];
    this.stateTrack = run.tracks.get(this.stateIds[0]) ?? null;
    this.stateScales = new Map();
    // Each track read for every entity at once: its entities' places in its list, found once, and its row at the frame
    // last painted (the reader's own answer, `rows`), kept in fields made here: nothing is made at a frame.
    this.slots = new Map();
    this.rows = new Map();
    // What the convention shows where (a convention binding names no place): one answer for each port, made once.
    this.conventionAt = { body: { place: this.places.body, of: "body" }, turning: { place: this.places.turning, of: "turning" } };
    // What the reader is asked of each bound entity where it has no typed read (a stand-in), and the scratch a frame writes into: made here, once.
    this.ask = model.turning.map((part) => ({ entity: part.entity }));
    this.askBody = bindings.map((binding) => ({ entity: binding.body.entity }));
    this.rgb = [0, 0, 0];
    this.colour = new T.Color();
    this.ghost = new T.Color("#8a94a0");
    this.stateTone = STATE_TONE; // how much of a recorded state's colour a thread takes over its own grey (paint)
    this.lit = new Map(); // a turning part's entity -> the outline's ink, where it is lit in place of a band (light)
    this.at = new T.Vector3();
    this.setPalette({ dark });
  }

  /** The binding of the first body: for what every body of a run shares (its unit, whether it is declared or guessed). */
  get binding() {
    return this.bindings[0];
  }

  /**
   * Whether the model draws an entity of the run in place of its declared shapes; with `shape`, in place of that
   * shape. A body's entry names the one shape its model stands in place of (BODY_MODELS.md, point 7): its other shapes
   * are still drawn. A turning part an entry binds is the model's to draw whole (its turning port), and the model stands
   * in place of every shape of it. The convention stands in place of every shape of a bound entity.
   */
  draws(entity, shape = null) {
    const b = this.bodyIndex.get(entity);
    if (b !== undefined) {
      const binding = this.bindings[b];
      return !binding.declared || !shape || shape.representation_id === binding.body.capsule?.representation_id;
    }
    return this.partIndex.has(entity);
  }

  /** Whether the model draws something for an entity of the run: a body, or a turning part's thread. */
  binds(entity) {
    return this.bodyIndex.has(entity) || this.partIndex.has(entity);
  }

  /** The page's palette, and with it the theme: the model's colours by kind, and the tones of a recorded state. */
  setPalette(palette) {
    this.palette = palette ?? {};
    this.dark = Boolean(this.palette.dark);
    this.ghost.set(this.palette.ghost || "#8a94a0");
    this.model.setPalette(this.palette);
    this.stateScales.clear();
    for (const id of this.stateIds) this.stateScales.set(id, scaleOf(this.run.tracks.get(id), NO_SAMPLES, { dark: this.dark }));
    this.stateScale = this.stateScales.get(this.stateIds[0]) ?? null;
    for (const swept of this.swept) {
      if (!swept) continue;
      setTheme(swept.solid, this.dark);
      setTheme(swept.clear, this.dark);
    }
  }

  /** Taken into an arm's scene: at the scene's scale, the forms the turning parts sweep are made (anew where the scale changed). */
  attach(scene) {
    if (scene.scale === this.scale) return;
    this.scale = scene.scale;
    this.model.setScale?.(this.scale);
    this.dropSwept();
    // One solid glass for every part (each form's batch is by its outline and this material); a clear glass each, whose
    // opacity is the form's own as it fades in (SweptBody.show).
    const glass = () => Object.assign(finishMaterial("faded", { numbers: this.numbers, vertexColours: true, dark: this.dark }), { opacity: SHEATH });
    const solid = (this.sheath = glass());
    this.model.turning.forEach((part, p) => {
      const swept = this.model.sweptOf(p);
      if (!swept) return;
      const loops = swept.loops.map((loop) => loop.map(([r, h]) => [r * this.scale, h * this.scale]));
      const clear = glass(), mesh = new T.Mesh(new T.BufferGeometry(), solid);
      mesh.visible = false;
      mesh.frustumCulled = false;
      mesh.userData.pick = () => entityId(this.run.id, part.entity);
      // Once the threads are drawn in their forms the view's form about the part's axis is never shown, and is neither
      // pressed nor outlined (the model's own room about each thread stands in its place).
      mesh.userData.unpickable = this.model.formsLive;
      // A body of revolution about the package's own axis on the package's own mount, placed and faded as the view's swept forms are.
      this.swept[p] = new SweptBody({ frame_id: part.frame }, p, part.attachment, mesh, UP, 0, { solid, clear, loops, spacing: ringSpacing(swept.thick * this.scale) });
      this.group.add(mesh);
    });
    // Drawn in the scene's batches of swept forms (spatial_swept.js): a few draws for every part, however many bodies.
    this.batch = new SweptBatch([], this.swept.filter(Boolean), this.group, (form) => entityId(this.run.id, this.model.turning[form.index].entity));
  }

  /** Every part's swept form let go, with their batches and the glass they share. */
  dropSwept() {
    this.batch?.dispose();
    this.batch = null;
    for (let p = 0; p < this.swept.length; p += 1) {
      const swept = this.swept[p];
      if (!swept) continue;
      swept.mesh.removeFromParent();
      swept.dispose();
      this.swept[p] = null;
    }
    this.sheath?.dispose();
    this.sheath = null;
  }

  /**
   * The level of detail that fits the screen, for each body by its own size on the screen (the model draws a few bodies
   * whole at most: assignLevels). A level whose layers are not built yet is not built in this frame where the view can
   * build it after one (`later`, the BodyChoice's): the frame is drawn with the levels built, or the first, and no
   * picture waits for a whole cell to be built. Without a screen every body takes the level the model has. `judged`:
   * each body's size was judged at this placing already (place), and is not judged again.
   */
  fit(scene, judged = false) {
    const model = this.model, { bodyShown, wantedLevel, bodyPixels } = model, seenAt = this.seenAt;
    let level = 0, changed = false;
    if (!(judged ? this.screened : this.judge(scene))) {
      if (model.level === null) changed = model.setLevel(0);
      wantedLevel.fill(model.level);
    } else {
      // A body off the screen (its middle further outside the window than its whole span) asks for none. A machine at a
      // foot is judged by its size at the body's nearest foot, where the camera may stand far nearer than the middle.
      // While the level last asked for is still being built, a body keeps the one it asked for as it would were it drawn
      // (levelFor's give): what is drawn at rest does not hang on how long the building took.
      const machine = model.machineSpan !== null, building = Boolean(this.later) && !model.has(this.wanted);
      for (let b = 0; b < model.bodies; b += 1) {
        const pixels = bodyPixels[b], seen = seenAt[b] === 1;
        const close = machine && bodyShown[b] && seen ? this.nearestFoot(b, scene, pixels) : pixels;
        level = Math.max(level, (wantedLevel[b] = bodyShown[b] && seen ? model.levelFor(pixels, building ? Math.max(model.bodyLevel[b], wantedLevel[b]) : model.bodyLevel[b], close) : 0));
      }
      this.wanted = level;
      if (this.later && !model.has(level)) {
        this.later(this);
        if (model.level === null) changed = model.setLevel(0);
      } else changed = model.setLevel(level);
    }
    // Each body drawn at its own level, as far as the levels built reach: where that changed, the rows are written again.
    if (model.assignLevels(model.level ?? 0) || changed) {
      model.placed();
      changed = true;
    } else if (model.detail?.()) changed = true; // a body near: its parts' detail by its size on the screen now (VIEWER_AND_PACKAGER.md, section 19.12)
    return changed;
  }

  /**
   * Each body's size on the screen at the frame placed: how many pixels one of the run's length units covers at its middle
   * (`bodyPixels`), what its level is judged by; whether its middle stands within its own length of the window (`seenAt`:
   * a body further off asks for no level); and whether no turn of its turning parts can be seen (`unseen`): a body not
   * drawn whole whose whole reach (BodyModel.reach about its middle, its threads and all) lies outside the camera's view,
   * or whose parts' room (BodyModel.turnRoom) is no wider on the screen than UNSEEN_PIXELS at its nearest reach to the
   * camera. Returns whether there was a screen to judge on (`screened`); without one (no camera, or no body shown) nothing
   * is judged, and every part is read and swept.
   */
  judge(scene) {
    const model = this.model, { bodyAt, bodyShown, bodyPixels, bodySlot } = model, { seenAt, unseen, at } = this;
    // A body shown at the frame placed (what the model's root is shown for, once it is applied: BodyModel.apply).
    this.screened = Boolean(scene.view) && bodyShown.indexOf(1) >= 0;
    if (!this.screened) {
      unseen.fill(0);
      return false;
    }
    const { camera, height } = scene.view, ndc = (this.ndc ??= new T.Vector3()), zoom = scene.zoom ?? 1;
    // The camera where it stands now, not where the last frame drawn left its matrices (a camera moved since, by a press
    // or a preset, would judge a body off the screen by the frame before).
    camera.updateMatrixWorld();
    const frustum = (this.frustum ??= new T.Frustum()), sphere = (this.sphere ??= new T.Sphere()), seen = (this.viewing ??= new T.Matrix4());
    frustum.setFromProjectionMatrix(seen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    // The model's reach and its parts' room in the picture (the arm's group drawn `zoom` times its scale while it eases),
    // and the pixels drawn for a unit of the picture at a distance of one from the camera: `height` is the page's, and the
    // stage draws as many pixels as the screen has to the page's, up to two (core/stage.js; the view's `ratio` where the
    // page gives one), and a far thread's line is one drawn pixel wide.
    const ratio = scene.view.ratio ?? Math.min(globalThis.devicePixelRatio || 1, 2);
    const room = model.turnRoom, reach = model.reach * scene.scale * zoom, across = room === null ? 0 : room * scene.scale * zoom, perUnit = ratio * focalOf(camera, height), longest = model.span ?? 0;
    for (let b = 0; b < model.bodies; b += 1) {
      if (!bodyShown[b]) {
        bodyPixels[b] = seenAt[b] = unseen[b] = 0;
        continue;
      }
      const pixels = (bodyPixels[b] = scene.pixelsPerUnit(at.set(bodyAt[3 * b], bodyAt[3 * b + 1], bodyAt[3 * b + 2])) * scene.scale);
      ndc.copy(at).add(scene.group.position).project(camera);
      const span = longest * pixels;
      seenAt[b] = ndc.z <= 1 && (Math.abs(ndc.x) - 1) * (height * camera.aspect) / 2 <= span && (Math.abs(ndc.y) - 1) * height / 2 <= span ? 1 : 0;
      if (room === null || bodySlot?.[b] >= 0 || model.bodyLevel[b] > 0) {
        unseen[b] = 0; // a model that says nothing of its parts' room, or a body drawn whole or near: read and swept as ever
        continue;
      }
      sphere.center.copy(at).multiplyScalar(zoom).add(scene.group.position);
      sphere.radius = reach;
      const near = camera.position.distanceTo(sphere.center) - reach;
      unseen[b] = !frustum.intersectsSphere(sphere) || (near > 0 && (across * perUnit) / near <= UNSEEN_PIXELS) ? 1 : 0;
    }
    return true;
  }

  /** Whether the model draws a turning part on a frame (by the frame's id). */
  drawsTurn(frameId) {
    return this.frameParts.has(frameId);
  }

  /**
   * Whether no turn of the part on a frame (by the frame's id) can be seen, as judged at the placing before (judge), and
   * nothing of its body is held by the visitor (hold): the lens then leaves its sharpness unread (ArmScene.wantsSharpness).
   */
  turnUnseen(frameId) {
    const p = this.frameParts.get(frameId);
    if (p === undefined) return false;
    const b = this.model.partBody[p];
    return this.unseen[b] === 1 && this.held[b] === 0;
  }

  /**
   * What the visitor holds of the run (SpatialLens.heldIn): the entities chosen, under the pointer, kept in the middle and
   * marked by an entry chosen. A body held, or one whose turning part is held, is read and swept at every size.
   */
  hold(ids) {
    const held = this.held.fill(0), partBody = this.model.partBody;
    for (const id of ids ?? []) {
      const b = this.bodyIndex.get(id), p = this.partIndex.get(id);
      if (b !== undefined) held[b] = 1;
      else if (p !== undefined) held[partBody[p]] = 1;
    }
  }

  /**
   * The motors' turning and the bodies' places, read once for the threads' forms (section 19.2), never in a frame: each
   * turning part's angle whole (the charts' reader, Series), worked out into where its sense changes as seen from the
   * thread's far end (senseRuns: across a segment's boundary, a masked row or an exact event that says the track is not
   * continuous, nothing is read), and let go; and every body's saved places (readPlacesMany), for which end of its rod is
   * behind. Then the model draws its threads in their forms (goLive), and `changed` is told. Where the species' file
   * gives no forms, nothing is read. Resolves when done, and never rejects: what could not be read is said (`motors.why`),
   * and the threads stay the rigid helix.
   */
  readMotors() {
    const model = this.model, run = this.run;
    if (!model.threadForm) return Promise.resolve();
    if (this.motors) return this.motors.read;
    const motors = (this.motors = { state: "reading", runs: [], places: [], why: null, read: null });
    const breaks = (trackId) => (run.events ?? []).filter((event) => event.time !== null && Array.isArray(event.continuity) && event.continuity.some((item) => item?.track_id === trackId && item.continuous === false)).map((event) => event.time);
    motors.read = (async () => {
      try {
        const series = new Series();
        const read = await Promise.all(model.turning.map((part) => series.read(run, part.phase, 0)));
        motors.runs = read.map((one, p) => (one.n > 1 ? senseRuns(one, model.wayOf(p), breaks(model.turning[p].phase)) : null));
        series.clear();
        // Each body's places, for which end is behind; a body with none has its bundle where its parts lean (sideOf).
        try {
          motors.places = await readPlacesMany(run, this.bindings.map((binding) => placeSource(run, binding.body.entity)));
        } catch {
          motors.places = [];
        }
        motors.state = "read";
        if (!this.disposed) {
          model.goLive();
          for (const swept of this.swept) if (swept) swept.mesh.userData.unpickable = true;
        }
      } catch (error) {
        motors.state = "failed";
        motors.why = String(error?.says ?? error?.message ?? error);
      }
      if (!this.disposed) this.changed?.(this);
    })();
    return motors.read;
  }

  /**
   * Each thread's state and each body's bundle at a time (section 19): from the motors' turning and the bodies' places
   * read once (readMotors) and the time alone, into the model's own arrays: every shown body and every shown part, those
   * whose turn cannot be seen too (judge): a thread's form and its place in the bundle are seen at sizes where its turn is
   * not, and they ask for no read of the run.
   */
  formsAt(time, side = "at") {
    const model = this.model, motors = this.motors, filament = model.filament;
    if (!model.formsLive || motors?.state !== "read") return;
    const window = filament.changes.join, axis = (this.axisAt ??= [0, 0, 0]), q = model.bodyTurn, a = model.axisOf;
    for (let b = 0; b < model.bodies; b += 1) {
      if (!model.bodyShown[b]) continue;
      // The rod's long axis in the world at the time: its axis in the body's frame turned by the body's recorded turn.
      const x = a[3 * b], y = a[3 * b + 1], z = a[3 * b + 2], qx = q[4 * b], qy = q[4 * b + 1], qz = q[4 * b + 2], qw = q[4 * b + 3];
      const tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x);
      axis[0] = x + qw * tx + (qy * tz - qz * ty);
      axis[1] = y + qw * ty + (qz * tx - qx * tz);
      axis[2] = z + qw * tz + (qx * ty - qy * tx);
      model.bodyEnd[b] = sideOf(motors.places[b] ?? null, time, window, axis, model.lean[b]);
    }
    const length = model.filamentLength;
    for (let p = 0; p < model.count; p += 1) {
      if (!model.partShown[p] || !model.bodyShown[model.partBody[p]]) continue;
      threadState(motors.runs[p], time, filament, length, model.formStates[p], side);
    }
  }

  /**
   * What turning part p's motor does at a time, read from its recorded angle, in words for its card (section 19.6): the
   * run's. { text, title, value }, as a card's line of a value at the time shown is.
   */
  motorWordsAt(p, time, side = "at") {
    const model = this.model, motors = this.motors, filament = model.filament;
    if (!filament) return { text: "Not read: the picture draws its thread rigid", title: "", value: null };
    if (motors?.state === "failed") return { text: `Could not be read (${motors.why})`, title: "", value: null };
    if (motors?.state !== "read") return { text: "Being read from its recorded angle", title: "", value: null };
    const runs = motors.runs[p], sense = senseAt(runs, time, side);
    if (sense === null) return { text: "The run gives no two saved angles of it to read a turning from", title: "", value: null };
    const way = filament.swims.sense > 0 ? "counter-clockwise" : "clockwise", other = filament.swims.sense > 0 ? "clockwise" : "counter-clockwise";
    const text = sense === 0 ? "Standing still: its recorded angle does not change" : sense === filament.swims.sense ? `Turning ${way} seen from its thread's far end: the way its species swims` : `Turning ${other} seen from its thread's far end: the other way`;
    return { text, title: "read from the change of its recorded angle between the saved samples on either side of the time shown", value: sense };
  }

  /** What turning part p's thread is drawn as at a time, in words for its card: the picture's own (section 19.6). */
  threadWordsAt(p, time, side = "at") {
    const model = this.model, filament = model.filament, motors = this.motors;
    if (!filament || motors?.state !== "read") return { text: model.formsSays?.().legend ?? "", title: "", value: null };
    const state = threadState(motors.runs[p], time, filament, model.filamentLength, (this.wordsState ??= { forms: [0, 0, 0], fronts: [0, 0] }), side);
    const form = filament.forms[state.forms[0]].label, outer = filament.forms[state.forms[2]].label;
    const changing = state.changing ? `changing from ${outer} to ${filament.forms[state.toward].label}, ${Math.round(state.done * 100)} in 100 of the way from its foot to its tip` : form;
    // Its weight in the bundle: its own place in it, times the bundle's strength behind its body at the frame last placed.
    const weight = state.join * Math.abs(model.bodyEnd[model.partBody[p]]);
    const bundle = weight >= 0.999 ? "in the bundle" : weight <= 0.001 ? "out of the bundle" : `${Math.round(weight * 100)} in 100 of the way into the bundle`;
    return { text: `${changing}; ${bundle}`, title: "the picture's own, from the species' file and the motor's recorded turning: the run records no form", value: state.forms[0] };
  }

  /** How many pixels one of the run's length units covers at body b's foot nearest the camera, at the frame placed: at least `pixels`, the body's middle's. */
  nearestFoot(b, scene, pixels) {
    const model = this.model, at = (this.footAt ??= new T.Vector3());
    let most = pixels;
    for (let p = model.firstPart[b]; p < model.firstPart[b + 1]; p += 1) if (model.partShown[p]) most = Math.max(most, scene.pixelsPerUnit(at.set(model.partAt[3 * p], model.partAt[3 * p + 1], model.partAt[3 * p + 2])) * scene.scale);
    return most;
  }

  /**
   * Place the model at a time, about `origin` (a point of the world, in the run's length unit), in `scene` (the arm's
   * ArmScene, whose frames, sharpness and scratch it reads). Each body is given its frame and each turning part its own
   * as the reader composes them, the recorded phase and all: nothing is turned here. A part whose foot the model placed
   * itself keeps that turn, and the model moves it to its foot when it applies the frame.
   */
  place(time, side, origin, scene) {
    const { run, model, bindings } = this, scale = scene.scale, feet = model.feet;
    // Each body's and each turning part's entity's life compared with its span, its place in the reader's spans found
    // once (ArmScene.lifeIndex and livesWith: the reader's lifeSpans); a member of a population asks the reader.
    const lives = (this.lifeOf ??= Int32Array.from(bindings, (binding) => scene.lifeIndex(binding.body.entity)));
    const partLives = (this.partLifeOf ??= Int32Array.from(model.turning, (part) => scene.lifeIndex(part.entity)));
    for (let b = 0; b < model.bodies; b += 1) {
      const binding = bindings[b], body = scene.livesWith(lives[b], binding.body.entity, time, side) ? scene.frameOf(binding.body.frame, time, side) : null;
      const shown = body?.available ? 1 : 0;
      model.bodyShown[b] = shown;
      if (!shown) continue;
      const p = body.position, q = body.orientation;
      for (let n = 0; n < 3; n += 1) model.bodyAt[3 * b + n] = (p[n] - origin[n]) * scale;
      for (let n = 0; n < 4; n += 1) model.bodyTurn[4 * b + n] = q[n];
    }
    // Each body's size on the screen at this placing (judge), before its parts: a part of a body none of whose turns can
    // be seen, and that the visitor does not hold, is placed whole by its read frame and drawn as itself, sharp: its
    // sharpness is not read and what it sweeps is neither shown nor placed.
    this.judge(scene);
    const { unseen, held } = this;
    for (let k = 0; k < model.count; k += 1) {
      const part = model.turning[k], b = model.partBody[k], frame = model.bodyShown[b] && scene.livesWith(partLives[k], part.entity, time, side) ? scene.frameOf(part.frame, time, side) : null;
      const shown = frame?.available ? 1 : 0;
      model.partShown[k] = shown;
      if (shown) {
        const p = frame.position, q = frame.orientation;
        for (let n = 0; n < 3; n += 1) model.partAt[3 * k + n] = (p[n] - origin[n]) * scale;
        for (let n = 0; n < 4; n += 1) model.partTurn[4 * k + n] = q[n];
      }
      const swept = this.swept[k], own = model.formsLive;
      if (unseen[b] === 1 && held[b] === 0) {
        model.showPart(k, !own && swept && !shown ? 0 : 1);
        swept?.show(1, false);
        continue;
      }
      // How sharply the part is drawn is the lens's word for its frame (read now where the lens left it unread at the
      // placing before's size: sharpnessOf); as it goes, what it sweeps stands in its place. A thread in its forms has left
      // its part's axis: the model draws the room its helix turns in about its own centreline (`own`), and the view's form
      // about the axis is not shown.
      const sharp = scene.sharpnessOf(part.frame);
      if (own) {
        model.showPart(k, shown ? sharp : 0);
        swept?.show(1, false);
        continue;
      }
      model.showPart(k, swept ? (shown ? sharp : 0) : 1);
      swept?.show(sharp, shown === 1);
    }
    // Each thread's form and each body's bundle at the time (section 19), from what was read once and the time alone.
    this.formsAt(time, side);
    this.lastPaint = { time, side, scene }; // for a part lit or let go between two placings (light)
    this.paint(time, side, scene);
    model.painted();
    model.apply(scale);
    this.fit(scene, true);
    // What each part sweeps, placed once each body's level is known (fit): it begins where the part's drawing does
    // (sweptFrom), so that it never stands over what the model draws at the foot (the machine there, where it is drawn).
    for (let k = 0; k < model.count; k += 1) {
      const swept = this.swept[k];
      if (!swept?.mesh.visible) continue;
      // Where the part's foot stands on the body: the run's mount, or where the model put the foot of a part whose
      // foot is its to place (BodyModel.feet). What the part sweeps stands where its thread does.
      const body = scene.frameOf(bindings[model.partBody[k]].body.frame, time, side), mx = feet[3 * k], my = feet[3 * k + 1], mz = feet[3 * k + 2], q = body.orientation, p = body.position;
      // The foot in the picture: the body's frame applied to it, about the origin.
      const tx = 2 * (q[1] * mz - q[2] * my), ty = 2 * (q[2] * mx - q[0] * mz), tz = 2 * (q[0] * my - q[1] * mx);
      this.at.set((mx + q[3] * tx + (q[1] * tz - q[2] * ty) + p[0] - origin[0]) * scale, (my + q[3] * ty + (q[2] * tx - q[0] * tz) + p[1] - origin[1]) * scale, (mz + q[3] * tz + (q[0] * ty - q[1] * tx) + p[2] - origin[2]) * scale);
      swept.height = model.sweptFrom(k);
      swept.place(this.at, q, scale, scene);
    }
    this.batch?.update();
  }

  /** The colour of a value on a scale, as a three.js colour written into the scene's own scratch; null where the value has none. */
  toneOf(scale, value) {
    if (value === undefined || scale.at(value, this.rgb) === null) return null;
    return this.colour.setRGB(this.rgb[0], this.rgb[1], this.rgb[2], T.SRGBColorSpace);
  }

  /**
   * Every entity's value of a track at a time, read once a frame (RunView.entitiesAt) and kept as the reader gives it
   * (`rows`); a track read alone where the reader has no typed read (a stand-in) keeps none.
   */
  readRow(trackId, time, side) {
    const run = this.run, track = run.tracks.get(trackId);
    if (!run.entitiesAt || (track?.axis ?? "entity") !== "entity" || !track?.entities) return this.rows.set(trackId, null);
    if (!this.slots.has(trackId)) this.slots.set(trackId, new Map(track.entities.map((id, k) => [id, k])));
    this.rows.set(trackId, run.entitiesAt(trackId, time, side));
  }

  /**
   * An entity's value of a track at the time last read (readRow), its member `memberAt` (0 for a quantity of one number),
   * or undefined. A track with no row kept is asked of the reader for the entity alone (`ask`: what it is asked, or the
   * function that gives it for an entity).
   */
  valueOf(trackId, entity, memberAt, ask, time, side) {
    const row = this.rows.get(trackId);
    if (row === null || row === undefined) return this.run.sample(trackId, time, side, typeof ask === "function" ? ask(entity) : ask).value;
    const k = row.values ? this.slots.get(trackId).get(entity) : undefined;
    return k === undefined || !row.valid[k] ? undefined : row.values[k * row.width + memberAt];
  }

  /**
   * What colours the model's places at a time. With a quantity chosen ("Colour by"), the place of the port it is shown
   * at takes its colour (an entry names that place; the convention takes the port it is recorded for), and the rest is
   * faint. With none, each thread takes the tone of its part's recorded state, where the run records one, and
   * everything else wears its own.
   */
  paint(time, side, scene) {
    const { model, bindings, places } = this, colouring = scene.colouring;
    // The scene's own rule (spatial_colour.js, colourRead): a quantity that lists members colours by the member chosen,
    // and one whose member this run does not list colours nothing here, the model no more than a shape.
    let port = null;
    if (colouring) {
      for (let b = 0; b < model.bodies && !port; b += 1) port = colouring.memberAt >= 0 ? this.shownAt(bindings[b], colouring.track)?.of ?? null : null;
      port ??= "other";
    }
    model.carry(port);
    model.clearPlaces();
    // A level or beads shown: which, and the sign the quantity states (beads are drawn only where it states one).
    this.display = null;
    const valued = colouring && (port === "body" || port === "turning"), sign = valued ? this.signOf(colouring.track) : null;
    if (valued) this.readRow(colouring.trackId, time, side);
    // Beads move with the playhead, the way the value's sign says: a lap of their path in a fortieth of the run.
    model.beadClock = (time - this.run.start) / ((this.run.end - this.run.start) / 40 || 1);
    if (port === "body" && places.body) {
      for (let b = 0; b < model.bodies; b += 1) {
        const binding = bindings[b], entity = binding.body.entity, at = this.shownAt(binding, colouring.track), shown = at?.of === "body";
        const value = shown ? this.valueOf(colouring.trackId, entity, colouring.memberAt, colouring.ask, time, side) : undefined;
        model.paint(shown ? at.place : places.body, b, shown ? this.toneOf(colouring.scale, value) : null, shown ? this.shareOf(at.display, value, colouring.scale, sign) : null);
      }
    }
    if (!port) for (let n = 0; n < this.stateIds.length; n += 1) this.readRow(this.stateIds[n], time, side);
    for (let k = 0; k < model.count; k += 1) {
      const part = model.turning[k], binding = bindings[model.partBody[k]];
      let tone; // undefined: the part's own dress
      if (port === "turning") {
        const at = this.shownAt(binding, colouring.track), value = at?.of === "turning" && colouring.track.entities?.includes(part.entity) ? this.valueOf(colouring.trackId, part.entity, colouring.memberAt, colouring.ask, time, side) : undefined;
        if (at?.of === "turning" && at.place !== places.turning) {
          // Shown at a place other than the thread (the motor's beads): the thread keeps its own dress.
          model.paint(at.place, k, value === undefined ? null : this.toneOf(colouring.scale, value), this.shareOf(at.display, value, colouring.scale, sign));
        } else tone = value === undefined ? undefined : this.toneOf(colouring.scale, value);
      } else if (!port && part.state && this.stateScales.get(part.state)) {
        // A recorded state is a tone over the thread's own grey, never a repaint (VIEWER_AND_PACKAGER.md, section 19.12):
        // the key's tones are these (stateKey).
        tone = this.toneOf(this.stateScales.get(part.state), this.valueOf(part.state, part.entity, 0, this.ask[k], time, side))?.lerp(this.ghost, 1 - this.stateTone) ?? undefined;
      }
      // A part the outline lights in its ink (thinner on the screen than the outline's band: light), whatever colours it.
      tone = this.lit.get(part.entity) ?? tone;
      if (model.litPart) model.litPart[k] = this.lit.has(part.entity) ? 1 : 0; // a lit thread too fast to follow, no fainter than before
      if (places.turning) model.paint(places.turning, k, tone);
      this.swept[k]?.tint(tone === undefined ? this.ghost : tone);
    }
  }

  /**
   * The turning parts the outline lights in its ink (`ink`), in place of its band about each (spatial_outline.js: a
   * thread thinner on the screen than the band, which would show as a dark band along it; VIEWER_AND_PACKAGER.md, section
   * 19.12): each drawn in the ink, and painted again at once where the parts lit changed.
   */
  light(entities, ink) {
    const key = [...entities].join("\n");
    if (key === (this.litKey ?? "") && (!entities.length || this.litInk?.equals(ink))) return;
    this.litKey = key;
    this.litInk = ink.clone();
    this.lit.clear();
    for (const entity of entities) this.lit.set(entity, this.litInk);
    if (!this.lastPaint) return;
    const { time, side, scene } = this.lastPaint;
    this.paint(time, side, scene);
    this.model.painted();
  }

  /**
   * What a display other than a tint draws of a value (body_model.js): a level's share of its scale (null past its
   * ends), or the beads of a rate, signed (none where the quantity states no sign: no direction is drawn that the
   * package does not state). Kept in `display` for the legend's words.
   */
  /** The sign a quantity states, in its words (signedOf), or null: beads are drawn only where it states one. */
  signOf(track) {
    return signedOf(track);
  }

  shareOf(display, value, scale, sign) {
    if (display !== "level" && display !== "beads") return null;
    this.display ??= { display, sign, past: 0, unsigned: display === "beads" && !sign };
    if (display === "level") {
      const share = this.model.fillFor(value, scale);
      if (share === null && value !== undefined) this.display.past += 1;
      return share;
    }
    return sign ? this.model.beadsFor(value, scale) : 0;
  }

  /**
   * Where a quantity is shown on one body's model: { place, of } where its entry names a place for it whose display
   * this viewer draws (an entry's `places`), or where the convention takes the port it is recorded for; else null.
   */
  shownAt(binding, track) {
    if (!track) return null;
    if (binding.declared) {
      const named = placeNamed(binding, track.id);
      return named && PLACE_DISPLAYS[named.display]?.built && this.choice.model.ports.places.some((place) => place.id === named.place && place.display === named.display) && placeOf(binding, track) ? named : null;
    }
    const of = placeOf(binding, track);
    return of ? this.conventionAt[of] : null;
  }

  dispose() {
    this.disposed = true;
    this.dropSwept();
    this.group.removeFromParent();
    this.model.dispose();
  }
}

/**
 * A machine's file read beside the page (src/lenses/protein_shelves.js, loadBeside), as the Machines side reads it; with
 * no page to read beside (a check without a browser, which gives its own loader), refused at once in words.
 */
export const loadMachineFile = (file) => (globalThis.document ? loadBeside(file) : Promise.reject(new Error("this page cannot fetch it: no page to read it beside, and no loader was given")));

export class BodyChoice {
  /**
   * How long the page's thread is held for pieces of a level before it is given back, in ms. The last piece begun is
   * finished: in turns of 24 ms, 6 to 9 of some 30 held the page for over 50 ms, in turns of 8 two of 46 (32 swimmers,
   * 2 January 2027).
   */
  static slice = 8;

  /**
   * `view` is the lens; `species` the scene's species (schema/SPECIES.md), from whose entries the models read their sizes;
   * `load` reads a machine's file by its path in the species' entry (`machines[].file`), resolving to its data.
   */
  constructor(view, species = [], { load = loadMachineFile } = {}) {
    this.view = view;
    this.load = load ?? loadMachineFile;
    this.machineFiles = new Map(); // a machine's file -> the promise of what reading it gave, { data } or { error }: read once
    this.reading = new Map(); // the BodyScenes whose model waits for its machine's file -> what waits for the frame to be drawn
    this.species = species ?? [];
    this.id = null; // the model drawn, "<model>.<species>"; null: the run's own recorded shapes
    this.wanted = null; // one asked for before the runs were read (the page's address)
    this.refusal = null; // why the model last asked for is not drawn, or for which bodies, or why the package opened without one, in words
    this.declined = false; // the runs' own shapes asked for (the card's choice, or the address's `body=shapes`)
    this.opened = false; // whether the opening rule has been applied to the runs shown (`settle`)
    this.scenes = new Map(); // a run -> its BodyScene, for the model drawn
    this.bindings = new Map(); // a run -> its bindings (src/bodies/binding.js, bindRun)
    this.followed = null; // the part kept in the middle because a model was chosen, and by nobody's own choice
    this.owed = new Set(); // the BodyScenes whose model wants a level of detail it has not built yet
    this.building = null; // what waits to build one: the stage's next frame drawn (a function), then a task of its own (the port)
    this.port = null; // what gives the building its turns (`soon`)
    this.unseen = null; // what waits for the first frame of a level just built
    // How the threads are drawn (section 19.7): "forms", the standard where the species' file gives a flagellum's forms
    // (each thread in its form, a bundle by rule), or "rigid", as the run turns them (the one helix of before). The
    // address keeps "rigid" in the model's word (`;threads=rigid`).
    this.threads = "forms";
    this.motorsWaiting = new Map(); // the BodyScenes whose motors' turning waits for the frame to be drawn -> what waits
  }

  /**
   * The threads drawn in their forms ("forms") or rigid ("rigid"), for every model drawn: the scenes are made again.
   * Returns whether anything changed.
   */
  setThreads(mode) {
    const threads = mode === "rigid" ? "rigid" : "forms";
    if (threads === this.threads) return false;
    this.threads = threads;
    this.forget();
    return true;
  }

  /**
   * The motors' turning a scene's model wants for its threads' forms (BodyScene.readMotors), read after the frame that
   * first shows the model and not in it, so that the first picture never waits for it; without a stage, at once. Once read,
   * the picture is placed again where it stands (each thread's form and bundle worked out at the time shown, not left as
   * they were before the turning was read, on a page paused as on one playing), and the legend says the forms are drawn.
   */
  readMotors(scene) {
    if (!scene.model.threadForm || scene.motors || this.motorsWaiting.has(scene)) return;
    scene.changed = () => {
      this.view.show?.(true);
      // What is outlined found again: a thread chosen or under the pointer before its forms were drawn was outlined by the
      // view's swept form about its part's axis, which its thread in its forms has left; now by its own form.
      this.view.outline?.again?.();
      this.view.outlined?.();
      this.view.stage?.invalidate();
      this.view.onChrome?.(); // the legend's words of the threads
      if (this.view.selected) this.view.onPanel?.();
    };
    const stage = this.view.stage;
    if (!stage?.afterRender) {
      scene.readMotors();
      return;
    }
    const drawn = () => {
      stage.afterRender.delete(drawn);
      this.motorsWaiting.delete(scene);
      setTimeout(() => {
        if (this.scenes.get(scene.run) === scene) scene.readMotors();
      }, 0);
    };
    this.motorsWaiting.set(scene, drawn);
    stage.afterRender.add(drawn);
    stage.invalidate();
  }

  /** Whether a level of detail is still to be built, a machine's file or the motors' turning still to be read: the lens is not at rest until it is (its `pending`). */
  get owing() {
    return this.owed.size > 0 || this.reading.size > 0 || this.motorsWaiting.size > 0 || [...this.scenes.values()].some((scene) => scene.motors?.state === "reading");
  }

  /** Whether a level of detail is being built, or is built and not drawn yet: what the page does before a run's check (spatial_checks.js, `stands`). */
  get forming() {
    return this.owed.size > 0 || this.unseen !== null;
  }

  /**
   * The machine's file a scene's model wants (rod_bacterium.js, machineFile: its bodies name their organism, whose file
   * names a machine at a flagellum's foot), read once for the page, after the frame that first shows the model and not
   * in it, so that the first picture never waits for it; without a stage, at once. What it gave is handed to the model
   * (`takeMachine`), which builds nothing to draw until a body asks for the machine's level. A scene let go meanwhile is
   * handed nothing.
   */
  readMachine(scene) {
    const file = scene.model.machineFile?.();
    if (!file || this.reading.has(scene)) return;
    const stage = this.view.stage;
    const read = () => {
      if (!this.reading.has(scene)) return;
      if (!this.machineFiles.has(file)) this.machineFiles.set(file, Promise.resolve().then(() => this.load(file)).then((data) => ({ data }), (error) => ({ error: error instanceof Error ? error : new Error(String(error)) })));
      this.machineFiles.get(file).then((given) => {
        if (!this.reading.delete(scene)) return;
        scene.model.takeMachine(given);
        this.view.stage?.invalidate();
        this.view.onChrome?.(); // the legend's words of the machine
        if (this.view.selected) this.view.onPanel?.(); // and a card open now
      });
    };
    if (!stage?.afterRender) {
      this.reading.set(scene, null);
      read();
      return;
    }
    const drawn = () => {
      stage.afterRender.delete(drawn);
      setTimeout(read, 0);
    };
    this.reading.set(scene, drawn);
    stage.afterRender.add(drawn);
    stage.invalidate();
  }

  /**
   * A level of detail a model wants and has not built is built after the frame that first wanted it and not in it,
   * one model at a time, in tasks of their own of a few pieces each (BodyModel.buildNext, as many as `slice` has room
   * for), so that the page answers between them: every frame until the last piece is drawn with the level the model had,
   * and the frame after it with the one it wanted. So a package that opens with a model shows its first picture before a
   * whole cell is built, and no cell is seen to come before the others.
   */
  owe(scene) {
    this.owed.add(scene);
    const stage = this.view.stage;
    if (this.building || !stage) return;
    const drawn = () => {
      stage.afterRender.delete(drawn);
      this.soon();
    };
    this.building = drawn;
    stage.afterRender.add(drawn);
    stage.invalidate();
  }

  /**
   * The next turn of the building, in a task of its own: by a message, since a browser holds back a timer set by a timer
   * (4 ms at least; between two turns of 8 ms some 20 went by). The port is open only while something is built.
   */
  soon() {
    if (!this.port) {
      const { port1, port2 } = new MessageChannel();
      port1.onmessage = () => this.build();
      this.port = port2;
    }
    this.building = this.port;
    this.port.postMessage(null);
  }

  /** No turn of the building is to come: its port closed, or the frame it waited for let go. */
  still() {
    if (typeof this.building === "function") this.view.stage?.afterRender.delete(this.building);
    this.building = null;
    this.port?.close();
    this.port = null;
  }

  /** Build the next pieces of the level one owed scene's model wants now; with the last, show the level, and ask for the frame that draws it. */
  build() {
    const scene = this.owed.values().next().value;
    if (!scene) return this.still();
    const model = scene.model, until = performance.now() + BodyChoice.slice;
    let built;
    try {
      do {
        built = true; // (a piece that fails is owed no more)
        built = model.buildNext(scene.wanted);
      } while (!built && performance.now() < until);
    } finally {
      if (built) {
        this.owed.delete(scene);
        this.still();
        const next = this.owed.values().next().value;
        if (next) this.owe(next);
      } else this.soon();
    }
    if (!built) return;
    model.setLevel(scene.wanted);
    // Each body at the level it asked for (fit judged it with the levels built then), as far as those built now reach:
    // nothing else judges again while the camera and the time stand still.
    if (model.assignLevels(model.level ?? 0)) model.placed();
    const stage = this.view.stage;
    if (stage?.afterRender && !this.unseen) {
      this.unseen = () => {
        stage.afterRender.delete(this.unseen);
        this.unseen = null;
      };
      stage.afterRender.add(this.unseen);
    }
    stage?.invalidate();
  }

  /** A run's bindings (src/bodies/binding.js, bindRun): its entries where it lists them, else the convention's. Made once. */
  bindingsOf(run) {
    if (!this.bindings.has(run)) this.bindings.set(run, bindRun(run));
    return this.bindings.get(run);
  }

  /**
   * How a choice draws a run: { fit: [Binding], unfit: [{ entity, label, why }], why } — the bodies it draws, those it
   * cannot with the reason (each drawn with its own recorded shapes), and why it draws none (null where it draws some).
   * A run that names its bodies' kind is drawn only by a model of that kind, and one that names its organism only with
   * that organism's file.
   */
  fitOf(run, choice) {
    const bound = this.bindingsOf(run);
    if (bound.refused) return { fit: [], unfit: [], why: bound.refused };
    const fit = [], unfit = [...bound.refusals];
    for (const binding of bound.bodies) {
      let why = null;
      if (binding.declared && modelOfKind(binding.kind) !== choice.model) why = modelOfKind(binding.kind) ? `its entry names the kind “${binding.kind}”, which another of this viewer's models draws` : `its entry names the kind “${binding.kind}”, of which this viewer has no model`;
      else if (binding.taxon !== null && binding.taxon !== choice.taxon) why = `its entry names the organism of the taxon ${binding.taxon}, and this is the file of ${choice.params.species.label}${choice.taxon ? ` (taxon ${choice.taxon})` : ""}`;
      else why = choice.model.misfit(binding, choice.params);
      if (why) unfit.push({ entity: binding.body.entity, label: binding.label, why });
      else fit.push(binding);
    }
    const why = fit.length ? null : unfit.length === 1 || new Set(unfit.map((item) => item.why)).size === 1 ? unfit[0]?.why ?? "it has no body this model draws" : `${unfit[0].label}: ${unfit[0].why}; and ${unfit.length - 1} more bodies for their own reasons`;
    return { fit, unfit, why };
  }

  /** Why a choice does not fit the runs shown, in words that name the run, or null where it draws a body of every run. */
  misfit(choice) {
    const arms = this.view.arms;
    for (const arm of arms) {
      const why = this.fitOf(arm.run, choice).why;
      if (why) return `${arms.length > 1 ? `${arm.label}: ` : ""}${why}`;
    }
    return null;
  }

  /**
   * What "Drawn as" offers beside the run's own shapes: [{ id, label, offered, why }], a model that does not fit listed
   * with the reason. Where the runs name a kind this viewer has no model of, or an organism it holds no file for, that
   * is listed too, not offered, with why: the declared shapes are drawn.
   */
  choices() {
    if (!this.view.built || this.view.traced) return [];
    // Runs in which no recorded pose moves anything have no body at all: they are offered no model and none is
    // listed, and their card is as it was before there were models. Every other misfit is listed with its reason.
    if (this.view.arms.every((arm) => this.bindingsOf(arm.run).noBody)) return [];
    const bodies = this.view.arms.flatMap((arm) => this.bindingsOf(arm.run).bodies ?? []), declared = bodies.filter((binding) => binding.declared);
    const kinds = [...new Set(declared.map((binding) => binding.kind))], taxa = [...new Set(declared.map((binding) => binding.taxon).filter((taxon) => taxon !== null))];
    // A run that names its bodies' kind is offered the models of that kind only, and where it names an organism, that organism's file only.
    const all = this.all().filter((choice) => (!kinds.length || kinds.includes(choice.model.kind)) && (!taxa.length || taxa.includes(choice.taxon)));
    const listed = all.map((choice) => {
      const why = this.misfit(choice);
      return { id: choice.id, label: choice.label, offered: !why, why };
    });
    for (const kind of kinds.filter((name) => !modelOfKind(name))) listed.push({ id: `kind:${kind}`, label: `a model of the kind “${kind}” the run names`, offered: false, why: `this viewer has no model of the kind “${kind}”, so the run's own recorded shapes are drawn` });
    for (const taxon of taxa.filter((number) => !this.all().some((choice) => choice.taxon === number && kinds.includes(choice.model.kind)))) listed.push({ id: `taxon:${taxon}`, label: `the organism the run names (taxon ${taxon})`, offered: false, why: `this viewer holds no file for the organism of the taxon ${taxon}, so the run's own recorded shapes are drawn` });
    return listed;
  }

  /** Every model the scene's species give (src/bodies/registry.js), read once. */
  all() {
    return (this.found ??= bodyChoices(this.species));
  }

  /** The choice drawn now, or null. */
  get choice() {
    return this.id ? (this.all().find((choice) => choice.id === this.id) ?? null) : null;
  }

  /**
   * Choose a model by its id, or the run's own shapes (null). A model that is not known, or draws no body of a run
   * shown, is not drawn, and `refusal` says why; one that draws some bodies and not others draws those, and `refusal`
   * says which others are drawn with their own recorded shapes, and why. Asked before the runs are read, it is taken up
   * once they are (`settle`). Returns whether anything changed.
   */
  choose(id, ready = Boolean(this.view.built)) {
    if (!ready) {
      this.wanted = id;
      return false;
    }
    const before = this.id, said = this.refusal, threadsBefore = this.threads;
    this.refusal = null;
    // The model's word may say how its threads are drawn (`<model>;threads=rigid`, section 19.7): taken up, and the rest is the model's id.
    if (typeof id === "string" && id.includes(";")) {
      const [named, ...words] = id.split(";"), asked = words.map((word) => word.split("=")).find(([key]) => key === "threads")?.[1];
      id = named || null;
      if (asked) this.setThreads(asked);
    }
    if (id === SHAPES) id = null;
    this.declined = !id;
    if (!id) this.id = null;
    else {
      const choice = this.all().find((item) => item.id === id);
      const why = !choice ? `this viewer has no model “${id}” for the species it shows` : this.misfit(choice);
      if (why) this.refusal = `This run cannot be drawn with the model${choice ? ` of ${choice.label}` : ""}: ${why}. It is drawn with its own recorded shapes.`;
      this.id = why ? null : id;
      if (!why) this.refusal = this.partly(choice);
    }
    // Drawn with the runs' own shapes, where the package names a model the opening could not draw it by: the card says why.
    if (!this.id && !this.refusal) this.refusal = this.opening().why;
    if (this.id !== before) this.forget();
    this.keepInMiddle();
    return this.id !== before || this.refusal !== said || this.threads !== threadsBefore;
  }

  /**
   * How a package whose runs name their bodies' model opens (BODY_MODELS.md: the model is what is shown, the declared
   * shapes a press away): { id, why }. Drawn by the model (`id`, the choice) where every entry gives one kind this viewer
   * has a model of and one organism (`taxon`) it holds a species file for, and the model fits; else with the declared
   * shapes, and `why` says why in words. Both null for runs that name no model.
   */
  opening() {
    const declared = this.view.arms.flatMap((arm) => this.bindingsOf(arm.run).bodies ?? []).filter((binding) => binding.declared);
    if (!declared.length) return { id: null, why: null };
    const kinds = [...new Set(declared.map((binding) => binding.kind))], taxa = [...new Set(declared.map((binding) => binding.taxon))];
    const choice = kinds.length === 1 && taxa.length === 1 ? this.all().find((item) => item.model.kind === kinds[0] && item.taxon !== null && item.taxon === taxa[0]) : null;
    const misfit = choice ? this.misfit(choice) : null;
    if (choice && !misfit) return { id: choice.id, why: null };
    const named = `The run names a model of the kind “${kinds.join("”, “")}” for its bodies`;
    const because = kinds.some((kind) => !modelOfKind(kind)) ? "of which this viewer has no model" : taxa.includes(null) ? "and no organism whose sizes the picture could take" : !choice ? `and an organism (taxon ${taxa.join(", ")}) this viewer holds no file for` : `which does not fit it: ${misfit}`;
    return { id: null, why: `${named}, ${because}: it opens with its own recorded shapes. “Drawn as” offers the model.` };
  }

  /**
   * What the page's address carries of the choice: the model's id (with `;threads=rigid` where the visitor asked for the
   * threads rigid, section 19.7), the word for the runs' own shapes where the package would open drawn by its model, or null.
   */
  address() {
    return this.id ? (this.threads === "rigid" ? `${this.id};threads=rigid` : this.id) : this.declined && this.opening().id ? SHAPES : null;
  }

  /**
   * What the card says of the threads while a model is drawn (section 19.7): { given, mode, why }: whether the species'
   * file gives the flagellum's forms (`given`: the choice is offered), the mode drawn, and, where they are rigid, why.
   */
  threadsOf() {
    const choice = this.choice;
    if (!choice) return null;
    const given = Boolean(choice.params?.flagellum?.forms?.length);
    return { given, mode: given ? this.threads : "rigid", why: given ? (this.threads === "rigid" ? "the visitor asked for them rigid" : null) : `the species' file of ${choice.params.species.label} gives no forms for its flagella` };
  }

  /** Which bodies a choice drawn does not draw, and why, in words; null where it draws every one. */
  partly(choice) {
    const unfit = this.view.arms.flatMap((arm) => this.fitOf(arm.run, choice).unfit.map((item) => ({ ...item, arm })));
    if (!unfit.length) return null;
    const named = unfit.slice(0, 3).map((item) => `${this.view.arms.length > 1 ? `${item.arm.label}, ` : ""}${item.label}: ${item.why}`);
    return `${unfit.length === 1 ? "One body is" : `${unfit.length} bodies are`} drawn with ${unfit.length === 1 ? "its" : "their"} own recorded shapes, not the model: ${named.join("; ")}${unfit.length > 3 ? `; and ${unfit.length - 3} more` : ""}.`;
  }

  /** The runs shown are read (or others are shown): a model asked for meanwhile is taken up, and one that no longer fits is let go. */
  settle() {
    let wanted = this.wanted ?? this.id;
    // The first time runs are shown, with nothing asked for by the address or the visitor, the package opens as its
    // entries name (opening); never over a choice.
    const opening = !this.opened && !wanted && !this.declined;
    if (opening) wanted = this.opening().id ?? SHAPES;
    this.opened = true;
    this.wanted = null;
    for (const run of [...this.scenes.keys()]) if (!this.view.arms.some((arm) => arm.run === run)) this.drop(run);
    if (wanted && wanted !== this.id) this.id = null;
    if (wanted) {
      this.choose(wanted, true);
      if (opening) this.declined = false; // what the package opens with is no visitor's choice
    }
  }

  /**
   * A model is to scale, and small on a path many times its length: when one is chosen for runs of one body each and
   * no part is kept in the middle, the body is; when the model is let go, a part kept so by this is let go too. Where a
   * run has many bodies, none is kept in the middle for the visitor: the picture stays fitted to them all. A visitor's
   * own choice stays.
   */
  keepInMiddle() {
    const view = this.view, choice = this.choice;
    const fits = choice && view.arms.length ? this.fitOf(view.arms[0].run, choice).fit : [];
    const body = fits.length === 1 ? fits[0].body.entity : null;
    if (body && !view.follow) view.follow = this.followed = body;
    else if (!body && this.followed) {
      if (view.follow === this.followed) view.follow = null;
      this.followed = null;
    }
    if (view.follow !== this.followed) this.followed = null;
  }

  /** An arm's BodyScene for the model drawn, made the first time it is asked for; null where the run's own shapes are drawn. */
  of(arm) {
    const choice = this.choice;
    if (!choice) return null;
    if (!this.scenes.has(arm.run)) {
      const fit = this.fitOf(arm.run, choice).fit;
      if (!fit.length) return null;
      const stage = this.view.stage, scene = new BodyScene(arm.run, choice, fit, { numbers: stage?.numbers ?? null, dark: Boolean(stage?.palette?.dark), threads: this.threads });
      scene.setPalette(stage?.palette ?? {});
      if (stage?.afterRender) scene.later = (owing) => this.owe(owing);
      this.scenes.set(arm.run, scene);
      this.readMachine(scene);
      this.readMotors(scene);
    }
    return this.scenes.get(arm.run);
  }

  drop(run) {
    const scene = this.scenes.get(run);
    if (!scene) return;
    this.owed.delete(scene);
    const waiting = this.reading.get(scene);
    if (waiting) this.view.stage?.afterRender?.delete(waiting);
    this.reading.delete(scene);
    const motors = this.motorsWaiting.get(scene);
    if (motors) this.view.stage?.afterRender?.delete(motors);
    this.motorsWaiting.delete(scene);
    scene.dispose();
    this.scenes.delete(run);
  }

  forget() {
    for (const run of [...this.scenes.keys()]) this.drop(run);
  }

  setPalette(palette) {
    for (const scene of this.scenes.values()) scene.setPalette(palette ?? {});
  }

  /**
   * The picture's units for one of the run's length units: `whole`, fitted to everything the runs' shapes pass
   * through, or, while a model is drawn and a part it draws is kept in the middle, fitted to the model, which then
   * reaches `radius` from the middle of its arm.
   */
  scaleFor(whole, radius) {
    const view = this.view;
    if (!this.id || !view.follow) return whole;
    const reach = Math.max(0, ...view.arms.map((arm) => (this.of(arm)?.binds(view.follow) ? this.of(arm).model.reach : 0)));
    return reach > 0 ? Math.max(whole, radius / reach) : whole;
  }

  /** How near the camera may come, in the picture's units, or null where the view's own bound holds. */
  closest() {
    return this.id ? MODEL_CLOSEST : null;
  }

  /** Whether the runs shown are bound by the viewer's convention, a guess (they list no body_models). */
  get guessed() {
    return this.view.arms.some((arm) => this.bindingsOf(arm.run).guessed);
  }

  /**
   * What the picture says of a model drawn, for as long as it is: that it is an illustration and whose model, over the
   * picture (rule 11). It stands over `below`, the words that the numbers are invented, on however many lines those are.
   */
  names(labels, anchor, below = null) {
    const choice = this.choice;
    if (!choice) return null;
    const many = this.view.arms.some((arm) => (this.of(arm)?.model.bodies ?? 0) > 1);
    const note = labels.add({ text: formWords(many, choice.params.species.label), anchor, priority: 975, kind: "note label-region label-model", lift: () => Math.max(34, 12 + (below?.height || 0)) });
    note.boost = 1000;
    return note;
  }

  /**
   * While a model is drawn the camera may come close, and words that stand at a point above the arms would leave the
   * screen with it. The picture's words (that the numbers are invented, that the model is an illustration) are then
   * held at one place of the screen: the top of the room the cards leave, at the distance of the picture's middle. Where
   * that room is narrow they take more lines, and are held as much lower as keeps the first of them under the bar, and
   * on a narrow window under the row of controls that stands below it.
   */
  pin(notes, stage) {
    if (!this.id || !stage?.camera) return;
    // Clear of the cards on the left too, where the view keeps no room of its own for them (the stage's `cardsLeft`).
    const right = Math.max(stage.insets?.right || 0, stage.edges?.right || 0), left = Math.max(stage.insets?.left || 0, stage.cardsLeft || 0), camera = stage.camera;
    const x = left + (stage.width - left - right) / 2, clear = clearAtHead(this.view?.labels, stage);
    const tall = Math.max(0, ...notes.map((note) => (note.height || 0) + (typeof note.lift === "function" ? note.lift(note) : note.lift || 0)));
    const y = Math.max(PINNED_AT + (stage.width < WRAPS_UNDER ? WRAPPED_LOWER : 0), clear + tall + 2);
    const at = (this.pinnedAt ??= new T.Vector3());
    // From where the camera stands now: the rig moves it before the lens's step, and its matrices are made only when the
    // frame is drawn, after. From those of the frame before, a move with no frame after it (a preset or the address placed
    // at once, a camera set by a script) left the words where that frame's camera would have put them (VIEWER_AND_PACKAGER.md,
    // section 19.12: mid-picture, over a swimmer, after the camera went 2.2 times farther off).
    camera.updateMatrixWorld();
    at.set((x / stage.width) * 2 - 1, 1 - (y / stage.height) * 2, 0.5).unproject(camera).sub(camera.position).normalize().multiplyScalar(stage.rig.distance).add(camera.position);
    for (const note of notes) note.anchor.copy(at);
  }

  /** What a model says of itself, from the first arm whose run it draws (every arm's is the same model): null where none is drawn. */
  says() {
    const scene = this.id ? this.view.arms.map((arm) => this.of(arm)).find(Boolean) : null;
    return scene ? scene.model.says() : null;
  }

  /** What an entry of the run binds, in words: for a body's panel and its part's (BODY_MODELS.md, "What is proposed"). */
  boundWords(scene, binding, part = null) {
    if (!binding.declared) return `${GUESSED}: the one entity a recorded pose moves is the body, the parts hung from its frame by a phase are its flagella, ${part ? "the first quantity with categories that records the part is its state" : "its first capsule is the cell membrane"}, and any quantity recorded for it may tint its places.`;
    if (part) return `The run's entry “${binding.id}” binds this part: a ${part.role}, its frame “${part.frame}”, leaving along ${part.leaves < 0 ? "-" : "+"}axis, its foot ${part.schematic ? "placed by the model" : "on its mount"}${part.state ? `, its state the track “${part.state}”` : ""}.`;
    const places = [...binding.places].map(([track, named]) => `“${track}” at ${named.place} as ${named.display}${PLACE_DISPLAYS[named.display]?.built ? "" : " (a display this viewer does not draw yet)"}`);
    return `The run's entry “${binding.id}” names this body's model: the kind ${binding.kind}${binding.taxon !== null ? `, the organism of the taxon ${binding.taxon}` : ", no organism (the species is the viewer's choice under “Drawn as”)"}; its shape “${binding.body.capsule?.representation_id}”, standing for the ${binding.body.standsFor === "outer_surface" ? "outer surface" : "cell membrane"}; ${binding.turning.length} turning parts; ${places.length ? `and shows ${places.join(", ")}` : "and shows no quantity"}.`;
  }

  /**
   * What an entity's panel says where a model draws it: { drawn, plain, sections }, or null. `shapes` is what the
   * panel would have said the entity is drawn as.
   */
  wordsOf(arm, entity, shapes) {
    const scene = this.id ? this.of(arm) : null;
    if (!scene?.binds(entity)) return null;
    const model = scene.model, says = model.says(), p = scene.partIndex.get(entity) ?? -1, part = p >= 0 ? model.turning[p] : null;
    const binding = part ? scene.bindings[model.partBody[p]] : scene.bindings[scene.bodyIndex.get(entity)];
    // Where the model placed this part's foot itself, the part's panel says so.
    const foot = part ? (model.footSays?.(p) ?? null) : null;
    const link = (source) => ({ text: source.text, url: source.doi ? `https://doi.org/${source.doi}` : source.url });
    return {
      drawn: `The viewer's model of ${says.label}: an illustration of the form, not recorded by the run. The run's own shapes (${shapes}) are a press away, under “Drawn as” on the card.`,
      plain: `Its form is the viewer's model of ${says.label}, an illustration not recorded by the run; where it is and how it moves is the run's.`,
      sections: [
        {
          title: `The model drawn · ${ILLUSTRATION}`,
          count: false, // its items are no count of anything
          shown: 16,
          items: [
            { label: "What it is", lines: [says.form] },
            { label: "What the run records of it", lines: [!part ? says.moved : foot ? `This part's angle${part.state ? " and its state" : ""}: its thread turns as the part's own frame turns, by the amount recorded and no more. Where the thread stands is not the run's: see below.` : `This part's angle${part.state ? " and its state" : ""}: its thread stands in the part's own frame, which the recorded angle turns, by the amount recorded and no more.`] },
            { label: binding.declared ? "What the run's entry binds" : "How the viewer bound it", lines: [this.boundWords(scene, binding, part)] },
            ...(foot ? [{ label: "Where its foot stands", lines: [foot] }] : []),
            ...says.sizes.map(([label, text]) => ({ label, lines: [text] })),
            { label: "What the run does not record", lines: [`Each of these is the model's, an illustration: ${says.unrecorded.join(", ")}.`] },
            { label: "The picture's own choices", lines: says.choices },
            { label: "Sources of its sizes", lines: ["The species' file, as the Scope view reads it."], links: says.sources.map(link) },
          ],
        },
      ],
    };
  }

  /**
   * A part of the picture that no port binds, by its id (ownPartId): what the page shows where it is pressed, a panel
   * of its own that says it is the picture's own and names no part of the run's as what was pressed; or null. It has
   * the inspector's Picked's calls (spatial_inspector.js): `id`, `arm`, `run`, `label`, `place` and `describe`.
   */
  pictured(id) {
    const named = parseOwnId(id), arm = named ? this.view.arms.find((one) => one.run.id === named.runId) : null, scene = arm ? this.of(arm) : null;
    if (!scene?.binds(named.entity)) return null;
    const whose = arm.run.entities.get(named.entity)?.label ?? named.entity, said = scene.model.ownSays(named.what, named.entity, whose);
    if (!said) return null;
    const view = this.view, says = scene.model.says();
    // The parts of a machine that stand at a turning part's foot: a press away, that part's own card.
    const part = named.what === "motor" && scene.partIndex.has(named.entity) ? { id: entityId(arm.run.id, named.entity), label: whose } : null;
    return {
      id,
      arm,
      run: arm.run,
      label: `${said.label}, the picture's own`,
      place: () => ({ none: "it is the picture's own: the run records no place for it" }),
      describe: () => ({
        id,
        label: `${said.label}: the picture's own`,
        eyebrow: view.name,
        kind: "part",
        plain: "The picture's own, an illustration: nothing of it is recorded by the run.",
        facts: [
          ["Run", arm.label],
          ["Drawn as", `Part of the viewer's model of ${says.label}, drawn on ${whose}: an illustration, not recorded by the run.`],
          ["Bound by", "No port of the run: the run's entries bind the body and each turning part, and nothing of this."],
        ],
        sources: [],
        ...(part ? { opens: [{ title: "The turning part it stands at", items: [{ id: part.id, label: part.label }], count: null }] } : {}),
        sections: [{ title: `${said.label} · ${ILLUSTRATION}`, count: false, shown: 8, items: said.lines.map((line) => ({ label: "What it is", lines: [line] })) }],
      }),
    };
  }

  dispose() {
    this.forget();
    if (this.unseen) this.view.stage?.afterRender.delete(this.unseen);
    this.unseen = null;
    this.still();
  }
}

/** What the legend says of a level or of beads drawn (BodyScene.shareOf): what one stands for, and what is not drawn. */
function displayWords({ display, sign, past, unsigned }, colouring) {
  const scale = colouring.scale, unit = scale.unit ? ` ${scale.unit}` : "", label = `“${colouring.track.label}”`;
  if (display === "level") return `${label} fills each cell along its length to its value's share of the scale, in its colour; the envelope stays glass.${past ? ` ${past === 1 ? "One value lies" : `${past} values lie`} past the scale's ends: no level is drawn there.` : ""}`;
  if (unsigned) return `${label} is drawn with no beads: the run states no sign for it, and beads would show a direction it does not state.`;
  const most = Math.max(Math.abs(scale.low), Math.abs(scale.high));
  return `${label} is drawn as beads crossing the envelope at each motor: ${MOST_BEADS} at ${Number(most.toPrecision(3))}${unit} either way, fewer in proportion; a bead is a share of the scale, not a particle. They move out where the value is positive and in where it is negative: the picture's own way of showing the sign, not a direction the run records; what the sign means is the run's: “${sign}”.`;
}

/** How much of a recorded state's colour a thread takes over its own grey: a tone of the state, never a repaint (section 19.12). */
export const STATE_TONE = 0.5;

/** The key to a recorded state's tones on the threads: each step's colour toned over the threads' grey as paint draws it. */
export function stateKey(steps, ghost) {
  if (!steps) return null;
  return steps.map((step) => ({ ...step, colour: new T.Color(step.colour).lerp(ghost, 1 - STATE_TONE).getStyle() }));
}

/**
 * What the legend says of a model drawn: { items, notes, stays, scale }, or null where the runs' own shapes are drawn.
 * `scale` is the key to a recorded state's tones on the turning parts, for while no quantity is chosen to colour by.
 */
export function bodyLegend(view) {
  const bodies = view.bodies, says = bodies?.says?.();
  if (!says) return null;
  const scene = view.arms.map((arm) => bodies.of(arm)).find(Boolean), state = scene.stateTrack, steps = stateKey(scene.stateScale?.legend.steps ?? null, scene.ghost);
  const cited = says.sources.map((source) => source.short).filter(Boolean), many = scene.model.bodies > 1, guessed = bodies.guessed;
  // The legend has little room beside a card. `stays` is what stays in the legend's view under the model's key
  // (spatial_legend.js), with a colour chosen or without: that it is an illustration and whose; where the convention
  // bound the run, that it is a guess; where the run's mounts are schematic, that they are and where the model put the
  // feet; and that the run's own shapes are a press away. The other notes: what it is drawn as, what of it is the run's,
  // where the rest comes from, and where the rest is said in full: a part's panel says what the run's entry binds and
  // what the run does not record (BodyChoice.wordsOf), which the legend has no room for on a phone's window.
  const first = `${formWords(many, says.species)}.`, last = "The run's own recorded shapes are a press away: “Drawn as” on the card.";
  const guess = guessed ? `${GUESSED}.` : null, shown = scene.display ? [displayWords(scene.display, view.colouring)] : [];
  return {
    // Held at a wide column's foot where the room under the card's choices allows, after the keys whose words stand nowhere
    // else in view ("said": the picture's own words say it for as long as a model is drawn, section 9, "On the picture";
    // formWords): viewer.js, liftCards; VIEWER_AND_PACKAGER.md, section 20.14.
    items: [{ label: `The viewer's model of ${says.species}: an illustration of the form, not recorded by the run`, swatch: "sp-model", passive: true, held: "said" }],
    // A level or beads shown: what they stand for, and what is not drawn (these words stay in view with the colour's key).
    // The threads' forms and the bundle are said among the notes (section 19.6): the note at the legend's foot keeps to the marks.
    stays: [first, ...(guess ? [guess] : []), ...(says.mounts ? [says.mounts] : []), ...shown, last],
    notes: [
      first,
      ...(guess ? [guess] : []),
      says.form,
      `${says.moved} The ${many ? "rods'" : "rod's"} length and width are the run's too: its declared ${many ? "capsules" : "capsule"}. The rest is the model's: its other sizes are the species' file's, from ${cited.length} sources (${cited.slice(0, 2).join("; ")}${cited.length > 2 ? "; and others" : ""}), which a part's panel lists with the picture's own choices.`,
      // Where the run's mounts are schematic: that they are, and where the model put the feet (these words stay in view).
      ...(says.mounts ? [says.mounts] : []),
      ...shown,
      // The key to a state's tones has no room for words of its own: they stand here, for while it is shown.
      ...(state && steps ? [`Each thread takes the tone of its turning part's recorded state: the key gives each tone its word.`] : []),
      // The machine at each thread's foot: drawn from the viewer's own file of it, every size that file's, or why a drum stands there.
      ...(says.machine ? [says.machine] : []),
      // The threads: their forms and the bundle, the picture's own and following the run's turning; or why they are rigid.
      ...(says.threads ? [says.threads] : []),
      last,
    ],
    scale: state && steps ? { label: `${state.label}, on each thread`, unit: "", steps, said: `Each thread takes the tone of its turning part's recorded state. Origin: ${state.declared.origin.kind}${state.declared.origin.provider_ref ? ` (${state.declared.origin.provider_ref})` : ""}.` } : null,
  };
}
