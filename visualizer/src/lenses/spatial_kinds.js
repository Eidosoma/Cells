// The kinds of shape the spatial replay's view draws (src/lenses/spatial_scene.js; docs/spatial_replay_v2/
// SPECIFICATION.md, sections 7, 8.1, 8.2 and 13.3): one class for each, behind ShapeKind, held in KINDS by the `kind`
// a package gives its shape. Everything the scene asks of a shape is asked of its class:
//   reach()               how far it reaches from its own place, in the run's length unit (for fitting the picture)
//   spots(...)            where it reaches at a time: its place, or each of its recorded points
//   thickness(scale)      how thick it is drawn, in the picture's units (what its finish's rings are spaced by)
//   parts(add, context)   the instances of the unit forms it is drawn with (spatial_forms.js), each one item
//   drawing(context)      a drawing of its own, made anew at each time, where it is not drawn with instances: a curve's
//                         tube (CurveSweep), a surface's faces (spatial_surface.js, SurfaceDrawing)
//   read(...), locate(...) what it reads at a time beyond its frame and its place, and where it stands in the picture
//   placePart(...)        one instance of one of its parts at the time
//   pieces()              the round pieces its swept form is made of when its frame turns too fast to be followed
//   swept(...)            that swept form (spatial_swept.js): a body of revolution, or a mark's ring
//   covers(track, run)    whether a quantity colours it
//   mark, inside          whether it is a point of the run with no size of its own, and whether its form has an inside
//
// Where the next kind goes: one class here, extending ShapeKind (or the kind it shares the most with), one line in
// KINDS, a unit form in spatial_forms.js where it needs a new one, and its words in the legend. A kind that is not in
// KINDS is refused by name. Nothing here reads a run but through the reader's own calls, and placing makes no object.

import * as T from "../three.js";
import { apply } from "../spatial/math.js";
import { HEAD_BACK, NOSE, TubeSweep, levelFor, toPicture } from "./spatial_forms.js";
import { finishMaterial, ringSpacing } from "./spatial_finish.js";
import { SurfaceDrawing } from "./spatial_surface.js";
import { SweptBody, SweptMark } from "./spatial_swept.js";

const UP = new T.Vector3(0, 1, 0); // a unit form's own axis
/** A marker's radius in the picture where the scene is given no view of a screen. */
export const MARKER_SIZE = 0.16;
/**
 * A marker's radius on the screen, in pixels: a point has no size in the run, and is drawn at the view's own size. A
 * mark on a part that has a shape of its own is drawn no wider than that shape is thick on the screen, so that it never
 * outweighs what it marks (a thin shaft on a narrow window, a filament seen from far off), and never under MARK_FLOOR,
 * so that it can still be seen.
 */
export const MARKER_PIXELS = 6;
export const MARK_FLOOR = 2;
/** A mark's radius on the screen, in pixels, where the part it marks is `thick` pixels in radius there (null: it has no other shape). */
export const markPixels = (thick) => Math.max(MARK_FLOOR, Math.min(MARKER_PIXELS, thick ?? Infinity));
const LINE = 0.045; // a polyline's thickness in the picture: a line has no width in the run
const TICK = 3; // a material frame's tick, in the tube's radii: it points along the frame's own +y
const AXIS = 0.025; // the thickness of frame axes, in their length

/** A point `k` along `d` from `p`. */
const plus = (p, d, k) => [p[0] + d[0] * k, p[1] + d[1] * k, p[2] + d[2] * k];

/**
 * What every kind of shape shares, and what a kind with nothing of its own to say gives: a shape of one place, drawn
 * there with the instances its kind adds, that a quantity of its entity colours. `shape` is the package's declaration.
 */
export class ShapeKind {
  constructor(shape) {
    this.shape = shape;
  }

  /** Whether it is a point of the run with no size of its own, drawn as a bead of the screen's size in the mark's finish. */
  get mark() {
    return false;
  }

  /** Whether its form has an inside: it is closed, and only its outside is drawn; a mark on it is no wider than it is thick. */
  get inside() {
    return true;
  }

  /** How far it reaches from its own place, in the run's length unit: for fitting the picture. */
  reach() {
    return 0;
  }

  /**
   * Where it reaches at a time, its frame and its place there given: x, y, z in the world and how far it reaches from
   * there, four numbers for each spot, pushed onto `out`.
   */
  spots(run, frame, anchor, time, out) {
    const at = apply(frame, anchor);
    out.push(at[0], at[1], at[2], this.reach());
  }

  /** How thick it is drawn, in the picture's units at `scale`: what its finish's rings are spaced by. */
  thickness(scale) {
    return (this.shape.radius ?? 0) * scale;
  }

  /**
   * Its parts: each instance of a unit form it is drawn with, added by `add(unit, finish, item, reach in the picture)`;
   * `context` is { finish, scale, run, thinnest } (thinnest: each entity's thinnest shape that is not a mark, by id).
   */
  parts() {}

  /** A drawing of its own, made anew at each time (a curve's tube), or null: it is drawn with its instances alone. */
  drawing() {
    return null;
  }

  /**
   * What it reads at a time beyond its frame and its place, into the scene's slots for shape `i`; false where that has
   * no state at the time, and the shape is not drawn.
   */
  read(scene, i) {
    scene.headingAt[i] = undefined;
    scene.curveAt[i] = undefined;
    return true;
  }

  /** Where it stands in the picture at the time, into `scene.at[i]`; false where it has nowhere to stand. */
  locate(scene, i, frame, origin) {
    const anchor = scene.anchorAt[i];
    toPicture(frame, anchor[0], anchor[1], anchor[2], origin, scene.scale, scene.at[i]);
    return true;
  }

  /** One instance of one of its parts at the time, written into `scene.matrix`; false where it is not drawn. */
  placePart() {
    return false;
  }

  /** The round pieces it is made of in its frame, each { a, b, radius } (a segment and its radius), or null where it has none. */
  pieces() {
    return null;
  }

  /**
   * What it is drawn as where its frame turns too far in one drawn frame to be followed: the body of revolution its
   * round pieces fill, in its own finish (spatial_swept.js), or null where it has none, or each of them already lies on
   * the turn's axis.
   */
  swept(scene, i, attachment) {
    const finish = scene.finishHere(i), clear = finishMaterial(finish, { numbers: scene.numbers, vertexColours: true, dark: scene.dark });
    Object.assign(clear, { transparent: true, depthWrite: false });
    clear.userData.noContact = true;
    const body = SweptBody.of(this.shape, i, attachment, scene.scale, { pieces: this.pieces(), solid: scene.material(finish, true), clear, spacing: ringSpacing(this.thickness(scene.scale)) });
    if (!body) return void clear.dispose();
    return body;
  }

  /** Whether a quantity (the reader's track, of the run `run`) colours it: a quantity of its entity. */
  covers(track) {
    return track.axis === "entity" && track.entities.includes(this.shape.entity_id);
  }

  /**
   * Stand one of its parts along its axis: `scene.turn` and `scene.along` are the part's turn and the shape's axis in
   * the picture, and `scene.size` its size; its own origin is `offset` along the axis from `centre`, in the run's unit.
   */
  standAlong(scene, item, centre, offset) {
    const { position, turn } = scene;
    if (item.end === -1) turn.multiply(scene.flip); // the half that faces back along the axis
    position.copy(scene.along).multiplyScalar(offset * scene.scale).add(centre);
    scene.matrix.compose(position, turn, scene.size);
    return true;
  }
}

/** A sphere: one ball. */
class SphereKind extends ShapeKind {
  reach() {
    return this.shape.radius;
  }

  parts(add, { finish, scale }) {
    add("sphere", finish, { shape: this.shape, part: "ball", axial: 0, way: 1 }, (this.shape.radius ?? 0) * scale);
  }

  placePart(scene, item, time, side, origin, q) {
    scene.size.setScalar(this.shape.radius * scene.scale);
    scene.matrix.compose(scene.at[item.si], scene.turn.set(q[0], q[1], q[2], q[3]), scene.size);
    return true;
  }

  pieces() {
    const c = this.shape.position ?? [0, 0, 0];
    return [{ a: c, b: c, radius: this.shape.radius }];
  }
}

/** A marker: a point, which has no size in the run, drawn as a bead of the screen's size. */
class MarkerKind extends ShapeKind {
  get mark() {
    return true;
  }

  parts(add, { thinnest }) {
    add("sphere", "mark", { shape: this.shape, part: "marker", axial: 0, way: 1, at: new T.Vector3(), fade: 1, thick: thinnest.get(this.shape.entity_id) ?? null }, 0);
  }

  placePart(scene, item) {
    const fade = scene.sharp.get(this.shape.frame_id) ?? 1;
    item.fade = fade;
    if (fade <= 0.001) return false;
    item.at.copy(scene.at[item.si]);
    scene.size.setScalar(scene.markerSize(item.at, item.thick) * (0.6 + 0.4 * fade));
    scene.matrix.compose(item.at, scene.turn.identity(), scene.size);
    return true;
  }

  /** A mark's swept form: the ring about the turn's axis through where it goes, or null where it is on the axis. */
  swept(scene, i, attachment) {
    return SweptMark.of(this.shape, i, attachment, scene.scale, MARKER_SIZE * 0.45);
  }
}

/** A shape along an axis of its own: its turn from a unit form's +y onto that axis, and the axis in the picture, worked out once at each time. */
class AxialKind extends ShapeKind {
  /** The shape's axis in its frame at the time. */
  axisIn(scene, i, along) {
    const axis = this.shape.axis;
    if (axis) along.set(axis[0], axis[1], axis[2]);
    else along.set(0, 1, 0);
  }

  locate(scene, i, frame, origin) {
    super.locate(scene, i, frame, origin);
    const q = frame.orientation, along = scene.along;
    this.axisIn(scene, i, along);
    scene.turnAt[i].set(q[0], q[1], q[2], q[3]).multiply(scene.align.setFromUnitVectors(UP, along));
    scene.axisAt[i].copy(UP).applyQuaternion(scene.turnAt[i]);
    return true;
  }
}

/** A capsule: a cylinder with a hemisphere at each end, their rims meeting vertex on vertex, so that it is one smooth form. */
class CapsuleKind extends AxialKind {
  reach() {
    return this.shape.length / 2 + this.shape.radius;
  }

  parts(add, { finish, scale }) {
    const shape = this.shape, r = (shape.radius ?? 0) * scale, half = ((shape.length ?? 0) / 2) * scale;
    add("cylinder", finish, { shape, part: "shaft", axial: 0, way: 1 }, r);
    add("hemisphere", finish, { shape, part: "cap", end: 1, axial: half, way: 1 }, r);
    add("hemisphere", finish, { shape, part: "cap", end: -1, axial: -half, way: -1 }, r);
  }

  placePart(scene, item) {
    const shape = this.shape, scale = scene.scale, r = shape.radius ?? 0;
    scene.turn.copy(scene.turnAt[item.si]);
    scene.along.copy(scene.axisAt[item.si]);
    let offset = 0;
    if (item.part === "shaft") scene.size.set(r * scale, shape.length * scale, r * scale);
    else {
      offset = item.end * ((shape.length ?? 0) / 2); // a cap at each end
      scene.size.setScalar(r * scale);
    }
    return this.standAlong(scene, item, scene.at[item.si], offset);
  }

  pieces() {
    const c = this.shape.position ?? [0, 0, 0], axis = this.shape.axis, length = this.shape.length;
    return [{ a: plus(c, axis, -length / 2), b: plus(c, axis, length / 2), radius: this.shape.radius }];
  }
}

/**
 * A heading: an arrow of revolution (a rounded tail, a rod, a cone for its head) along its recorded direction, the same
 * all the way round its own line: a run that records where a thing points and not how it is turned about that line
 * gets no mark that could seem to show a turn (section 7.3). Its form in its frame is recorded at each time, so it has
 * no swept form.
 */
class HeadingKind extends AxialKind {
  reach() {
    return this.shape.length / 2 + this.shape.radius * NOSE;
  }

  parts(add, { finish, scale }) {
    const shape = this.shape, r = (shape.radius ?? 0) * scale, half = ((shape.length ?? 0) / 2) * scale;
    add("cylinder", finish, { shape, part: "rod", axial: (-HEAD_BACK * r) / 2, way: 1 }, r);
    add("hemisphere", finish, { shape, part: "tail", end: -1, axial: -half, way: -1 }, r);
    add("head", finish, { shape, part: "head", end: 1, axial: half, way: 1 }, r * NOSE);
  }

  read(scene, i, time, side) {
    scene.headingAt[i] = scene.run.vector(this.shape.direction_track_id, time, side, scene.asked[i]).value ?? null;
    scene.curveAt[i] = undefined;
    return scene.headingAt[i] !== null;
  }

  axisIn(scene, i, along) {
    const heading = scene.headingAt[i];
    along.set(heading[0], heading[1], heading[2]);
  }

  placePart(scene, item) {
    const shape = this.shape, scale = scene.scale, r = shape.radius ?? 0, half = (shape.length ?? 0) / 2;
    scene.turn.copy(scene.turnAt[item.si]);
    scene.along.copy(scene.axisAt[item.si]);
    let offset;
    if (item.part === "rod") {
      // From the tail to the head's back.
      const length = shape.length - HEAD_BACK * r;
      if (!(length > 0)) return false;
      offset = -half + length / 2;
      scene.size.set(r * scale, length * scale, r * scale);
    } else {
      // Its tail behind and its head ahead, the head's back where its rod stops.
      offset = item.end * half;
      scene.size.setScalar(r * scale);
    }
    return this.standAlong(scene, item, scene.at[item.si], offset);
  }
}

/** A frame's axes: three thin arrows along the frame's own x, y and z. */
class AxesKind extends ShapeKind {
  reach() {
    return this.shape.length;
  }

  thickness(scale) {
    return this.shape.length * scale * AXIS;
  }

  parts(add, { finish, scale }) {
    const thick = this.thickness(scale);
    for (const axis of [0, 1, 2]) {
      add("cylinder", finish, { shape: this.shape, part: "axis", axis, axial: 0, way: 1 }, thick);
      add("head", finish, { shape: this.shape, part: "axis-head", axis, axial: 0, way: 1 }, thick * NOSE);
    }
  }

  placePart(scene, item, time, side, origin, q) {
    const shape = this.shape, scale = scene.scale, { turn, along, size } = scene;
    along.set(item.axis === 0 ? 1 : 0, item.axis === 1 ? 1 : 0, item.axis === 2 ? 1 : 0);
    turn.set(q[0], q[1], q[2], q[3]).multiply(scene.align.setFromUnitVectors(UP, along));
    along.applyQuaternion(scene.align.set(q[0], q[1], q[2], q[3]));
    const thick = shape.length * AXIS;
    let offset;
    if (item.part === "axis") {
      // From the shape's place to its length: its rod up to its head's back, and its head, whose tip is at the length.
      const length = shape.length - (HEAD_BACK + NOSE) * thick;
      offset = length / 2;
      size.set(thick * scale, length * scale, thick * scale);
    } else {
      offset = shape.length - NOSE * thick;
      size.setScalar(thick * scale);
    }
    return this.standAlong(scene, item, scene.at[item.si], offset);
  }

  pieces() {
    // Each arrow: its rod, as thick as it is drawn, and its head, as wide as its back, out to its tip.
    const c = this.shape.position ?? [0, 0, 0], length = this.shape.length;
    const thick = length * AXIS, head = NOSE * length * AXIS, back = (HEAD_BACK + NOSE) * length * AXIS;
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]].flatMap((e) => [{ a: c, b: plus(c, e, length - back), radius: thick }, { a: plus(c, e, length - back), b: plus(c, e, length - head), radius: head }]);
  }
}

/** The track of material frames recorded for a curve track, or null: its frames are drawn as ticks on the curve's tube. */
function framesOf(run, curveTrackId) {
  return [...run.tracks.values()].find((track) => track.kind === "material_frames" && track.curve === curveTrackId)?.id ?? null;
}

/** The most points a curve shape ever has: the largest of its domain's topology epochs. */
function mostPoints(run, shape) {
  const track = run.tracks.get(shape.curve_track_id);
  const domain = (run.view.domains ?? []).find((item) => item.domain_id === track?.declared.domain_id);
  return Math.max(0, ...(domain?.epochs ?? []).map((epoch) => epoch.point_count));
}

/**
 * A curve: one continuous swept tube through its recorded points (section 8.2), a CurveSweep made anew at each time. A
 * polyline is the same, thinner: a line has no width in the run. Where the curve's material frames are recorded, a
 * tube carries a tick at each point: how its material is turned there.
 */
class CurveKind extends ShapeKind {
  spots(run, frame, anchor, time, out) {
    // As far as each of its recorded points, with its tube's radius.
    for (const point of run.curve(this.shape.curve_track_id, time).points ?? []) {
      if (!point) continue;
      const at = apply(frame, point);
      out.push(at[0], at[1], at[2], this.shape.radius ?? 0);
    }
  }

  thickness(scale) {
    return this.shape.kind === "tube" ? this.shape.radius * scale : LINE;
  }

  parts(add, { scale, run }) {
    const frames = this.shape.kind === "tube" ? framesOf(run, this.shape.curve_track_id) : null;
    if (frames) for (let k = 0, most = mostPoints(run, this.shape); k < most; k += 1) add("cylinder", "mark", { shape: this.shape, part: "tick", k, frames, axial: 0, way: 1 }, this.thickness(scale) * 0.3);
  }

  drawing(i, { finish, scale, run }) {
    return new CurveSweep(this.shape, i, mostPoints(run, this.shape), this.thickness(scale), finish);
  }

  read(scene, i, time, side) {
    const curve = scene.run.curve(this.shape.curve_track_id, time, side);
    scene.headingAt[i] = undefined;
    scene.curveAt[i] = curve.points ?? null;
    scene.curveIds[i] = curve.ids ?? null;
    return scene.curveAt[i] !== null;
  }

  /** It stands, for the picture's words of where it is, on its first point that is there. */
  locate(scene, i, frame, origin) {
    const first = scene.curveAt[i].find(Boolean);
    if (!first) return false;
    toPicture(frame, first[0], first[1], first[2], origin, scene.scale, scene.at[i]);
    return true;
  }

  /** A material frame's tick: from its point along the frame's own +y, turned as the recorded frame is. */
  placePart(scene, item, time, side, origin, q) {
    const shape = this.shape, scale = scene.scale, curve = scene.curveAt[item.si], a = curve?.[item.k];
    if (!a) return false;
    let frames = scene.ticks.get(item.frames);
    if (frames === undefined) scene.ticks.set(item.frames, (frames = scene.run.materialFrames(item.frames, time, side).orientations ?? null));
    const turned = frames?.[item.k];
    if (!turned) return false;
    // The frame's +y, turned by the point's own frame (q v q* for v = +y): the tick's direction in the curve's frame.
    const x = turned[0], y = turned[1], z = turned[2], w = turned[3];
    const ux = 2 * (x * y - w * z), uy = 1 - 2 * (x * x + z * z), uz = 2 * (y * z + w * x);
    const reachOf = shape.radius * TICK;
    toPicture(scene.frameAt[item.si], a[0] + (ux * reachOf) / 2, a[1] + (uy * reachOf) / 2, a[2] + (uz * reachOf) / 2, origin, scale, scene.position);
    scene.turn.set(q[0], q[1], q[2], q[3]).multiply(scene.align.setFromUnitVectors(UP, scene.along.set(ux, uy, uz).normalize()));
    scene.size.set(shape.radius * scale * 0.3, reachOf * scale, shape.radius * scale * 0.3);
    scene.matrix.compose(scene.position, scene.turn, scene.size);
    return true;
  }

  /** A quantity on its points, or one of its entity. */
  covers(track, run) {
    return track.onPoints ? track.curve === this.shape.curve_track_id : super.covers(track, run);
  }
}

/**
 * A curve's tube at each time: through the recorded points of the epoch the time lies in, in the picture, rebuilt into
 * buffers made once (spatial_forms.js, TubeSweep). Nothing is drawn to a point that is missing, the points of one
 * topology epoch are never joined to those of another (the reader gives one epoch's at a time), and no spline is laid
 * through them. A press on it chooses the point whose rings it falls on, by the point's own id (section 13.5).
 */
export class CurveSweep {
  constructor(shape, index, most, radius, finish) {
    this.shape = shape;
    this.index = index; // the shape's place in its scene's list
    this.most = most;
    this.radius = radius;
    this.finish = finish;
    this.points = new Float64Array(Math.max(1, most) * 3);
    this.valid = new Uint8Array(Math.max(1, most));
    this.colours = new Float32Array(Math.max(1, most) * 3);
    this.blank = new Uint8Array(Math.max(1, most));
    this.count = 0;
    this.tube = null;
    this.mesh = null;
  }

  /** Its tube and its mesh, in the scene's material for its finish, once the scene's instanced forms are made. */
  make(scene) {
    this.tube = new TubeSweep(this.most, 1, ringSpacing(this.radius));
    this.mesh = new T.Mesh(this.tube.geometry, scene.material(this.finish, true));
    this.mesh.castShadow = this.mesh.receiveShadow = this.finish !== "faded";
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
    this.mesh.userData.pick = (hit) => this.pointOf(scene, hit) ?? scene.idOf(this.shape);
    return this.mesh;
  }

  /**
   * The point of the curve a press on its tube falls on: each ring of the tube stands on one point (a link's half beside
   * it, its joint, its cap), and the face pressed lies between a ring and the next, whose first is `face.a`'s.
   */
  pointOf(scene, hit) {
    const tube = this.tube; // read as it is now: a change of tessellation makes it anew
    if (!hit?.face) return null;
    return scene.pointAt(this.index, tube.ringPoint[Math.floor(hit.face.a / tube.round)], this.shape);
  }

  /** Its tone where nothing colours it by value: every point's. */
  tint(tone) {
    for (let k = 0; k < this.colours.length; k += 3) tone.toArray(this.colours, k);
  }

  /** The page's theme: its finish's material is the scene's, which the scene tells. */
  setTheme() {}

  /** Its tessellation for a screen on which one of the picture's units is `pixels` wide; whether it changed. */
  setView(pixels) {
    const level = levelFor(this.radius * pixels);
    if (level === this.tube.level) return false;
    // A tube drawn finer or coarser: its buffers made again for the new tessellation, and written at once.
    this.tube.dispose();
    this.tube = new TubeSweep(this.most, level, ringSpacing(this.radius));
    this.mesh.geometry = this.tube.geometry;
    if (this.count) this.tube.update(this.points, this.valid, this.count, this.radius, this.colours, this.blank);
    return true;
  }

  /**
   * Colour it by the quantity that colours the scene at the time: a quantity on the curve's points gives each point its
   * own value, one of the curve's entity the whole tube one. A point with no value is drawn in the look of no value.
   */
  paint(scene, time, side) {
    const { run, rgb } = scene, { trackId, scale } = scene.colouring, i = this.index;
    const along = scene.colouring.along, values = along ? (run.along(trackId, time, side).values ?? null) : null, own = along ? null : run.sample(trackId, time, side, scene.asked[i]).value;
    const count = Math.min(scene.curveAt[i].length, this.most), colour = scene.colour;
    for (let p = 0; p < count; p += 1) {
      const value = along ? (values ? values[p] : null) : own;
      const ok = value !== null && value !== undefined && scale.at(value, rgb) !== null;
      this.blank[p] = ok ? 0 : 1;
      if (!ok) continue;
      colour.setRGB(rgb[0], rgb[1], rgb[2], T.SRGBColorSpace);
      this.colours[p * 3] = colour.r;
      this.colours[p * 3 + 1] = colour.g;
      this.colours[p * 3 + 2] = colour.b;
    }
  }

  /** Its tube at the time: through the recorded points of the epoch the time lies in, in the picture. */
  place(scene, origin) {
    const i = this.index, curve = scene.shown[i] ? scene.curveAt[i] : null;
    if (!curve) {
      this.count = 0;
      this.mesh.visible = false;
      return;
    }
    const frame = scene.frameAt[i], count = Math.min(curve.length, this.most);
    for (let k = 0; k < count; k += 1) {
      const point = curve[k];
      this.valid[k] = point ? 1 : 0; // a point this epoch has not, or one that is missing: nothing is drawn to it
      if (!point) continue;
      toPicture(frame, point[0], point[1], point[2], origin, scene.scale, scene.position);
      this.points[k * 3] = scene.position.x;
      this.points[k * 3 + 1] = scene.position.y;
      this.points[k * 3 + 2] = scene.position.z;
    }
    this.count = count;
    this.mesh.visible = this.tube.update(this.points, this.valid, count, this.radius, this.colours, this.blank) > 0;
  }

  dispose() {
    this.tube.dispose();
  }
}

/**
 * A surface (sheet_geometry@1): the polygons of its domain, flat between their recorded vertices, in the epoch the time
 * lies in (docs/spatial_replay_v2/SURFACES.md), drawn as a SurfaceDrawing (spatial_surface.js). It has no inside, and
 * both of its sides are drawn. It reaches as far as each of its vertices given. Turned fast, it is drawn as it is: it has
 * no round pieces to sweep out. A quantity on its faces or its vertices colours it, and so does one of its entity or of
 * the entities its faces are, as the cells of a sheet are.
 */
class SurfaceKind extends ShapeKind {
  get inside() {
    return false;
  }

  spots(run, frame, anchor, time, out) {
    const found = run.surface(this.shape.domain_id, time), at = this.at ?? (this.at = new T.Vector3());
    if (!found.vertices) return;
    const { vertices, valid } = found;
    for (let k = 0; k < found.vertexCount; k += 1) {
      if (valid && !valid[k]) continue; // a vertex not given at the time: the faces round it are not drawn
      toPicture(frame, vertices[k * 3], vertices[k * 3 + 1], vertices[k * 3 + 2], ORIGIN, 1, at);
      out.push(at.x, at.y, at.z, 0);
    }
  }

  drawing(i, context) {
    return new SurfaceDrawing(this.shape, i, context);
  }

  read(scene, i, time, side) {
    scene.headingAt[i] = undefined;
    scene.curveAt[i] = undefined;
    return scene.drawingOf[i].read(scene, time, side);
  }

  swept() {
    return null;
  }

  /** The entities its faces are, in any epoch: none for a body's surface. Read once from the run's declaration. */
  faceEntities(run) {
    if (!this.faces) {
      const domain = (run.view?.domains ?? []).find((item) => item.domain_id === this.shape.domain_id);
      this.faces = new Set((domain?.epochs ?? []).flatMap((epoch) => epoch.face_entity_ids ?? []));
    }
    return this.faces;
  }

  covers(track, run) {
    if (track.axis === "face" || track.axis === "vertex") return track.domain?.id === this.shape.domain_id;
    if (track.axis !== "entity") return false;
    const faces = this.faceEntities(run);
    return track.entities.includes(this.shape.entity_id) || track.entities.some((id) => faces.has(id));
  }
}

const ORIGIN = Object.freeze([0, 0, 0]);

/** The kinds of shape the view draws, by the `kind` a package gives: a later kind is one class above and one entry here. */
export const KINDS = Object.freeze({ sphere: SphereKind, marker: MarkerKind, capsule: CapsuleKind, heading_glyph: HeadingKind, axes: AxesKind, polyline: CurveKind, tube: CurveKind, surface: SurfaceKind });

const KNOWN = new WeakMap(); // each shape's kind, made once
/** A shape's kind: the instance of its class, made once for each shape. Throws, naming it, for a kind the view does not draw. */
export function kindOf(shape) {
  let kind = KNOWN.get(shape);
  if (!kind) {
    const Kind = Object.hasOwn(KINDS, shape.kind) ? KINDS[shape.kind] : null;
    if (!Kind) throw new Error(`This viewer does not draw a shape of the kind ${JSON.stringify(shape.kind)} yet.`);
    KNOWN.set(shape, (kind = new Kind(shape)));
  }
  return kind;
}

/** The first shape of these runs whose kind the view does not draw, with its run, or null. */
export function undrawnShape(runs) {
  for (const run of runs) for (const shape of run.shapes.values()) if (!Object.hasOwn(KINDS, shape.kind)) return { run, shape };
  return null;
}
