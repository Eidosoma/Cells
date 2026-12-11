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
//   colours(track, run)   whether a quantity colours anything it draws: itself, or a sheet's junctions on its edges
//   firstReads(run)       the times the view reads before it fits its picture (a slab's depth)
//   mark, inside          whether it is a point of the run with no size of its own, and whether its form has an inside
//   encloses              whether what lies inside it can be seen through it, where a package says it is see-through
//
// The six declared forms of shape_forms@1 (an ellipsoid, a cylinder, a ring, a cone, a box and a helix) share FormKind:
// each is one instance of a unit form, turned and sized once from its declaration; what each adds is its unit form, its
// axes, its size, its reach and thickness, and whether it is the same all the way round a line.
//
// Where the next kind goes: one class here, extending ShapeKind (or the kind it shares the most with), one line in
// KINDS, a unit form in spatial_forms.js where it needs a new one, and its words in the legend. A kind that is not in
// KINDS is refused by name. Nothing here reads a run but through the reader's own calls, and placing makes no object.

import * as T from "../three.js";
import { apply, rotate } from "../spatial/math.js";
import { HEAD_BACK, NOSE, TubeSweep, levelFor, toPicture, unitTriangles } from "./spatial_forms.js";
import { SEE_ORDER, finishMaterial, ringSpacing } from "./spatial_finish.js";
import { SurfaceDrawing, firstStart, sheetDepth, slabbed } from "./spatial_surface.js";
import { sheetJoins } from "./spatial_junctions.js";
import { SweptBody, SweptMark } from "./spatial_swept.js";
import { CrowdDrawing, isMemberOf } from "./spatial_population.js";
import { LINE, ROD, ROD_DART, seamSize, seamTurn } from "./spatial_segment.js";
import { drawsAny, facePopulationsOf, joinTables, joiningOf } from "./spatial_sheet.js";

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
// A polyline's thickness in the picture (a line has no width in the run), and a segment's rod and dart (spatial_segment.js).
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

  /**
   * Whether what lies inside it can be seen through it where a package says it is see-through (SHAPES.md: a sphere, a
   * capsule, a tube, a surface and the six forms); a point, an arrow and a line enclose nothing.
   */
  get encloses() {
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
   * the turn's axis. A see-through shape's swept form is glass in its finish too, both of its sides in one pass, among
   * the other glass.
   */
  swept(scene, i, attachment) {
    const finish = scene.finishHere(i), see = scene.seeHere(i, finish), clear = finishMaterial(finish, { numbers: scene.numbers, vertexColours: true, dark: scene.dark });
    Object.assign(clear, { transparent: true, depthWrite: false });
    clear.userData.noContact = true;
    const body = SweptBody.of(this.shape, i, attachment, scene.scale, { pieces: this.pieces(), solid: scene.material(finish, true, true, see ? "both" : null), clear, spacing: ringSpacing(this.thickness(scene.scale)) });
    if (!body) return void clear.dispose();
    if (see) body.mesh.renderOrder = SEE_ORDER.faded;
    return body;
  }

  /**
   * Whether a quantity (the reader's track, of the run `run`) colours it: a quantity of its entity; or, for a member of
   * a population that has a shape of its own (one of the followed few), a quantity of that population, at its row.
   */
  covers(track) {
    if (track.axis !== "entity") return false;
    return track.population ? isMemberOf(this.shape.entity_id, track.population.id) : track.entities.includes(this.shape.entity_id);
  }

  /** Whether a quantity colours anything it draws: its own form, where it covers it. */
  colours(track, run) {
    return this.covers(track, run);
  }

  /** The times the view reads before it fits its picture, beyond those it looks at anyway (spatial.js, the survey): none. */
  firstReads() {
    return [];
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

  get encloses() {
    return false;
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
  get encloses() {
    return false;
  }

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
  get encloses() {
    return false;
  }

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
  /** A tube encloses its inside; a polyline, a line, does not. */
  get encloses() {
    return this.shape.kind === "tube";
  }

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

  drawing(i, { finish, scale, run, see }) {
    return new CurveSweep(this.shape, i, mostPoints(run, this.shape), this.thickness(scale), finish, see);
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
  constructor(shape, index, most, radius, finish, see = false) {
    this.shape = shape;
    this.index = index; // the shape's place in its scene's list
    this.most = most;
    this.radius = radius;
    this.finish = finish;
    this.see = see; // drawn see-through: its glass's near side is its mesh, and its far side a child of the mesh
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
    if (this.see) scene.glaze(this.mesh, this.finish);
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
    if (this.mesh.userData.back) this.mesh.userData.back.geometry = this.tube.geometry;
    if (this.count) this.tube.update(this.points, this.valid, this.count, this.radius, this.colours, this.blank);
    return true;
  }

  /**
   * Colour it by the quantity that colours the scene at the time: a quantity on the curve's points gives each point its
   * own value, one of the curve's entity the whole tube one. A point with no value is drawn in the look of no value.
   */
  paint(scene, time, side) {
    const { run, rgb } = scene, { trackId, scale, memberAt } = scene.colouring, i = this.index;
    // A quantity of the curve's entity is read from the scene's typed row of every entity (colourValue): nothing is made
    // for a member not shown. One on its points is the reader's list of each point's values (run.along).
    const along = scene.colouring.along, values = along ? (run.along(trackId, time, side).values ?? null) : null, own = along ? null : scene.colourValue(i, time, side);
    const count = Math.min(scene.curveAt[i].length, this.most), colour = scene.colour;
    for (let p = 0; p < count; p += 1) {
      const at = along && values ? values[p] : null, value = along ? (Array.isArray(at) ? at[memberAt] : at) : own; // a point's members are a list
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

  /** Its domain's declaration in a run, found once. */
  domainOf(run) {
    return (this.domain ??= (run.view?.domains ?? []).find((item) => item.domain_id === this.shape.domain_id) ?? null);
  }

  /** Each of its vertices given at the time, and, drawn as a slab (spatial_surface.js), each one's place on its bottom too. */
  spots(run, frame, anchor, time, out) {
    const found = run.surface(this.shape.domain_id, time), at = this.at ?? (this.at = new T.Vector3());
    if (!found.vertices) return;
    const { vertices, valid } = found, depth = slabbed(this.domainOf(run)) ? (sheetDepth(run, this.shape.domain_id) ?? 0) : 0;
    for (let k = 0; k < found.vertexCount; k += 1) {
      if (valid && !valid[k]) continue; // a vertex not given at the time: the faces round it are not drawn
      toPicture(frame, vertices[k * 3], vertices[k * 3 + 1], vertices[k * 3 + 2], ORIGIN, 1, at);
      out.push(at.x, at.y, at.z, 0);
      if (!depth) continue;
      toPicture(frame, vertices[k * 3], vertices[k * 3 + 1], vertices[k * 3 + 2] - depth, ORIGIN, 1, at);
      out.push(at.x, at.y, at.z, 0);
    }
    // A large sheet's seams (spatial_sheet.js): each end of each a row states, as a segment's two ends are (SegmentKind).
    if (!found.facePopulation) return;
    for (const { table } of joinTables(run, joiningOf(run, this.facePopulations(run)), time, "at") ?? []) {
      if (!table.seam || !table.has_seam) continue;
      for (let row = 0; row < table.count; row += 1) {
        if (!table.has_seam[row]) continue;
        for (let end = 0; end < 2; end += 1) {
          const p = 6 * row + 3 * end;
          toPicture(frame, table.seam[p], table.seam[p + 1], table.seam[p + 2], ORIGIN, 1, at);
          out.push(at.x, at.y, at.z, 0);
        }
      }
    }
  }

  /** Drawn as a slab, the time its depth is read at: the start of its first epoch (sheetDepth). */
  firstReads(run) {
    const domain = this.domainOf(run);
    return slabbed(domain) ? [firstStart(domain)] : [];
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

  /** The populations whose members its faces are, in any epoch (a large sheet's: spatial_sheet.js). Read once. */
  facePopulations(run) {
    return (this.members ??= facePopulationsOf(this.domainOf(run)));
  }

  covers(track, run) {
    if (track.axis === "face" || track.axis === "vertex") return track.domain?.id === this.shape.domain_id;
    if (track.axis !== "entity") return false;
    if (track.population) return this.facePopulations(run).has(track.population.id); // a large sheet's cells, each its face
    const faces = this.faceEntities(run);
    return track.entities.includes(this.shape.entity_id) || track.entities.some((id) => faces.has(id));
  }

  /** Its faces, or the junctions drawn on its edges (spatial_junctions.js, sheetJoins; a large sheet's rows), which a quantity of them colours. */
  colours(track, run) {
    if (this.covers(track, run)) return true;
    if (track.axis !== "entity") return false;
    if (track.population) return joiningOf(run, this.facePopulations(run)).includes(track.population) && drawsAny(track.population);
    this.joins ??= new Set(sheetJoins(run, this.faceEntities(run)).map((junction) => junction.id));
    return track.entities.some((id) => this.joins.has(id));
  }
}

/**
 * A segment (junctions@1): a straight line from its first end to its second, in its frame, drawn as a thin rod between
 * them: the seam a run states for a junction whose two ends share no edge. A line has no width in the run: the rod's is
 * the picture's own, as a polyline's is, and it has no inside. Coloured by a quantity that is `directed` and covers it, a
 * dart at its middle, along it, points the way the quantity counts positive (spatial_junctions.js, wayOf): towards its
 * second end for a flow from the junction's first end to its second and for the second's value less the first's, towards
 * its first for the first's less the second's, in a tone of its own that no value changes. It is the bands' mark of their
 * way (spatial_forms.js, "dart"), lying on the rod's top and under its bottom, flat in the plane through the rod nearest
 * to its frame's x and y (a sheet's own, where the run draws its sheet in that frame). The segment's first end is taken
 * for the junction's first: the validators do not hold that a segment lies at its junction's ends.
 */
class SegmentKind extends ShapeKind {
  get inside() {
    return false;
  }

  get encloses() {
    return false;
  }

  /** From its frame's origin, which is where it is placed from (it has no position of its own): to the further end. */
  reach() {
    const ends = this.shape.ends, a = ends[0], b = ends[1];
    return Math.max(Math.hypot(a[0], a[1], a[2]), Math.hypot(b[0], b[1], b[2]));
  }

  /** As far as each of its two ends. */
  spots(run, frame, anchor, time, out) {
    for (const end of this.shape.ends) {
      const at = apply(frame, end);
      out.push(at[0], at[1], at[2], 0);
    }
  }

  thickness() {
    return ROD;
  }

  parts(add, { finish, way }) {
    add("cylinder", finish, { shape: this.shape, part: "rod", axial: 0, way: 1 }, ROD);
    if (way) add("dart", "ink", { shape: this.shape, part: "way", own: true, sign: way, axial: 0, way: 1 }, ROD * ROD_DART.length);
  }

  /**
   * It stands at its middle, turned in its frame from a unit form's +y onto the way from its first end to its second, and
   * its +z onto the frame's +z made square to that way (its +x where the segment runs along z): the dart's flat side.
   */
  locate(scene, i, frame, origin) {
    const ends = this.shape.ends;
    seamTurn(frame, ends[0], ends[1], origin, scene.scale, scene.at[i], scene.turnAt[i], scene.along, scene.align);
    return true;
  }

  /**
   * Its rod, from end to end; its dart at its middle, flat on the rod's top and under its bottom, its tip towards the end
   * its quantity counts positive to (turned end for end about the rod's x for the other way, its two plates trading places).
   */
  placePart(scene, item) {
    const ends = this.shape.ends, a = ends[0], b = ends[1];
    scene.turn.copy(scene.turnAt[item.si]);
    if (item.part !== "rod" && item.sign < 0) scene.turn.multiply(scene.flip);
    seamSize(item.part !== "rod", Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) * scene.scale, scene.size);
    scene.matrix.compose(scene.at[item.si], scene.turn, scene.size);
    return true;
  }
}

const ORIGIN = Object.freeze([0, 0, 0]);

/** The tolerance a declared unit vector is held to (SHAPES.md): within it, a form's line is the turn's axis. */
const ON_LINE = 1e-9;
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const E = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/**
 * The line a phase attachment turns its frame about, in that frame's own coordinates: { point, direction }. The frame's
 * coordinates go into the mount's by the rest transform, and the turn is about the mount's axis through its origin; so
 * the line is that axis taken back through the rest transform.
 */
function turnLine(attachment) {
  const q = attachment.rest.orientation, back = [-q[0], -q[1], -q[2], q[3]], p = attachment.rest.position;
  return { point: rotate(back, [-p[0], -p[1], -p[2]]), direction: rotate(back, attachment.axis_in_mount) };
}

/** Whether a point lies on a line, to the declared tolerance at the size `size`. */
function onLine(point, line, size) {
  const w = [point[0] - line.point[0], point[1] - line.point[1], point[2] - line.point[2]], along = dot3(w, line.direction);
  return Math.hypot(w[0] - along * line.direction[0], w[1] - along * line.direction[1], w[2] - along * line.direction[2]) <= ON_LINE * Math.max(1, size);
}

/** Whether two unit vectors lie along one line, either way. */
const alongLine = (a, b) => Math.hypot(...cross3(a, b)) <= ON_LINE;

/**
 * A declared form of shape_forms@1 (docs/spatial_replay_v2/SHAPES.md): one instance of one unit form (spatial_forms.js),
 * centred on the shape's place, turned into its frame by a turn of its own and sized along the unit form's axes, all
 * fixed by its declaration and found once. A kind of form says its unit form's name (`unit`), where the unit form's +y
 * and +x go in its frame (`axes`: x null where the form is the same all the way round y), its size along the unit form's
 * x, y and z in the run's unit (`size`), its reach and thickness, and whether it is the same all the way round a line
 * (`roundAbout`): then turning about that line shows nothing, and it has no swept form. A convex form sweeps out what its
 * surface's triangles fill; a ring and a helix, which are not convex, say their own round pieces.
 */
class FormKind extends ShapeKind {
  /** Its unit form's +y and +x in its frame: { y, x } (x null: any way across y). */
  axes() {
    return { y: this.shape.axis, x: null };
  }

  /** The turn from its unit form's axes into its frame, found once. */
  get own() {
    if (!this.turned) {
      const { y, x } = this.axes(), up = new T.Vector3(y[0], y[1], y[2]);
      if (!x) this.turned = new T.Quaternion().setFromUnitVectors(UP, up);
      else {
        const across = new T.Vector3(x[0], x[1], x[2]);
        this.turned = new T.Quaternion().setFromRotationMatrix(new T.Matrix4().makeBasis(across, up, across.clone().cross(up)));
      }
    }
    return this.turned;
  }

  /** The unit form's axis given the run's longest of three numbers (an ellipsoid's radii, a box's sides), and its size along each: { y, x, size }. */
  longest(three) {
    const k = three.indexOf(Math.max(...three)), j = (k + 1) % 3, i = (k + 2) % 3;
    return { y: E[k], x: E[j], size: [three[j], three[k], three[i]] };
  }

  parts(add, { finish, scale }) {
    add(this.unit, finish, { shape: this.shape, part: "form", axial: 0, way: 1 }, this.reach() * scale);
  }

  placePart(scene, item, time, side, origin, q) {
    const size = this.size, s = scene.scale;
    scene.turn.set(q[0], q[1], q[2], q[3]).multiply(this.own);
    scene.size.set(size[0] * s, size[1] * s, size[2] * s);
    scene.matrix.compose(scene.at[item.si], scene.turn, scene.size);
    return true;
  }

  /** Whether it is the same all the way round a line ({ point, direction } in its frame). */
  roundAbout() {
    return false;
  }

  /** Whether its own axis is the line's, through its place: then a form of revolution about that axis is the same all round it. */
  onAxis(line) {
    return alongLine(this.shape.axis, line.direction) && onLine(this.shape.position ?? ORIGIN, line, this.reach());
  }

  /** A convex form: the one piece its surface's triangles bound, in its frame. */
  pieces() {
    const c = this.shape.position ?? ORIGIN, size = this.size, turn = this.own, v = new T.Vector3();
    return [{ triangles: unitTriangles(this.unit, (x, y, z, out) => {
      v.set(x * size[0], y * size[1], z * size[2]).applyQuaternion(turn);
      out[0] = v.x + c[0];
      out[1] = v.y + c[1];
      out[2] = v.z + c[2];
    }) }];
  }

  /** What it sweeps out where its frame turns too fast to be followed: nothing where it is the same all the way round the turn's axis. */
  swept(scene, i, attachment) {
    return this.roundAbout(turnLine(attachment)) ? null : super.swept(scene, i, attachment);
  }
}

/** An ellipsoid: three radii along its frame's axes; the unit sphere sized along them, its own +y along the longest. */
class EllipsoidKind extends FormKind {
  get unit() {
    return "sphere";
  }

  axes() {
    return this.longest(this.shape.radii);
  }

  get size() {
    return (this.sized ??= this.axes().size);
  }

  reach() {
    return Math.max(...this.shape.radii);
  }

  thickness(scale) {
    return Math.min(...this.shape.radii) * scale;
  }

  /** On its place, about one of its axes along which the other two radii are equal, or any line through it where all three are. */
  roundAbout(line) {
    const r = this.shape.radii, same = (a, b) => Math.abs(a - b) <= 1e-12 * Math.max(a, b);
    if (!onLine(this.shape.position ?? ORIGIN, line, this.reach())) return false;
    return (same(r[0], r[1]) && same(r[1], r[2])) || [0, 1, 2].some((k) => alongLine(E[k], line.direction) && same(r[(k + 1) % 3], r[(k + 2) % 3]));
  }
}

/** A cylinder: along its axis, its length and its radius, its ends flat (a disc is a short one): a drum. */
class CylinderKind extends FormKind {
  get unit() {
    return "drum";
  }

  get size() {
    return [this.shape.radius, this.shape.length, this.shape.radius];
  }

  reach() {
    return Math.hypot(this.shape.length / 2, this.shape.radius);
  }

  roundAbout(line) {
    return this.onAxis(line);
  }
}

/** A cone: along its axis from its base, half its length behind its place, to its tip, half ahead; its base's radius. */
class ConeKind extends FormKind {
  get unit() {
    return "cone";
  }

  get size() {
    return [this.shape.radius, this.shape.length, this.shape.radius];
  }

  reach() {
    return Math.hypot(this.shape.length / 2, this.shape.radius);
  }

  /** Its radius half way along it: a mark on it is drawn no wider. */
  thickness(scale) {
    return (this.shape.radius / 2) * scale;
  }

  roundAbout(line) {
    return this.onAxis(line);
  }
}

/** A box: three sides along its frame's axes; the unit box sized along them, its own +y along the longest. */
class BoxKind extends FormKind {
  get unit() {
    return "box";
  }

  axes() {
    return this.longest(this.shape.size);
  }

  get size() {
    return (this.sized ??= this.axes().size);
  }

  reach() {
    return Math.hypot(...this.shape.size) / 2;
  }

  thickness(scale) {
    return (Math.min(...this.shape.size) / 2) * scale;
  }
}

/** How many round pieces a ring's swept form is taken over: a chord of 1/48 of a turn lies within 0.22 % of its radius. */
const RING_PIECES = 48;
/** How many round pieces a helix's swept form is taken over: 24 for each turn, and never more than HELIX_MOST. */
const HELIX_PIECES = 24;
const HELIX_MOST = 512;

/** A ring: about its axis, through its place, its radius to the middle of its tube and its tube's radius. */
class RingKind extends FormKind {
  get unit() {
    return `ring/${this.shape.tube_radius / this.shape.radius}`;
  }

  get size() {
    return [this.shape.radius, this.shape.radius, this.shape.radius];
  }

  reach() {
    return this.shape.radius + this.shape.tube_radius;
  }

  thickness(scale) {
    return this.shape.tube_radius * scale;
  }

  roundAbout(line) {
    return this.onAxis(line);
  }

  /** Its tube, a round piece from each point of its middle circle to the next. */
  pieces() {
    const { radius, tube_radius: tube } = this.shape, c = this.shape.position ?? ORIGIN;
    const u = new T.Vector3(1, 0, 0).applyQuaternion(this.own), w = new T.Vector3(0, 0, 1).applyQuaternion(this.own);
    const at = (k) => {
      const angle = (2 * Math.PI * k) / RING_PIECES, a = radius * Math.cos(angle), b = radius * Math.sin(angle);
      return [c[0] + a * u.x + b * w.x, c[1] + a * u.y + b * w.y, c[2] + a * u.z + b * w.z];
    };
    return Array.from({ length: RING_PIECES }, (_, k) => ({ a: at(k), b: at(k + 1), radius: tube, rows: 8 }));
  }
}

/**
 * A helix: along its axis from half its length behind its place to half ahead, its radius, its pitch, its tube's radius
 * and its hand; `start` the way from the axis to it at its low end. A right-handed helix turns as a right-handed screw
 * going along its axis: from `start` towards axis x start. It is a declared form, never a recorded curve: it is drawn in
 * its shape's own finish, and no quantity on a curve's points colours it (it covers only its entity's).
 */
class HelixKind extends FormKind {
  get unit() {
    const { hand, pitch, length, tube_radius: tube, radius } = this.shape;
    return `helix/${hand}/${pitch / radius}/${length / radius}/${tube / radius}`;
  }

  axes() {
    return { y: this.shape.axis, x: this.shape.start };
  }

  get size() {
    return [this.shape.radius, this.shape.radius, this.shape.radius];
  }

  reach() {
    return Math.hypot(this.shape.length / 2, this.shape.radius) + this.shape.tube_radius;
  }

  thickness(scale) {
    return this.shape.tube_radius * scale;
  }

  /** Its centreline at a distance `along` it from its low end, in its frame. */
  centreline(along) {
    const { axis, start, radius, pitch, length, hand } = this.shape, c = this.shape.position ?? ORIGIN;
    const angle = (2 * Math.PI * along) / pitch, s = hand === "left" ? -1 : 1, across = cross3(axis, start);
    const a = radius * Math.cos(angle), b = s * radius * Math.sin(angle), h = along - length / 2;
    return [0, 1, 2].map((n) => c[n] + h * axis[n] + a * start[n] + b * across[n]);
  }

  /** Its tube, a round piece from each place along its centreline to the next. */
  pieces() {
    const { length, pitch, tube_radius: tube } = this.shape, count = Math.min(HELIX_MOST, Math.max(4, Math.ceil((length / pitch) * HELIX_PIECES)));
    const points = Array.from({ length: count + 1 }, (_, k) => this.centreline((length * k) / count));
    return points.slice(1).map((b, k) => ({ a: points[k], b, radius: tube, rows: 6 }));
  }
}

/** The kinds of shape the view draws, by the `kind` a package gives: a later kind is one class above and one entry here. */
/**
 * A shape of an entity that a body model draws in its place (src/lenses/spatial_body.js; decision 15): the kind of
 * a shape that stands for nothing drawn. It has no parts, no drawing and no swept form, and no quantity colours it:
 * the model takes the colour at its own places. What its own kind reads and where it stands are still its own kind's,
 * so that its place is read as before (a part kept in the middle, a measure, a mark's size). It is no entry of KINDS:
 * a package declares no such shape; the scene gives it to a shape while a model is drawn (spatial_scene.js).
 */
export class StoodFor extends ShapeKind {
  constructor(shape) {
    super(shape);
    this.own = kindOf(shape);
  }

  get mark() {
    return this.own.mark;
  }

  get inside() {
    return this.own.inside;
  }

  get encloses() {
    return false;
  }

  reach() {
    return this.own.reach();
  }

  thickness(scale) {
    return this.own.thickness(scale);
  }

  /** A surface's reading is its drawing's, and a shape stood for has no drawing: its frame and its place are all that is read of it. */
  read(scene, i, time, side) {
    return this.own instanceof SurfaceKind ? super.read(scene, i) : this.own.read(scene, i, time, side);
  }

  locate(scene, i, frame, origin) {
    return this.own.locate(scene, i, frame, origin);
  }

  swept() {
    return null;
  }

  covers() {
    return false;
  }

  colours() {
    return false;
  }
}

export const KINDS = Object.freeze({
  sphere: SphereKind,
  marker: MarkerKind,
  capsule: CapsuleKind,
  heading_glyph: HeadingKind,
  axes: AxesKind,
  polyline: CurveKind,
  tube: CurveKind,
  surface: SurfaceKind,
  ellipsoid: EllipsoidKind,
  cylinder: CylinderKind,
  ring: RingKind,
  cone: ConeKind,
  box: BoxKind,
  helix: HelixKind,
  segment: SegmentKind,
});

const IDENTITY_TURN = new T.Quaternion();
const FLIP = new T.Quaternion().setFromAxisAngle(new T.Vector3(1, 0, 0), Math.PI);
/** A piece of a member's form: a unit form placed in the shape's frame by a translation, a turn and a size along its axes. */
const piece = (unit, at, turn, size) => ({ unit, matrix: new T.Matrix4().compose(new T.Vector3(...at), turn, Array.isArray(size) ? new T.Vector3(...size) : new T.Vector3(size, size, size)) });

/**
 * The shape of a population (populations@1; POPULATIONS.md, "A shape of a population"): one declaration drawn for every
 * member the run records at the time, at the member's place on the population's position track and turned to its
 * heading on the population's direction track where it follows one, with one set of dimensions for all. Its form is its
 * kind's own (the class of KINDS the shape's `kind` names: a marker, a sphere, a capsule, a heading or one of the six
 * forms, as the contract's table of a population's shapes has them), drawn by a CrowdDrawing (spatial_population.js):
 * the form's triangles once, and a place, a heading and a value for each member in one buffer. It has no parts of its
 * own and no swept form; a quantity of its population colours it, each member by its own value.
 */
class CrowdKind extends ShapeKind {
  constructor(shape) {
    super(shape);
    this.own = new KINDS[shape.kind](shape);
  }

  get crowd() {
    return true;
  }

  get mark() {
    return this.own.mark;
  }

  get inside() {
    return this.own.inside;
  }

  /** A see-through population's shape is not drawn (undrawnShape): its glass would want an order among every member. */
  get encloses() {
    return false;
  }

  reach() {
    return this.own.reach();
  }

  thickness(scale) {
    return this.own.thickness(scale);
  }

  /**
   * What each member is drawn with: { parts, axis, turns, reach, thickness, mark, half, round }, the pieces of its kind's
   * form in the shape's frame and the run's unit, about the member's place (as the kind places them for an entity), the
   * form's own axis in that frame, and the line (`half` each way along the axis) and the radius a press is taken along.
   */
  recipe() {
    const shape = this.shape, own = this.own, kind = shape.kind, r = shape.radius ?? 0, length = shape.length ?? 0, half = length / 2;
    // `posed`: placed by a pose track of its population, each member turned by its recorded pose (spatial_population.js, writePosed).
    const base = { axis: [0, 1, 0], turns: Boolean(shape.direction_track_id), posed: Boolean(shape.pose_track_id), reach: own.reach(), thickness: own.thickness(1), mark: own.mark, half: 0, round: own.reach() };
    if (kind === "marker") return { ...base, parts: [], round: 0 };
    if (kind === "sphere") return { ...base, parts: [piece("sphere", [0, 0, 0], IDENTITY_TURN, r)] };
    if (kind === "heading_glyph") {
      // As HeadingKind places an entity's: a rod from the tail to the head's back, a round tail, a head of NOSE radii.
      const rod = length - HEAD_BACK * r, parts = [piece("hemisphere", [0, -half, 0], FLIP, r), piece("head", [0, half, 0], IDENTITY_TURN, r)];
      if (rod > 0) parts.unshift(piece("cylinder", [0, -half + rod / 2, 0], IDENTITY_TURN, [r, rod, r]));
      return { ...base, parts, half, round: r * NOSE };
    }
    if (kind === "capsule") {
      const axis = shape.axis, turn = new T.Quaternion().setFromUnitVectors(UP, new T.Vector3(...axis)), down = turn.clone().multiply(FLIP);
      return { ...base, axis: [...axis], parts: [piece("cylinder", [0, 0, 0], turn, [r, length, r]), piece("hemisphere", plus([0, 0, 0], axis, half), turn, r), piece("hemisphere", plus([0, 0, 0], axis, -half), down, r)], half, round: r };
    }
    // One of the six forms: its unit form, turned and sized once from its declaration, as FormKind places an entity's.
    const turn = own.own, axis = shape.axis ? [...shape.axis] : new T.Vector3(0, 1, 0).applyQuaternion(turn).toArray();
    const along = kind === "cylinder" || kind === "cone" ? { half, round: r } : kind === "helix" ? { half, round: r + shape.tube_radius } : { half: 0, round: own.reach() };
    return { ...base, axis, parts: [piece(own.unit, [0, 0, 0], turn, own.size)], ...along };
  }

  drawing(i, context) {
    return new CrowdDrawing(this.shape, i, this.recipe(), context);
  }

  /** Every member's place and heading at once, from the reader, into its drawing: whether any member is given. */
  read(scene, i, time, side) {
    scene.headingAt[i] = undefined;
    scene.curveAt[i] = undefined;
    return scene.drawingOf[i].read(scene, time, side);
  }

  /** It stands, for the picture's words of where it is, at its frame's origin: each member stands at its own place. */
  locate(scene, i, frame, origin) {
    toPicture(frame, 0, 0, 0, origin, scene.scale, scene.at[i]);
    return true;
  }

  /**
   * Where it reaches at a time: two corners of the box that holds every member given then, in the world, each with the
   * form's reach. Nothing is made for a member.
   */
  spots(run, frame, anchor, time, out) {
    // Its places: a position track's values, or a pose track's positions.
    const found = run.entitiesAt(this.shape.pose_track_id ?? this.shape.position_track_id, time, "at"), places = found.values ?? found.positions;
    if (!places) return;
    const q = frame.orientation, p = frame.position;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (let k = 0; k < found.count; k += 1) {
      if (!found.valid[k]) continue;
      const x = places[3 * k], y = places[3 * k + 1], z = places[3 * k + 2];
      const tx = 2 * (q[1] * z - q[2] * y), ty = 2 * (q[2] * x - q[0] * z), tz = 2 * (q[0] * y - q[1] * x);
      const wx = x + q[3] * tx + (q[1] * tz - q[2] * ty) + p[0], wy = y + q[3] * ty + (q[2] * tx - q[0] * tz) + p[1], wz = z + q[3] * tz + (q[0] * ty - q[1] * tx) + p[2];
      if (wx < x0) x0 = wx;
      if (wx > x1) x1 = wx;
      if (wy < y0) y0 = wy;
      if (wy > y1) y1 = wy;
      if (wz < z0) z0 = wz;
      if (wz > z1) z1 = wz;
    }
    if (!(x0 <= x1)) return;
    out.push(x0, y0, z0, this.reach(), x1, y1, z1, this.reach());
  }

  swept() {
    return null;
  }

  /** A quantity of its population, each member by its own value. */
  covers(track) {
    return track.axis === "entity" && track.population?.id === this.shape.population_id;
  }

  colours(track) {
    return this.covers(track);
  }
}

const KNOWN = new WeakMap(); // each shape's kind, made once
/** A shape's kind: the instance of its class, made once for each shape. Throws, naming it, for a kind the view does not draw. */
export function kindOf(shape) {
  let kind = KNOWN.get(shape);
  if (!kind) {
    const Kind = Object.hasOwn(KINDS, shape.kind) ? KINDS[shape.kind] : null;
    if (!Kind) throw new Error(`This viewer does not draw a shape of the kind ${JSON.stringify(shape.kind)} yet.`);
    KNOWN.set(shape, (kind = shape.population_id !== undefined ? new CrowdKind(shape) : new Kind(shape)));
  }
  return kind;
}

/** The times a run is read at before the view fits its picture, as its shapes' kinds ask (a slab's depth), each once. */
export function firstReads(run) {
  return [...new Set([...run.shapes.values()].flatMap((shape) => (Object.hasOwn(KINDS, shape.kind) ? kindOf(shape).firstReads(run) : [])))];
}

/**
 * Why a shape of a population is not drawn, in words, or null where it is: one a package says is see-through (its
 * glass would want an order among every member, which is not built). A shape placed by a pose track is drawn, each
 * member turned by its recorded pose (spatial_population.js, writePosed).
 */
export function undrawnCrowd(shape) {
  if (shape.population_id === undefined) return null;
  if (shape.see_through === true) return `this viewer does not draw a population's shape see-through yet (${shape.representation_id}): its glass would want an order among every member`;
  return null;
}

/** The first shape of these runs whose kind the view does not draw, with its run and why, or null. */
export function undrawnShape(runs) {
  for (const run of runs) {
    for (const shape of run.shapes.values()) {
      if (!Object.hasOwn(KINDS, shape.kind)) return { run, shape, why: `this viewer does not draw a shape of the kind ${JSON.stringify(shape.kind)} yet (${shape.representation_id})` };
      const why = undrawnCrowd(shape);
      if (why) return { run, shape, why };
    }
  }
  return null;
}
