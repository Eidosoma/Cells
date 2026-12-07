// What one run of a spatial replay looks like at a time: its shapes, each placed by the frame it sits in
// (docs/spatial_replay_v2/SPECIFICATION.md, sections 7, 8.1, 8.2, 13.3 and 13.4).
//
// It draws what the package declares and nothing else, but for one thing: where the visitor has chosen a body model
// for the run (src/lenses/spatial_body.js; decision 15), the declared shapes of the entities that model draws are left
// out, and the model is placed here with the rest, at the same time and about the same origin.
//
// Every shape but a curve is drawn with instances of a few shared unit forms (src/lenses/spatial_forms.js), one
// instanced mesh for each form and finish, so that a scene of many entities is still a handful of draw calls:
//   - a sphere is a sphere; a capsule a cylinder with a hemisphere at each end, their rims meeting vertex on vertex, so
//     that it is one smooth form; a marker a bead of one size on the screen, since a point has no size in the run;
//   - a heading an arrow of revolution (a rounded tail, a rod, a cone for its head), the same all the way round its
//     own line: a run that records where a thing points and not how it is turned about that line gets no mark that
//     could seem to show a turn (section 7.3);
//   - frame axes three thin arrows.
// A curve is one continuous swept tube through its recorded points (section 8.2), rebuilt at each time into buffers
// made once: straight between neighbouring points, round at each point and at each end of a run of points that are
// there. Nothing is drawn to a point that is missing, the points of one topology epoch are never joined to those of
// another (the reader gives one epoch's at a time), and no spline is laid through them. Where a curve's material
// frames are recorded, a tick at each point shows how its material is turned there.
//
// A frame's place comes from the reader (src/spatial/package.js) in 64-bit numbers; the scene is drawn about a local
// origin, so that a small part on a body far from the run's origin keeps its precision on the graphics card. A shape
// whose frame, place or heading has no state at the time is not drawn, and neither is the shape of an entity outside
// its life. Placing the scene at a time makes no object of its own: its matrices, vectors and buffers are made once.
//
// Each form is drawn at a tessellation that fits its size on the screen (`setView`), and its finish says what it is
// (src/lenses/spatial_finish.js): glazed for a shape the run records, unglazed and engraved for an illustration, a
// bright bead for a mark. It names no species: a package's own words are all the words it shows of the run.

import * as T from "../three.js";
import { apply } from "../spatial/math.js";
import { HEAD_BACK, NOSE, TubeSweep, levelFor, unitForm } from "./spatial_forms.js";
import { BLANK, finishMaterial, ghostMaterial, ringSpacing, setTheme } from "./spatial_finish.js";
import { entityId, pointId } from "./spatial_ids.js";
import { SweptBody, SweptMark } from "./spatial_swept.js";

const UP = new T.Vector3(0, 1, 0); // a unit form's own axis
const ORIGIN = Object.freeze([0, 0, 0]);
const MARKER_SIZE = 0.16; // a marker's radius in the picture where the scene is given no view of a screen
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

/** The length a shape reaches from its frame's origin, in the run's length unit: for fitting the picture. */
function reach(shape) {
  const offset = Math.hypot(...(shape.position ?? [0, 0, 0]));
  if (shape.kind === "sphere") return offset + shape.radius;
  if (shape.kind === "capsule") return offset + shape.length / 2 + shape.radius;
  if (shape.kind === "heading_glyph") return offset + shape.length / 2 + shape.radius * NOSE;
  if (shape.kind === "axes") return offset + shape.length;
  return offset;
}

const isCurve = (shape) => shape.kind === "tube" || shape.kind === "polyline";

/** Which finish a shape is drawn in: a mark, an illustration, or a shape the run records (section 10.2). */
export const finishOf = (shape) => (shape.kind === "marker" ? "mark" : shape.origin?.kind === "illustrative" ? "illustrated" : "recorded");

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

/** Where a shape sits in its frame at a time: its own static place, or its position track's; null where the track has none. */
function anchorOf(run, shape, time, side) {
  if (!shape.position_track_id) return shape.position ?? [0, 0, 0];
  return run.vector(shape.position_track_id, time, side, { entity: shape.entity_id }).value ?? null;
}

/**
 * The reach of a run's shapes from the world's origin at one time: the largest distance of any shape's far side. Shapes
 * whose frame has no state there are left out. Zero where nothing can be placed.
 */
export function extentOf(run, time) {
  let extent = 0;
  for (const shape of run.shapes.values()) {
    const frame = run.frame(shape.frame_id, time), anchor = anchorOf(run, shape, time, "at");
    if (frame.available && anchor) extent = Math.max(extent, Math.hypot(...apply(frame, anchor)) + reach({ ...shape, position: [0, 0, 0] }));
  }
  return extent;
}

/**
 * The middle of a run's shapes at one time and how far they reach from it, in the run's length unit: { centre, radius }.
 * The middle is that of the box that holds every shape; shapes with no state there are left out. Null where nothing
 * can be placed.
 */
export function boundsOf(run, time) {
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity], placed = [];
  for (const shape of run.shapes.values()) {
    if (run.alive && !run.alive(shape.entity_id, time)) continue;
    const frame = run.frame(shape.frame_id, time), anchor = anchorOf(run, shape, time, "at");
    if (!frame.available || !anchor) continue;
    // A curve reaches as far as each of its points; any other shape, as far as it reaches from its own place.
    const spots = isCurve(shape) ? (run.curve(shape.curve_track_id, time).points ?? []).filter(Boolean).map((point) => ({ at: apply(frame, point), far: shape.radius ?? 0 })) : [{ at: apply(frame, anchor), far: reach({ ...shape, position: [0, 0, 0] }) }];
    for (const { at, far } of spots) {
      placed.push({ at, far });
      for (let n = 0; n < 3; n += 1) {
        low[n] = Math.min(low[n], at[n] - far);
        high[n] = Math.max(high[n], at[n] + far);
      }
    }
  }
  if (!placed.length) return null;
  const centre = low.map((value, n) => (value + high[n]) / 2);
  return { centre, radius: Math.max(...placed.map(({ at, far }) => Math.hypot(at[0] - centre[0], at[1] - centre[1], at[2] - centre[2]) + far)) };
}

/** A point of a frame (x, y, z in the frame) in the picture, about `origin` and at `scale`, written into `out`. */
function toPicture(frame, x, y, z, origin, scale, out) {
  const q = frame.orientation, p = frame.position;
  const tx = 2 * (q[1] * z - q[2] * y), ty = 2 * (q[2] * x - q[0] * z), tz = 2 * (q[0] * y - q[1] * x);
  const wx = x + q[3] * tx + (q[1] * tz - q[2] * ty) + p[0], wy = y + q[3] * ty + (q[2] * tx - q[0] * tz) + p[1], wz = z + q[3] * tz + (q[0] * ty - q[1] * tx) + p[2];
  return out.set((wx - origin[0]) * scale, (wy - origin[1]) * scale, (wz - origin[2]) * scale);
}

export class ArmScene {
  /**
   * `run` is an opened RunView; `scale` the picture's units for one of the run's length units; `colours` gives
   * { simulated, context, mark } as three.js colours. `numbers` is the stage's shared set of the resting look (none in a
   * check without a stage), `dark` whether the page is dark. `colouring`, where colour carries a quantity, is
   * { trackId, scale } (src/lenses/spatial_colour.js): each shape of an entity the quantity records (or each curve it
   * lies on) then takes its colour from the value at the time shown, and every other shape is drawn as faint glass.
   * `body`, where the run's body is drawn with one of the viewer's body models (src/lenses/spatial_body.js), is that
   * model's scene for this run: the declared shapes of the entities it draws are then not drawn (`modelled`), while
   * their places are still read. The scene's root is `group`.
   */
  constructor(run, { scale, colours, numbers = null, dark = false, colouring = null, body = null }) {
    this.run = run;
    this.scale = scale;
    this.numbers = numbers;
    this.dark = dark;
    this.group = new T.Group();
    this.shapes = [...run.shapes.values()];
    this.shapeIndex = new Map(this.shapes.map((shape, i) => [shape.representation_id, i]));
    this.body = body;
    this.path = null; // the path of one of the run's parts, where the view draws one (`setPath`, src/lenses/spatial_path.js)
    this.zoom = 1; // how much larger than its scale the lens draws the arm's group just now (an eased change of scale): a size on the screen counts it
    this.modelled = new Uint8Array(this.shapes.length);
    if (body) this.shapes.forEach((shape, i) => (this.modelled[i] = body.draws(shape.entity_id) ? 1 : 0));
    // Which shapes the quantity that colours the picture covers: a shape of an entity its track records, or a curve
    // its values lie on. A mark keeps its finish, a mark's look, whether it is coloured or not.
    const track = colouring ? run.tracks.get(colouring.trackId) : null;
    this.colouring = colouring ? { ...colouring, track, along: Boolean(track?.onPoints) } : null;
    this.covered = new Uint8Array(this.shapes.length);
    this.shapes.forEach((shape, i) => (this.covered[i] = !track || this.modelled[i] ? 0 : track.onPoints ? (isCurve(shape) && shape.curve_track_id === track.curve ? 1 : 0) : track.entities.includes(shape.entity_id) ? 1 : 0));
    // A mark on a part that is coloured keeps its own tone, so that it can still be followed on that part; a point that is
    // all an entity has to show takes the colour.
    const colouredBodies = new Set(this.shapes.filter((shape, i) => this.covered[i] && shape.kind !== "marker").map((shape) => shape.entity_id));
    this.shapes.forEach((shape, i) => shape.kind === "marker" && colouredBodies.has(shape.entity_id) && (this.covered[i] = 0));
    const finishOfHere = (shape) => (this.colouring && !this.covered[this.shapeIndex.get(shape.representation_id)] && shape.kind !== "marker" ? "faded" : finishOf(shape));
    // Each instance: which shape it draws, as which part, in which form and finish.
    this.forms = new Map(); // "<unit form>:<finish>" -> { unit, finish, parts, mesh, look, reach, level, geometries }
    const add = (unit, finish, item, reachInPicture) => {
      const key = `${unit}:${finish}`;
      if (!this.forms.has(key)) this.forms.set(key, { key, unit, finish, parts: [], reach: 0 });
      const form = this.forms.get(key);
      item.si = this.shapeIndex.get(item.shape.representation_id);
      form.parts.push(item);
      form.reach = Math.max(form.reach, reachInPicture);
    };
    this.sweeps = [];
    // The radius in the picture of the thinnest shape of each part that is not a mark: no mark of the part is drawn wider.
    const thinnest = new Map();
    for (const shape of this.shapes) if (shape.kind !== "marker") thinnest.set(shape.entity_id, Math.min(thinnest.get(shape.entity_id) ?? Infinity, this.thickness(shape)));
    for (const shape of this.shapes) {
      if (this.modelled[this.shapeIndex.get(shape.representation_id)]) continue; // a body model draws its entity
      const finish = finishOfHere(shape), r = (shape.radius ?? 0) * scale, half = ((shape.length ?? 0) / 2) * scale;
      if (shape.kind === "sphere") add("sphere", finish, { shape, part: "ball", axial: 0, way: 1 }, r);
      else if (shape.kind === "marker") add("sphere", "mark", { shape, part: "marker", axial: 0, way: 1, at: new T.Vector3(), fade: 1, thick: thinnest.get(shape.entity_id) ?? null }, 0);
      else if (shape.kind === "capsule") {
        add("cylinder", finish, { shape, part: "shaft", axial: 0, way: 1 }, r);
        add("hemisphere", finish, { shape, part: "cap", end: 1, axial: half, way: 1 }, r);
        add("hemisphere", finish, { shape, part: "cap", end: -1, axial: -half, way: -1 }, r);
      } else if (shape.kind === "heading_glyph") {
        add("cylinder", finish, { shape, part: "rod", axial: (-HEAD_BACK * r) / 2, way: 1 }, r);
        add("hemisphere", finish, { shape, part: "tail", end: -1, axial: -half, way: -1 }, r);
        add("head", finish, { shape, part: "head", end: 1, axial: half, way: 1 }, r * NOSE);
      } else if (isCurve(shape)) {
        const most = mostPoints(run, shape);
        const sweep = { shape, most, radius: shape.kind === "tube" ? shape.radius * scale : LINE, finish, points: new Float64Array(Math.max(1, most) * 3), valid: new Uint8Array(Math.max(1, most)), colours: new Float32Array(Math.max(1, most) * 3), blank: new Uint8Array(Math.max(1, most)), count: 0, tube: null, mesh: null };
        this.sweeps.push(sweep);
        // Where the curve's material frames are recorded, a tube carries a tick at each point: how the material is turned there.
        const frames = shape.kind === "tube" ? framesOf(run, shape.curve_track_id) : null;
        if (frames) for (let k = 0; k < most; k += 1) add("cylinder", "mark", { shape, part: "tick", k, frames, axial: 0, way: 1 }, sweep.radius * 0.3);
      } else if (shape.kind === "axes") {
        const thick = shape.length * scale * AXIS;
        for (const axis of [0, 1, 2]) {
          add("cylinder", finish, { shape, part: "axis", axis, axial: 0, way: 1 }, thick);
          add("head", finish, { shape, part: "axis-head", axis, axial: 0, way: 1 }, thick * NOSE);
        }
      }
    }
    // The materials of the finishes, one for the instanced forms and one for the tubes, which carry their colour in their vertices.
    this.materials = new Map();
    this.units = new Map(); // "<unit form>:<level>" -> its geometry, made when first wanted
    for (const form of this.forms.values()) {
      const count = Math.max(1, form.parts.length);
      // Each instance's look: where its piece stands along its shape's axis and which way, whether it has no value, and its rings' spacing.
      form.look = new T.InstancedBufferAttribute(new Float32Array(count * 4), 4).setUsage(T.DynamicDrawUsage);
      form.parts.forEach((item, k) => form.look.setXYZW(k, item.axial, item.way, 0, ringSpacing(this.thickness(item.shape))));
      form.geometries = [];
      form.level = 1;
      form.mesh = new T.InstancedMesh(this.formGeometry(form, form.level), this.material(form.finish, false), count);
      form.mesh.count = form.parts.length;
      form.mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      form.mesh.frustumCulled = false; // instances move every frame; the bounds of the first frame would cull them wrongly
      // Shapes cast shadows on one another; a mark is a point or a tick of the run's own frames, and casts none.
      form.mesh.castShadow = form.mesh.receiveShadow = form.finish !== "mark" && form.finish !== "faded";
      // A press chooses the shape's entity; a press on a material frame's tick, the point it stands on.
      form.mesh.userData.pick = (hit) => {
        const item = hit.instanceId == null ? null : form.parts[hit.instanceId];
        return item ? ((item.part === "tick" ? this.pointAt(item.si, item.k, item.shape) : null) ?? this.idOf(item.shape)) : null;
      };
      this.group.add(form.mesh);
    }
    // The marks once more, faint and over everything, where a part stands in front of them: the same instances, the same colours.
    const marks = this.forms.get("sphere:mark");
    if (marks) {
      this.ghost = new T.InstancedMesh(marks.mesh.geometry, ghostMaterial(), Math.max(1, marks.parts.length));
      this.ghost.instanceMatrix = marks.mesh.instanceMatrix;
      this.ghost.count = marks.parts.length;
      this.ghost.frustumCulled = false;
      this.ghost.renderOrder = 10;
      this.ghost.userData.unpickable = true; // a press goes to the mark itself, or to what stands in front of it
      this.group.add(this.ghost);
    }
    for (const sweep of this.sweeps) {
      sweep.tube = new TubeSweep(sweep.most, 1, ringSpacing(sweep.radius));
      sweep.mesh = new T.Mesh(sweep.tube.geometry, this.material(sweep.finish, true));
      sweep.mesh.castShadow = sweep.mesh.receiveShadow = sweep.finish !== "faded";
      sweep.mesh.frustumCulled = false;
      sweep.mesh.visible = false;
      // A press on a curve chooses the point whose rings it falls on, by the point's own id (section 13.5).
      sweep.mesh.userData.pick = (hit) => this.pointOf(sweep, hit) ?? this.idOf(sweep.shape);
      this.group.add(sweep.mesh);
    }
    // The swept forms of the parts on a frame a recorded phase turns, shown in their place when the frame turns too far
    // in one drawn frame for them to be followed (section 13.4; src/lenses/spatial_swept.js): a mark's ring about the
    // axis, and a shape's body of revolution, in the shape's own finish. A part on the axis, or one that is the same all
    // the way round it, has none: nothing of it could seem to turn.
    this.rings = [];
    this.bodies = [];
    this.bodyOf = new Array(this.shapes.length).fill(null);
    const arrow = (length) => ({ thick: length * AXIS, head: NOSE * length * AXIS, back: (HEAD_BACK + NOSE) * length * AXIS });
    this.shapes.forEach((shape, i) => {
      const attachment = run.frames.get(shape.frame_id)?.frame.phase_attachment;
      if (!attachment || this.modelled[i]) return;
      if (shape.kind === "marker") {
        const mark = SweptMark.of(shape, i, attachment, scale, MARKER_SIZE * 0.45);
        if (!mark) return;
        mark.mesh.userData.pick = () => this.idOf(shape);
        this.rings.push(mark);
        this.group.add(mark.mesh);
        return;
      }
      const finish = finishOfHere(shape), clear = finishMaterial(finish, { numbers, vertexColours: true, dark });
      Object.assign(clear, { transparent: true, depthWrite: false });
      clear.userData.noContact = true;
      const body = SweptBody.of(shape, i, attachment, scale, { solid: this.material(finish, true), clear, spacing: ringSpacing(this.thickness(shape)), arrow });
      if (!body) return void clear.dispose();
      body.mesh.userData.pick = () => this.idOf(shape);
      this.bodies.push(body);
      this.bodyOf[i] = body;
      this.group.add(body.mesh);
    });
    this.sharp = new Map(); // frame id -> how sharply its marks are drawn, 0 to 1
    // What is read once a shape at each time, and the scratch every placing writes into: made here, once.
    const n = this.shapes.length;
    this.at = this.shapes.map(() => new T.Vector3()); // each shape's place in the picture
    this.turnAt = this.shapes.map(() => new T.Quaternion()); // a capsule's or a heading's turn from a unit form's +y onto its axis
    this.axisAt = this.shapes.map(() => new T.Vector3()); // and that axis in the picture
    this.shown = new Uint8Array(n); // whether it is drawn at the time last placed
    this.alive = new Uint8Array(n);
    this.frameAt = new Array(n).fill(null);
    this.anchorAt = new Array(n).fill(null);
    this.headingAt = new Array(n).fill(null);
    this.curveAt = new Array(n).fill(null);
    this.curveIds = new Array(n).fill(null); // the ids of a curve's points at the time placed
    this.frameSlots = new Map(); // a frame's id -> { stamp, frame }: its place, read once at each time
    this.stamp = 0;
    this.asked = this.shapes.map((shape) => ({ entity: shape.entity_id })); // what the reader is asked of each shape's entity
    this.ticks = new Map(); // a curve's material frames at the time, by track
    this.matrix = new T.Matrix4();
    this.hidden = new T.Matrix4().makeScale(0, 0, 0);
    this.position = new T.Vector3();
    this.turn = new T.Quaternion();
    this.align = new T.Quaternion();
    this.flip = new T.Quaternion().setFromAxisAngle(new T.Vector3(1, 0, 0), Math.PI);
    this.size = new T.Vector3();
    this.along = new T.Vector3();
    this.tip = new T.Vector3();
    this.colour = new T.Color();
    this.view = null; // { camera, height }: the screen the scene is drawn on, for its marks' size and its tessellation
    // Colour by value: each shape's colour at the time (linear), whether it has none, and the scratch the scale writes into.
    this.valueColour = this.shapes.map(() => new T.Color());
    this.blankAt = new Uint8Array(n);
    this.rgb = [0, 0, 0];
    this.blankColour = new T.Color(BLANK[dark ? "dark" : "light"][0]);
    this.unplaced = 0;
    this.absent = 0;
    this.setColours(colours);
    if (body) {
      this.group.add(body.group);
      body.attach(this);
    }
  }

  /** How thick a shape is drawn, in the picture's units: what its finish's rings are spaced by. */
  thickness(shape) {
    if (shape.kind === "axes") return shape.length * this.scale * AXIS;
    if (isCurve(shape)) return shape.kind === "tube" ? shape.radius * this.scale : LINE;
    return (shape.radius ?? 0) * this.scale;
  }

  /** The geometry of a form at a level: the unit form's, with the form's own look of each instance beside it. */
  formGeometry(form, level) {
    if (form.geometries[level]) return form.geometries[level];
    const key = `${form.unit}:${level}`;
    if (!this.units.has(key)) this.units.set(key, unitForm(form.unit, level));
    const unit = this.units.get(key), geometry = new T.BufferGeometry();
    if (unit.index) geometry.setIndex(unit.index);
    for (const [name, attribute] of Object.entries(unit.attributes)) geometry.setAttribute(name, attribute);
    geometry.setAttribute("aSpLook", form.look);
    geometry.boundingSphere = unit.boundingSphere;
    form.geometries[level] = geometry;
    return geometry;
  }

  material(finish, vertexColours) {
    const key = `${finish}${vertexColours ? ":tube" : ""}`;
    if (!this.materials.has(key)) this.materials.set(key, finishMaterial(finish, { numbers: this.numbers, vertexColours, dark: this.dark }));
    return this.materials.get(key);
  }

  /** The id the page selects a shape by: its entity's. */
  idOf(shape) {
    return shape ? entityId(this.run.id, shape.entity_id) : null;
  }

  /** The id of the k-th point of a curve shape (its index `i`) at the time last placed, or null where it has none. */
  pointAt(i, k, shape) {
    const ids = this.shown[i] ? this.curveIds[i] : null;
    return k >= 0 && ids && ids[k] !== null && ids[k] !== undefined ? pointId(this.run.id, shape.curve_track_id, ids[k]) : null;
  }

  /**
   * The point of a curve a press on its tube falls on: each ring of the tube stands on one point (a link's half beside
   * it, its joint, its cap), and the face pressed lies between a ring and the next, whose first is `face.a`'s.
   */
  pointOf(sweep, hit) {
    const tube = sweep.tube; // read as it is now: a change of tessellation makes it anew
    if (!hit?.face) return null;
    return this.pointAt(this.shapeIndex.get(sweep.shape.representation_id), tube.ringPoint[Math.floor(hit.face.a / tube.round)], sweep.shape);
  }

  /** The tone of a shape's finish: the colour it is drawn in where nothing colours it by value. */
  toneOf(shape, part = null) {
    const finish = part === "tick" ? "mark" : finishOf(shape); // a faded part keeps the tone of its own finish
    return finish === "mark" ? this.colours.mark : finish === "illustrated" ? this.colours.context : this.colours.simulated;
  }

  setColours(colours) {
    this.colours = colours;
    for (const form of this.forms.values()) {
      form.parts.forEach((item, k) => form.mesh.setColorAt(k, this.toneOf(item.shape, item.part)));
      if (form.mesh.instanceColor) form.mesh.instanceColor.needsUpdate = true;
    }
    for (const mark of this.rings) mark.tint(colours.mark);
    for (const body of this.bodies) body.tint(this.toneOf(body.shape));
    if (this.ghost) this.ghost.instanceColor = this.forms.get("sphere:mark").mesh.instanceColor;
    for (const sweep of this.sweeps) {
      const tone = this.toneOf(sweep.shape);
      for (let k = 0; k < sweep.colours.length; k += 3) tone.toArray(sweep.colours, k);
    }
  }

  /** The page's theme: how the finishes draw their edges, and the look of no value. */
  setTheme(dark) {
    this.dark = dark;
    this.blankColour.set(BLANK[dark ? "dark" : "light"][0]);
    for (const material of this.materials.values()) setTheme(material, dark);
    for (const body of this.bodies) setTheme(body.clear, dark);
  }

  /** The scale that colours the picture, made again for the page's theme (src/lenses/spatial_colour.js). */
  setScale(scale) {
    if (this.colouring) this.colouring.scale = scale;
  }

  /**
   * Colour each shape the quantity covers by its value at the time, read through the reader as the card reads it: the
   * same time, the same side, the same masks. A shape whose entity has no value then (missing, masked, outside what was
   * recorded) is drawn in the look of no value; along a tube, each point's value colours the half of each link beside it.
   */
  paint(time, side) {
    const { run, rgb } = this, { trackId, scale } = this.colouring;
    for (let i = 0; i < this.shapes.length; i += 1) {
      if (!this.covered[i] || !this.shown[i] || isCurve(this.shapes[i])) continue;
      const found = run.sample(trackId, time, side, this.asked[i]);
      const ok = found.value !== undefined && scale.at(found.value, rgb) !== null;
      this.blankAt[i] = ok ? 0 : 1;
      if (ok) this.valueColour[i].setRGB(rgb[0], rgb[1], rgb[2], T.SRGBColorSpace);
    }
    for (const form of this.forms.values()) {
      if (form.finish === "faded") continue;
      let painted = false, looked = false;
      for (let k = 0; k < form.parts.length; k += 1) {
        const item = form.parts[k], i = item.si;
        if (!this.covered[i] || item.part === "tick" || !this.shown[i]) continue;
        const blank = this.blankAt[i];
        if (form.look.getZ(k) !== blank) {
          form.look.setZ(k, blank);
          looked = true;
        }
        // With no value, the colour a mark seen through a part shows is the look of no value's darker grey.
        form.mesh.setColorAt(k, blank ? this.blankColour : this.valueColour[i]);
        painted = true;
      }
      if (painted) form.mesh.instanceColor.needsUpdate = true;
      if (looked) form.look.needsUpdate = true;
    }
    for (let k = 0; k < this.rings.length; k += 1) {
      const i = this.rings[k].index;
      this.rings[k].tint(!this.covered[i] ? this.colours.mark : this.blankAt[i] ? this.blankColour : this.valueColour[i]);
    }
    // A shape's swept form takes its colour, or the look of no value; one the quantity does not cover keeps its tone.
    for (let k = 0; k < this.bodies.length; k += 1) {
      const body = this.bodies[k], i = body.index;
      if (this.covered[i] && this.shown[i]) body.tint(this.blankAt[i] ? null : this.valueColour[i]);
    }
    for (let s = 0; s < this.sweeps.length; s += 1) {
      const sweep = this.sweeps[s], i = this.shapeIndex.get(sweep.shape.representation_id);
      if (!this.covered[i] || !this.shown[i]) continue;
      // A quantity on the curve's points gives each point its own value; one of the curve's entity, the whole tube one.
      const along = this.colouring.along, values = along ? (run.along(trackId, time, side).values ?? null) : null, own = along ? null : run.sample(trackId, time, side, this.asked[i]).value;
      const count = Math.min(this.curveAt[i].length, sweep.most), colour = this.colour;
      for (let p = 0; p < count; p += 1) {
        const value = along ? (values ? values[p] : null) : own;
        const ok = value !== null && value !== undefined && scale.at(value, rgb) !== null;
        sweep.blank[p] = ok ? 0 : 1;
        if (!ok) continue;
        colour.setRGB(rgb[0], rgb[1], rgb[2], T.SRGBColorSpace);
        sweep.colours[p * 3] = colour.r;
        sweep.colours[p * 3 + 1] = colour.g;
        sweep.colours[p * 3 + 2] = colour.b;
      }
    }
  }

  /** How sharply the marks of a frame are drawn (1: followed; 0: only their swept form). */
  setSharpness(frameId, sharp) {
    this.sharp.set(frameId, sharp);
  }

  /**
   * The screen the scene is drawn on (`{ camera, height }`, the height in pixels), or null. A marker is then drawn the
   * same size on the screen at any distance, and each form at the tessellation its largest instance needs there. Returns
   * whether a form's tessellation changed.
   */
  setView(view) {
    this.view = view;
    if (!view) return false;
    const pixels = this.pixelsPerUnit();
    let changed = false;
    for (const form of this.forms.values()) {
      const level = form.finish === "mark" && form.unit === "sphere" ? 1 : levelFor(form.reach * pixels);
      if (level === form.level) continue;
      form.level = level;
      form.mesh.geometry = this.formGeometry(form, level);
      changed = true;
    }
    for (const sweep of this.sweeps) {
      const level = levelFor(sweep.radius * pixels);
      if (level === sweep.tube.level) continue;
      // A tube drawn finer or coarser: its buffers made again for the new tessellation, and written at once.
      sweep.tube.dispose();
      sweep.tube = new TubeSweep(sweep.most, level, ringSpacing(sweep.radius));
      sweep.mesh.geometry = sweep.tube.geometry;
      if (sweep.count) sweep.tube.update(sweep.points, sweep.valid, sweep.count, sweep.radius, sweep.colours, sweep.blank);
      changed = true;
    }
    this.resizeMarks();
    // A body model shows the level of detail its size on the screen asks for.
    if (this.body?.fit(this)) changed = true;
    this.path?.fit(this);
    return changed;
  }

  /**
   * Draw a part's path in this arm (a PathTrail, src/lenses/spatial_path.js), or none (null). The trail is the lens's,
   * kept across scenes: it is placed with the shapes at each time and let go of, not disposed, with the scene.
   */
  setPath(path) {
    if (this.path === (path ?? null)) return;
    if (this.path) this.group.remove(this.path.group);
    this.path = path ?? null;
    if (!this.path) return;
    this.group.add(this.path.group);
    if (this.view) this.path.fit(this);
  }

  /** How many pixels of the screen one of the picture's units covers at a place of the arm (a Vector3 in its group; its middle where none). */
  pixelsPerUnit(place = null) {
    const { camera, height } = this.view;
    this.tip.copy(this.group.position);
    if (place) this.tip.add(place);
    const distance = Math.max(1e-6, camera.position.distanceTo(this.tip));
    return (this.zoom * height) / (2 * distance * Math.tan((camera.fov * Math.PI) / 360));
  }

  /**
   * A marker's radius in the picture at its place: MARKER_PIXELS on the screen, no wider there than the part it marks
   * (`thick`, that part's thinnest shape's radius in the picture, or null), or MARKER_SIZE with no screen given.
   */
  markerSize(place, thick = null) {
    if (!this.view) return MARKER_SIZE;
    const pixels = this.pixelsPerUnit(place);
    return markPixels(thick === null ? null : thick * pixels) / pixels;
  }

  /** Draw every marker again at its size on the screen, where it was placed: the camera moved, and nothing else did. */
  resizeMarks() {
    const form = this.forms.get("sphere:mark");
    if (!form) return;
    let moved = false;
    for (let k = 0; k < form.parts.length; k += 1) {
      const item = form.parts[k];
      if (item.part !== "marker" || !this.shown[item.si] || item.fade <= 0.001) continue;
      this.size.setScalar(this.markerSize(item.at, item.thick) * (0.6 + 0.4 * item.fade));
      form.mesh.setMatrixAt(k, this.matrix.compose(item.at, this.turn.identity(), this.size));
      moved = true;
    }
    if (moved) form.mesh.instanceMatrix.needsUpdate = true;
  }

  /** A frame's place at the time, read once for every shape it holds: its slot is made once and read again at each time. */
  frameOf(id, time, side) {
    let slot = this.frameSlots.get(id);
    if (!slot) this.frameSlots.set(id, (slot = { stamp: -1, frame: null }));
    if (slot.stamp !== this.stamp) {
      slot.frame = this.run.frame(id, time, side);
      slot.stamp = this.stamp;
    }
    return slot.frame;
  }

  /**
   * Place every shape at a time, about `origin` (a point of the world, in the run's length unit). Returns the number of
   * shapes that have no state at the time and are not drawn.
   */
  place(time, side = "at", origin = [0, 0, 0]) {
    const run = this.run, scale = this.scale;
    this.stamp += 1;
    this.ticks.clear();
    let missing = 0, gone = 0;
    // What each shape needs, read once for all its parts: whether it is alive, its frame, its place, its heading, its curve.
    for (let i = 0; i < this.shapes.length; i += 1) {
      const shape = this.shapes[i];
      this.shown[i] = 0;
      this.alive[i] = !run.alive || run.alive(shape.entity_id, time, side) ? 1 : 0;
      if (!this.alive[i]) {
        gone += 1; // an entity outside its life is not there to draw, whatever its arrays hold
        continue;
      }
      const frame = (this.frameAt[i] = this.frameOf(shape.frame_id, time, side));
      this.anchorAt[i] = shape.position_track_id ? (run.vector(shape.position_track_id, time, side, this.asked[i]).value ?? null) : (shape.position ?? ORIGIN);
      this.headingAt[i] = shape.kind === "heading_glyph" ? (run.vector(shape.direction_track_id, time, side, this.asked[i]).value ?? null) : undefined;
      if (isCurve(shape)) {
        const curve = run.curve(shape.curve_track_id, time, side);
        this.curveAt[i] = curve.points ?? null;
        this.curveIds[i] = curve.ids ?? null;
      } else this.curveAt[i] = undefined;
      const has = frame.available && this.anchorAt[i] && this.headingAt[i] !== null && this.curveAt[i] !== null;
      if (!has) {
        missing += 1;
        continue;
      }
      this.shown[i] = 1;
      const anchor = this.anchorAt[i];
      if (isCurve(shape)) {
        const first = this.curveAt[i].find(Boolean);
        if (first) toPicture(frame, first[0], first[1], first[2], origin, scale, this.at[i]);
        else this.shown[i] = 0;
        continue;
      }
      toPicture(frame, anchor[0], anchor[1], anchor[2], origin, scale, this.at[i]);
      if (shape.kind !== "capsule" && shape.kind !== "heading_glyph") continue;
      // The shape's axis in its frame (a capsule's own, a heading's recorded direction), and so its turn and its axis in the picture.
      const heading = this.headingAt[i], q = frame.orientation, along = this.along;
      if (heading) along.set(heading[0], heading[1], heading[2]);
      else if (shape.axis) along.set(shape.axis[0], shape.axis[1], shape.axis[2]);
      else along.set(0, 1, 0);
      this.turnAt[i].set(q[0], q[1], q[2], q[3]).multiply(this.align.setFromUnitVectors(UP, along));
      this.axisAt[i].copy(UP).applyQuaternion(this.turnAt[i]);
    }
    if (this.colouring) this.paint(time, side);
    for (const form of this.forms.values()) {
      const { parts, mesh } = form;
      for (let k = 0; k < parts.length; k += 1) mesh.setMatrixAt(k, this.placePart(parts[k], time, side, origin) ? this.matrix : this.hidden);
      mesh.instanceMatrix.needsUpdate = true;
      mesh.boundingSphere = null; // its instances moved: a press is tested against where they are now
    }
    for (const sweep of this.sweeps) this.placeSweep(sweep, origin);
    this.placeSwept(time, side, origin);
    this.body?.place(time, side, origin, this);
    this.path?.place(time, side, origin, this);
    this.unplaced = missing;
    this.absent = gone; // shapes of entities not alive at the time
    return this.unplaced;
  }

  /** One instance of a part at the time, written into this.matrix; false where it is not drawn. */
  placePart(item, time, side, origin) {
    const i = item.si, shape = item.shape, scale = this.scale;
    if (!this.shown[i]) return false;
    // A shape whose frame turns too far to be followed is drawn as its swept form, which stands solid in its place.
    if (this.bodyOf[i] && !SweptBody.drawn(this.sharp.get(shape.frame_id) ?? 1)) return false;
    const frame = this.frameAt[i], q = frame.orientation;
    const { position, turn, align, size, along } = this;
    if (item.part === "tick") {
      // A material frame's tick: from its point along the frame's own +y, turned as the recorded frame is.
      const curve = this.curveAt[i], a = curve?.[item.k];
      if (!a) return false;
      let frames = this.ticks.get(item.frames);
      if (frames === undefined) this.ticks.set(item.frames, (frames = this.run.materialFrames(item.frames, time, side).orientations ?? null));
      const turned = frames?.[item.k];
      if (!turned) return false;
      // The frame's +y, turned by the point's own frame (q v q* for v = +y): the tick's direction in the curve's frame.
      const x = turned[0], y = turned[1], z = turned[2], w = turned[3];
      const ux = 2 * (x * y - w * z), uy = 1 - 2 * (x * x + z * z), uz = 2 * (y * z + w * x);
      const reachOf = shape.radius * TICK;
      toPicture(frame, a[0] + (ux * reachOf) / 2, a[1] + (uy * reachOf) / 2, a[2] + (uz * reachOf) / 2, origin, scale, position);
      turn.set(q[0], q[1], q[2], q[3]).multiply(align.setFromUnitVectors(UP, along.set(ux, uy, uz).normalize()));
      size.set(shape.radius * scale * 0.3, reachOf * scale, shape.radius * scale * 0.3);
      this.matrix.compose(position, turn, size);
      return true;
    }
    if (item.part === "marker") {
      const fade = this.sharp.get(shape.frame_id) ?? 1;
      item.fade = fade;
      if (fade <= 0.001) return false;
      item.at.copy(this.at[i]);
      size.setScalar(this.markerSize(item.at, item.thick) * (0.6 + 0.4 * fade));
      this.matrix.compose(item.at, turn.identity(), size);
      return true;
    }
    const centre = this.at[i];
    if (item.part === "ball") {
      size.setScalar(shape.radius * scale);
      this.matrix.compose(centre, turn.set(q[0], q[1], q[2], q[3]), size);
      return true;
    }
    if (item.part === "axis" || item.part === "axis-head") {
      // A frame axis: along the frame's own x, y or z.
      along.set(item.axis === 0 ? 1 : 0, item.axis === 1 ? 1 : 0, item.axis === 2 ? 1 : 0);
      turn.set(q[0], q[1], q[2], q[3]).multiply(align.setFromUnitVectors(UP, along));
      along.applyQuaternion(this.align.set(q[0], q[1], q[2], q[3]));
    } else {
      // A capsule's or a heading's parts share the shape's turn and its axis in the picture, worked out once at the time.
      turn.copy(this.turnAt[i]);
      along.copy(this.axisAt[i]);
    }
    const r = shape.radius ?? 0, half = (shape.length ?? 0) / 2;
    // How far along the axis the part's own origin stands from the shape's place, in the run's length unit, and its size.
    let offset = 0;
    if (item.part === "shaft") size.set(r * scale, shape.length * scale, r * scale);
    else if (item.part === "cap" || item.part === "tail" || item.part === "head") {
      // A capsule's two ends; a heading's tail behind and its head ahead, the head's back where its rod stops.
      offset = item.end * half;
      size.setScalar(r * scale);
    } else if (item.part === "rod") {
      // From the tail to the head's back.
      const length = shape.length - HEAD_BACK * r;
      if (!(length > 0)) return false;
      offset = -half + length / 2;
      size.set(r * scale, length * scale, r * scale);
    } else if (item.part === "axis") {
      // An axis from the shape's place to its length: its rod up to its head's back, and its head, whose tip is at the length.
      const thick = shape.length * AXIS, length = shape.length - (HEAD_BACK + NOSE) * thick;
      offset = length / 2;
      size.set(thick * scale, length * scale, thick * scale);
    } else if (item.part === "axis-head") {
      const thick = shape.length * AXIS;
      offset = shape.length - NOSE * thick;
      size.setScalar(thick * scale);
    }
    if (item.end === -1) turn.multiply(this.flip); // the half that faces back along the axis
    // The part's own origin: the shape's place in the picture, moved along its axis there.
    position.copy(along).multiplyScalar(offset * scale).add(centre);
    this.matrix.compose(position, turn, size);
    return true;
  }

  /** A curve's tube at the time: through the recorded points of the epoch the time lies in, in the picture. */
  placeSweep(sweep, origin) {
    const i = this.shapeIndex.get(sweep.shape.representation_id);
    const curve = this.shown[i] ? this.curveAt[i] : null;
    if (!curve) {
      sweep.count = 0;
      sweep.mesh.visible = false;
      return;
    }
    const frame = this.frameAt[i], count = Math.min(curve.length, sweep.most);
    for (let k = 0; k < count; k += 1) {
      const point = curve[k];
      sweep.valid[k] = point ? 1 : 0; // a point this epoch has not, or one that is missing: nothing is drawn to it
      if (!point) continue;
      toPicture(frame, point[0], point[1], point[2], origin, this.scale, this.position);
      sweep.points[k * 3] = this.position.x;
      sweep.points[k * 3 + 1] = this.position.y;
      sweep.points[k * 3 + 2] = this.position.z;
    }
    sweep.count = count;
    sweep.mesh.visible = sweep.tube.update(sweep.points, sweep.valid, count, sweep.radius, sweep.colours, sweep.blank) > 0;
  }

  /**
   * The swept forms of the parts of turning frames, where a frame turns too far in one drawn frame to be followed: each
   * in the mount's own coordinates, which do not turn, about the axis. A part that is not drawn has none.
   */
  placeSwept(time, side, origin) {
    for (let k = 0; k < this.rings.length; k += 1) this.placeForm(this.rings[k], time, side, origin);
    for (let k = 0; k < this.bodies.length; k += 1) this.placeForm(this.bodies[k], time, side, origin);
  }

  /** One swept form at the time: shown by its frame's sharpness where its part is drawn, about the mount in its parent frame. */
  placeForm(form, time, side, origin) {
    const sharp = this.sharp.get(form.frame) ?? 1;
    const parent = this.frameOf(this.run.frames.get(form.frame).frame.parent_frame_id, time, side);
    form.show(sharp, parent.available && this.shown[form.index] === 1);
    if (!form.mesh.visible) return;
    const m = form.attachment.mount.position;
    toPicture(parent, m[0], m[1], m[2], origin, this.scale, this.position);
    form.place(this.position, parent.orientation, this.scale, this);
  }

  /** A shape's place in the picture at the time last placed, or null where it is not drawn. */
  placeOf(representationId) {
    const i = this.shapeIndex.get(representationId);
    return i !== undefined && this.shown[i] ? this.at[i] : null;
  }

  /** The shapes drawn at the time last placed, by id, with their places in the picture. */
  get placed() {
    return new Map(this.shapes.flatMap((shape, i) => (this.shown[i] ? [[shape.representation_id, this.at[i]]] : [])));
  }

  dispose() {
    // A body model is its arm's, not this scene's: it is let go of here and kept for the scene made next.
    if (this.body) this.group.remove(this.body.group);
    if (this.path) this.group.remove(this.path.group); // the lens's, as the body model is
    for (const form of this.forms.values()) {
      for (const geometry of form.geometries) geometry?.dispose();
      form.mesh.dispose();
    }
    for (const geometry of this.units.values()) geometry.dispose();
    this.ghost?.material.dispose();
    this.ghost?.dispose();
    for (const material of this.materials.values()) material.dispose();
    for (const sweep of this.sweeps) sweep.tube.dispose();
    for (const form of [...this.rings, ...this.bodies]) form.dispose();
  }
}
