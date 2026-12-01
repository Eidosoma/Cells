// What one run of a spatial replay looks like at a time: its shapes, each placed by the frame it sits in
// (docs/spatial_replay_v2/SPECIFICATION.md, sections 7, 8.1 and 13.3).
//
// It draws what the package declares and nothing else. Every shape is one or more instances of two shared meshes (a
// sphere and a cylinder), so that a scene of many entities is still two draw calls: a capsule is a cylinder with a
// sphere at each end, a marker a small sphere, a heading a rod with a round nose. A frame's place comes from the reader
// (src/spatial/package.js) in 64-bit numbers; the scene is drawn about a local origin, so that a small part on a body
// far from the run's origin keeps its precision on the graphics card. A shape whose frame, place or heading has no
// state at the time is not drawn, and neither is the shape of an entity outside its life.
//
// A curve is drawn from its recorded points and nothing smoother (section 8.2): a straight link between each two
// neighbouring points and a round joint at each point. Nothing is drawn to or from a point that is missing, and the
// points of one topology epoch are never joined to those of another, since the reader gives one epoch's at a time.
//
// A heading is drawn as a shape that is the same all the way round its own axis: a run that records where a thing
// points and not how it is turned about that line gets no mark that could seem to show a turn (section 7.3).
//
// It names no species and no model: a package's own words are all the words it shows.

import * as T from "../three.js";
import { apply, rotate } from "../spatial/math.js";

const UP = new T.Vector3(0, 1, 0); // the cylinder's own axis
const MARKER_SIZE = 0.16; // a marker's radius in the picture: a point has no size in the run
const NOSE = 1.6; // a heading's nose, in the rod's radii: which end it points with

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
const LINE = 0.045; // a polyline's thickness in the picture: a line has no width in the run
const TICK = 3; // a material frame's tick, in the tube's radii: it points along the frame's own +y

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

export class ArmScene {
  /**
   * `run` is an opened RunView; `scale` the picture's units for one of the run's length units; `colours` gives
   * { simulated, context, mark } as three.js colours. The scene's root is `group`.
   */
  constructor(run, { scale, colours }) {
    this.run = run;
    this.scale = scale;
    this.group = new T.Group();
    this.shapes = [...run.shapes.values()];
    // Each instance: which shape it draws, as which part (a capsule has three), in which of the two meshes.
    this.parts = { sphere: [], cylinder: [] };
    for (const shape of this.shapes) {
      if (shape.kind === "sphere") this.parts.sphere.push({ shape, part: "ball" });
      else if (shape.kind === "marker") this.parts.sphere.push({ shape, part: "marker" });
      else if (shape.kind === "capsule") {
        this.parts.cylinder.push({ shape, part: "shaft" });
        this.parts.sphere.push({ shape, part: "cap", end: 1 }, { shape, part: "cap", end: -1 });
      } else if (shape.kind === "heading_glyph") {
        this.parts.cylinder.push({ shape, part: "rod" });
        this.parts.sphere.push({ shape, part: "nose", end: 1 }, { shape, part: "tail", end: -1 });
      } else if (isCurve(shape)) {
        const most = mostPoints(run, shape);
        for (let k = 0; k + 1 < most; k += 1) this.parts.cylinder.push({ shape, part: "link", k });
        for (let k = 0; k < most; k += 1) this.parts.sphere.push({ shape, part: "joint", k });
        // Where the curve's material frames are recorded, a tube carries a tick at each point: how the material is turned there.
        const frames = shape.kind === "tube" ? framesOf(run, shape.curve_track_id) : null;
        if (frames) for (let k = 0; k < most; k += 1) this.parts.cylinder.push({ shape, part: "tick", k, frames });
      } else if (shape.kind === "axes") for (const axis of [0, 1, 2]) this.parts.cylinder.push({ shape, part: "axis", axis });
    }
    const material = () => new T.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05, transparent: true });
    this.meshes = {
      sphere: new T.InstancedMesh(new T.SphereGeometry(1, 28, 18), material(), Math.max(1, this.parts.sphere.length)),
      cylinder: new T.InstancedMesh(new T.CylinderGeometry(1, 1, 1, 24, 1, false), material(), Math.max(1, this.parts.cylinder.length)),
    };
    for (const [kind, mesh] of Object.entries(this.meshes)) {
      mesh.count = this.parts[kind].length;
      mesh.frustumCulled = false; // instances move every frame; the bounds of the first frame would cull them wrongly
      mesh.userData.pick = (hit) => (hit.instanceId == null ? null : this.idOf(this.parts[kind][hit.instanceId]?.shape));
      this.group.add(mesh);
    }
    // The swept form of a mark on a frame that a recorded phase turns: a ring about the axis, shown in the mark's place
    // when the frame turns too far in one drawn frame for the mark to be followed (section 13.4).
    this.rings = [];
    for (const shape of this.shapes) {
      const attachment = run.frames.get(shape.frame_id)?.frame.phase_attachment;
      if (shape.kind !== "marker" || !attachment) continue;
      // The mark's place in the mount's coordinates at phase zero, split along the axis and across it.
      const axis = attachment.axis_in_mount, rest = apply(attachment.rest, shape.position);
      const along = rest[0] * axis[0] + rest[1] * axis[1] + rest[2] * axis[2];
      const radius = Math.hypot(rest[0] - along * axis[0], rest[1] - along * axis[1], rest[2] - along * axis[2]);
      if (!(radius > 0)) continue; // a mark on the axis does not move as the frame turns
      const ring = new T.Mesh(new T.TorusGeometry(radius * scale, MARKER_SIZE * 0.45, 8, 72), new T.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false }));
      ring.visible = false;
      ring.userData.pick = () => this.idOf(shape);
      this.rings.push({ ring, shape, frame: shape.frame_id, attachment, along });
      this.group.add(ring);
    }
    this.sharp = new Map(); // frame id -> how sharply its marks are drawn, 0 to 1
    this.placed = new Map(); // shape id -> its place in the picture, for labels and the camera
    this.unplaced = 0;
    this.setColours(colours);
  }

  /** The id the page selects a shape by: its entity's. */
  idOf(shape) {
    return shape ? `spatial:${this.run.id}:${shape.entity_id}` : null;
  }

  setColours(colours) {
    this.colours = colours;
    for (const [kind, mesh] of Object.entries(this.meshes)) {
      this.parts[kind].forEach((item, k) => mesh.setColorAt(k, item.part === "marker" || item.part === "tick" ? colours.mark : item.shape.origin?.kind === "illustrative" ? colours.context : colours.simulated));
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
    for (const { ring } of this.rings) ring.material.color.copy(colours.mark);
  }

  /** How sharply the marks of a frame are drawn (1: followed; 0: only their swept form). */
  setSharpness(frameId, sharp) {
    this.sharp.set(frameId, sharp);
  }

  /**
   * Place every shape at a time, about `origin` (a point of the world, in the run's length unit). Returns the number of
   * shapes that have no state at the time and are not drawn.
   */
  place(time, side = "at", origin = [0, 0, 0]) {
    const run = this.run, scale = this.scale;
    const frames = new Map();
    const frameOf = (id) => frames.get(id) ?? (frames.set(id, run.frame(id, time, side)), frames.get(id));
    const matrix = new T.Matrix4(), position = new T.Vector3(), turn = new T.Quaternion(), size = new T.Vector3(), align = new T.Quaternion();
    const hidden = new T.Matrix4().makeScale(0, 0, 0);
    this.placed.clear();
    const missing = new Set(), gone = new Set();
    // Where each shape sits and, for a heading, where it points, read once for all its parts.
    const places = new Map();
    const placeOfShape = (shape) => {
      if (!places.has(shape)) places.set(shape, { anchor: anchorOf(run, shape, time, side), heading: shape.kind === "heading_glyph" ? (run.vector(shape.direction_track_id, time, side, { entity: shape.entity_id }).value ?? null) : undefined, curve: isCurve(shape) ? (run.curve(shape.curve_track_id, time, side).points ?? null) : undefined });
      return places.get(shape);
    };
    // A curve's material frames at the time, read once for all its ticks: [x, y, z, w] for each point, or null.
    const turns = new Map();
    const framesAt = (trackId) => turns.get(trackId) ?? (turns.set(trackId, run.materialFrames(trackId, time, side).orientations ?? null), turns.get(trackId));
    for (const [kind, mesh] of Object.entries(this.meshes)) {
      this.parts[kind].forEach((item, k) => {
        const shape = item.shape, frame = frameOf(shape.frame_id);
        const fade = item.part === "marker" ? (this.sharp.get(shape.frame_id) ?? 1) : 1;
        // An entity outside its life is not there to draw, whatever its arrays hold.
        if (run.alive && !run.alive(shape.entity_id, time, side)) {
          gone.add(shape.representation_id);
          mesh.setMatrixAt(k, hidden);
          return;
        }
        const { anchor, heading, curve } = placeOfShape(shape);
        if (item.part === "tick") {
          // A material frame's tick: from its point along the frame's own +y, turned as the recorded frame is.
          const turned = curve?.[item.k] ? (framesAt(item.frames)?.[item.k] ?? null) : null;
          if (!frame.available || !turned) return void mesh.setMatrixAt(k, hidden);
          const along = rotate(turned, [0, 1, 0]), reach_ = shape.radius * TICK, a = curve[item.k];
          const middle = apply(frame, [a[0] + (along[0] * reach_) / 2, a[1] + (along[1] * reach_) / 2, a[2] + (along[2] * reach_) / 2]);
          position.set((middle[0] - origin[0]) * scale, (middle[1] - origin[1]) * scale, (middle[2] - origin[2]) * scale);
          turn.set(...frame.orientation).multiply(align.setFromUnitVectors(UP, new T.Vector3(...along)));
          size.set(shape.radius * scale * 0.3, reach_ * scale, shape.radius * scale * 0.3);
          return void mesh.setMatrixAt(k, matrix.compose(position, turn, size));
        }
        if (item.part === "link" || item.part === "joint") {
          // A curve's link or joint: from the recorded points of the epoch the time lies in.
          if (!frame.available || !curve) {
            missing.add(shape.representation_id);
            mesh.setMatrixAt(k, hidden);
            return;
          }
          const a = curve[item.k] ?? null, b = item.part === "link" ? (curve[item.k + 1] ?? null) : a;
          if (!a || !b) return void mesh.setMatrixAt(k, hidden); // a point this epoch has not, or one that is missing: nothing is drawn to it
          const thick = shape.kind === "tube" ? shape.radius * scale : LINE;
          const middle = apply(frame, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]);
          position.set((middle[0] - origin[0]) * scale, (middle[1] - origin[1]) * scale, (middle[2] - origin[2]) * scale);
          turn.set(...frame.orientation);
          if (item.part === "link") {
            const length = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
            if (!(length > 0)) return void mesh.setMatrixAt(k, hidden);
            turn.multiply(align.setFromUnitVectors(UP, new T.Vector3((b[0] - a[0]) / length, (b[1] - a[1]) / length, (b[2] - a[2]) / length)));
            size.set(thick, length * scale, thick);
          } else size.setScalar(thick);
          mesh.setMatrixAt(k, matrix.compose(position, turn, size));
          if (item.part === "joint" && !this.placed.has(shape.representation_id)) this.placed.set(shape.representation_id, position.clone()); // its first point that is there
          return;
        }
        if (!frame.available || !anchor || heading === null || fade <= 0.001) {
          if (!frame.available || !anchor || heading === null) missing.add(shape.representation_id);
          mesh.setMatrixAt(k, hidden);
          return;
        }
        // The part's centre in the frame's coordinates, then in the world, then about the picture's origin.
        const axis = heading ?? shape.axis ?? [0, 1, 0], centre = [...anchor];
        if (item.part === "cap" || item.part === "nose" || item.part === "tail") for (let n = 0; n < 3; n += 1) centre[n] += (item.end * axis[n] * shape.length) / 2;
        if (item.part === "axis") centre[item.axis] += shape.length / 2;
        const world = apply(frame, centre);
        position.set((world[0] - origin[0]) * scale, (world[1] - origin[1]) * scale, (world[2] - origin[2]) * scale);
        turn.set(...frame.orientation);
        if (item.part === "shaft" || item.part === "axis" || item.part === "rod") {
          // The cylinder's own axis is +y: it is turned onto the shape's axis in the frame, then with the frame.
          const along = item.part === "axis" ? [0, 1, 2].map((n) => (n === item.axis ? 1 : 0)) : axis;
          align.setFromUnitVectors(UP, new T.Vector3(...along));
          turn.multiply(align);
          const radius = item.part === "axis" ? MARKER_SIZE * 0.25 : shape.radius * scale;
          size.set(radius, shape.length * scale, radius);
        } else if (item.part === "marker") size.setScalar(MARKER_SIZE * (0.6 + 0.4 * fade));
        else size.setScalar(shape.radius * scale * (item.part === "nose" ? NOSE : 1));
        mesh.setMatrixAt(k, matrix.compose(position, turn, size));
        if (!["cap", "nose", "tail"].includes(item.part) || (item.part === "cap" && item.end === 1 && shape.kind !== "capsule")) this.placed.set(shape.representation_id, position.clone());
      });
      mesh.instanceMatrix.needsUpdate = true;
    }
    for (const { ring, frame, attachment, along } of this.rings) {
      const sharp = this.sharp.get(frame) ?? 1;
      const parent = frameOf(run.frames.get(frame).frame.parent_frame_id);
      ring.visible = parent.available && sharp < 0.999;
      if (!ring.visible) continue;
      // The ring lies in the mount's own coordinates, which do not turn: about the axis, at the mark's height along it.
      const mount = { position: apply(parent, attachment.mount.position), orientation: null };
      const q = new T.Quaternion(...parent.orientation).multiply(new T.Quaternion(...attachment.mount.orientation));
      const axis = attachment.axis_in_mount, centre = rotate([q.x, q.y, q.z, q.w], [axis[0] * along, axis[1] * along, axis[2] * along]);
      ring.position.set((mount.position[0] + centre[0] - origin[0]) * scale, (mount.position[1] + centre[1] - origin[1]) * scale, (mount.position[2] + centre[2] - origin[2]) * scale);
      ring.quaternion.copy(q).multiply(align.setFromUnitVectors(new T.Vector3(0, 0, 1), new T.Vector3(...axis))); // a torus lies about its own +z
      ring.material.opacity = 0.75 * (1 - sharp);
    }
    this.unplaced = missing.size;
    this.absent = gone.size; // shapes of entities not alive at the time
    return this.unplaced;
  }

  /** A shape's place in the picture at the time last placed, or null where it is not drawn. */
  placeOf(representationId) {
    return this.placed.get(representationId) ?? null;
  }

  dispose() {
    for (const mesh of Object.values(this.meshes)) {
      mesh.geometry.dispose();
      mesh.material.dispose();
      mesh.dispose();
    }
    for (const { ring } of this.rings) {
      ring.geometry.dispose();
      ring.material.dispose();
    }
  }
}
