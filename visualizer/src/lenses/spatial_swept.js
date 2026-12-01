// The swept forms of the spatial replay's view (src/lenses/spatial_scene.js; docs/spatial_replay_v2/SPECIFICATION.md,
// section 13.4): what is drawn in a part's place on a frame a recorded angle turns, where the frame turns so far in one
// drawn frame that the part could not be followed, or could seem to stand still or turn back.
//
//   SweptForm   what the two share: the turn's axis in its mount, and its place about that axis at a time, in the
//               mount's own coordinates, which do not turn
//   SweptMark   a mark's: a ring about the axis through the mark, shown as the mark fades
//   SweptBody   a shape's: the body of revolution the shape fills as it turns about the axis (spatial_forms.js), in the
//               shape's own finish and tone, so that an illustration stays an illustration. It is clear while the part
//               is still drawn, and solid in its place once the part is not
//
// The rule that says how sharply a frame's parts are drawn is the lens's (sharpness, from the recorded angle swept over
// the stretch of the run a drawn frame covers); here it is only obeyed. A shape that is already the same all the way
// round the axis has no swept form: it shows nothing that could turn. Each form is made once with its scene.

import * as T from "../three.js";
import { apply } from "../spatial/math.js";
import { axialOutline, revolvedForm, sweptOutline } from "./spatial_forms.js";

const SHARP = 0.999; // above this, a frame's parts are drawn as they are, and no swept form is shown
const SOLID = 0.001; // below this, a shape is not drawn, and its swept form stands in its place, solid
const ROUND = 64; // segments of a body of revolution about its axis

/** The swept form of a part on a frame turned by a phase: its axis and its mount, and where it stands at a time. */
class SweptForm {
  /** `local` is the axis of the form's own geometry; `height` how far along the turn's axis it stands from the mount. */
  constructor(shape, index, attachment, mesh, local, height) {
    this.shape = shape;
    this.index = index; // the shape's place in its scene's list
    this.frame = shape.frame_id;
    this.attachment = attachment;
    this.axis = new T.Vector3(...attachment.axis_in_mount);
    this.mount = new T.Quaternion(...attachment.mount.orientation);
    this.mesh = mesh;
    this.local = local;
    this.height = height;
  }

  /**
   * Stand it about the turn's axis at a time: `at` is the mount's origin in the picture, `parent` the orientation of the
   * frame the mount is in, `scale` the picture's units for one of the run's; `scratch` holds what it may write into.
   */
  place(at, parent, scale, scratch) {
    const { turn, along, align } = scratch;
    turn.set(parent[0], parent[1], parent[2], parent[3]).multiply(this.mount);
    along.copy(this.axis).multiplyScalar(this.height).applyQuaternion(turn);
    this.mesh.position.set(at.x + along.x * scale, at.y + along.y * scale, at.z + along.z * scale);
    this.mesh.quaternion.copy(turn).multiply(align.setFromUnitVectors(this.local, this.axis));
  }

  dispose() {
    this.mesh.geometry.dispose();
  }
}

/** A mark's swept form: a ring about the axis through where the mark goes, faint, as the mark fades and shrinks. */
export class SweptMark extends SweptForm {
  /** The ring of a mark, or null where the mark is on the axis and does not move as the frame turns. */
  static of(shape, index, attachment, scale, thickness) {
    // The mark's place in the mount's coordinates at phase zero, split along the axis and across it.
    const axis = attachment.axis_in_mount, rest = apply(attachment.rest, shape.position);
    const along = rest[0] * axis[0] + rest[1] * axis[1] + rest[2] * axis[2];
    const radius = Math.hypot(rest[0] - along * axis[0], rest[1] - along * axis[1], rest[2] - along * axis[2]);
    if (!(radius > 0)) return null;
    const ring = new T.Mesh(new T.TorusGeometry(radius * scale, thickness, 10, 96), new T.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, toneMapped: false }));
    ring.visible = false;
    ring.material.userData.noContact = true;
    return new SweptMark(shape, index, attachment, ring, new T.Vector3(0, 0, 1), along); // a torus lies about its own +z
  }

  get ring() {
    return this.mesh;
  }

  show(sharp, drawn) {
    this.mesh.visible = drawn && sharp < SHARP;
    this.mesh.material.opacity = 0.75 * (1 - sharp);
  }

  tint(colour) {
    this.mesh.material.color.copy(colour);
  }

  dispose() {
    super.dispose();
    this.mesh.material.dispose();
  }
}

/** The round pieces a shape is made of, in its frame: each { a, b, radius }, a segment and its radius. Null for a shape with none. */
function piecesOf(shape, arrow) {
  const c = shape.position ?? [0, 0, 0], plus = (p, d, k) => [p[0] + d[0] * k, p[1] + d[1] * k, p[2] + d[2] * k];
  if (shape.kind === "sphere") return [{ a: c, b: c, radius: shape.radius }];
  if (shape.kind === "capsule") return [{ a: plus(c, shape.axis, -shape.length / 2), b: plus(c, shape.axis, shape.length / 2), radius: shape.radius }];
  if (shape.kind === "axes") {
    // Each arrow: its rod, as thick as it is drawn, and its head, as wide as its back, out to its tip.
    const { thick, head, back } = arrow(shape.length);
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]].flatMap((e) => [{ a: c, b: plus(c, e, shape.length - back), radius: thick }, { a: plus(c, e, shape.length - back), b: plus(c, e, shape.length - head), radius: head }]);
  }
  return null; // a heading's form in its frame is recorded at each time; a mark's swept form is its ring
}

/**
 * A shape's swept form: the body of revolution its round pieces fill as the frame turns about the axis, at the
 * picture's scale. Its material is the shape's finish with its colour in its vertices: `solid`, the scene's own, drawn
 * and shadowed as the shape is; and `clear`, its own, see-through, for while the shape is still drawn inside it.
 */
export class SweptBody extends SweptForm {
  /** The body of a shape, or null where it has no round pieces or each of them already lies on the axis. */
  static of(shape, index, attachment, scale, { solid, clear, spacing, arrow }) {
    const pieces = piecesOf(shape, arrow);
    if (!pieces) return null;
    const axis = attachment.axis_in_mount;
    const outlines = pieces.map((piece) => sweptOutline(apply(attachment.rest, piece.a), apply(attachment.rest, piece.b), piece.radius, axis));
    if (outlines.every((outline) => outline === null)) return null;
    // A piece on the axis is its own swept form: its outline is the piece's, turned.
    const loops = outlines.map((outline, k) => outline ?? onAxis(pieces[k], attachment, axis)).map((loop) => Object.assign(loop.map(([r, h]) => [r * scale, h * scale]), { open: Boolean(loop.open) }));
    // Its geometry is made the first time it is shown, once: most runs never turn a part that fast.
    const mesh = new T.Mesh(new T.BufferGeometry(), solid);
    mesh.visible = false;
    mesh.frustumCulled = false;
    mesh.castShadow = mesh.receiveShadow = solid.userData.finish !== "faded";
    return new SweptBody(shape, index, attachment, mesh, new T.Vector3(0, 1, 0), 0, { solid, clear, loops, spacing });
  }

  constructor(shape, index, attachment, mesh, local, height, { solid, clear, loops, spacing }) {
    super(shape, index, attachment, mesh, local, height);
    this.solid = solid;
    this.clear = clear;
    this.loops = loops;
    this.spacing = spacing;
    this.made = false;
    this.casts = solid.userData.finish !== "faded";
    this.glass = clear.opacity; // a faded finish is glass already: it stays as faint
    this.wanted = new T.Color(1, 1, 1); // the colour it is to have (linear), or none for the look of no value
    this.wantBlank = 0;
    this.colour = new T.Color(-1, -1, -1); // the colour last written, and whether it was the look of no value
    this.blank = -1;
  }

  /** Its geometry, made where it is not yet: the body of revolution of its outlines, in its colour. */
  ensure() {
    if (!this.made) {
      this.mesh.geometry.dispose();
      this.mesh.geometry = revolvedForm(this.loops, ROUND, this.spacing);
      this.made = true;
      this.write();
    }
    return this.mesh.geometry;
  }

  /** Whether the shape itself is drawn at this sharpness: not once its swept form stands solid in its place. */
  static drawn(sharp) {
    return sharp > SOLID;
  }

  /** Shown where the part is drawn and its frame turns too far to be followed: clear over the part, then solid in its place. */
  show(sharp, drawn) {
    const on = drawn && sharp < SHARP, solid = !on || sharp <= SOLID; // hidden, it rests as the solid form
    if (on) this.ensure();
    this.mesh.visible = on;
    this.mesh.material = solid ? this.solid : this.clear;
    if (!solid) this.clear.opacity = this.glass * (1 - sharp);
    this.mesh.castShadow = this.mesh.receiveShadow = solid && this.casts;
  }

  /** Its colour (linear), or null for the look of no value: written into its vertices where it changed, once they are made. */
  tint(colour) {
    this.wantBlank = colour ? 0 : 1;
    if (colour) this.wanted.copy(colour);
    if (this.made) this.write();
  }

  write() {
    const geometry = this.mesh.geometry, blank = this.wantBlank, colour = blank ? null : this.wanted;
    if (blank !== this.blank) {
      const look = geometry.attributes.aSpLook;
      for (let v = 0; v < look.count; v += 1) look.array[v * 4 + 2] = blank;
      look.needsUpdate = true;
      this.blank = blank;
    }
    if (colour && !colour.equals(this.colour)) {
      const tones = geometry.attributes.color;
      for (let v = 0; v < tones.count; v += 1) colour.toArray(tones.array, v * 3);
      tones.needsUpdate = true;
      this.colour.copy(colour);
    }
  }

  dispose() {
    super.dispose();
    this.clear.dispose();
  }
}

/** The outline of a piece that lies on the axis: the piece itself, which turning leaves where it is. */
function onAxis(piece, attachment, axis) {
  const dot = (p) => p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2];
  const ha = dot(apply(attachment.rest, piece.a)), hb = dot(apply(attachment.rest, piece.b));
  return axialOutline(Math.min(ha, hb), Math.max(ha, hb), piece.radius);
}
