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
import { axialOutline, hullOutline, revolvedForm, sweptOutline } from "./spatial_forms.js";

const SHARP = 0.999; // above this, a frame's parts are drawn as they are, and no swept form is shown
const SOLID = 0.001; // below this, a shape is not drawn, and its swept form stands in its place, solid
const ROUND = 32; // segments of a body of revolution about its axis (64 before: 10,240 triangles a body, 1.6 million a frame for 160 parts)
/** The bodies of revolution made, by their outlines: each made once, its places and triangles shared by every body of those outlines. */
const SHARED = new Map();
/** The tori of the marks' rings, by their size: each made once, shared by every ring of that size. */
const TORI = new Map();

/** The swept form of a part on a frame turned by a phase: its axis and its mount, and where it stands at a time. */
class SweptForm {
  /**
   * `local` is the axis of the form's own geometry; `height` how far along the turn's axis it stands from the mount, which
   * its owner may set before each placing (a body model's part sweeps from where its thread begins: spatial_body.js).
   */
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
    // The turn of its own geometry's axis onto the turn's axis: the same at every placing, worked out once.
    this.align = new T.Quaternion().setFromUnitVectors(local, this.axis);
  }

  /**
   * Stand it about the turn's axis at a time: `at` is the mount's origin in the picture, `parent` the orientation of the
   * frame the mount is in, `scale` the picture's units for one of the run's; `scratch` holds what it may write into.
   */
  place(at, parent, scale, scratch) {
    const { turn, along } = scratch;
    turn.set(parent[0], parent[1], parent[2], parent[3]).multiply(this.mount);
    along.copy(this.axis).multiplyScalar(this.height).applyQuaternion(turn);
    this.mesh.position.set(at.x + along.x * scale, at.y + along.y * scale, at.z + along.z * scale);
    this.mesh.quaternion.copy(turn).multiply(this.align);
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
    // One torus for every ring of its size (the marks of many like bodies), made once.
    const key = `${radius * scale}|${thickness}`;
    if (!TORI.has(key)) {
      TORI.set(key, new T.TorusGeometry(radius * scale, thickness, 6, 48));
      if (TORI.size > 64) TORI.delete(TORI.keys().next().value);
    }
    const ring = new T.Mesh(TORI.get(key), new T.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, toneMapped: false }));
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

/**
 * A shape's swept form: the body of revolution its pieces fill as the frame turns about the axis, at the picture's
 * scale. The pieces are its kind's (spatial_kinds.js, `pieces`): each a round one, { a, b, radius } in its frame, a
 * segment and its radius, or a convex one, { triangles }, the triangles of its surface. Its material is the shape's
 * finish with its colour in its vertices: `solid`, the scene's own, drawn and shadowed as the shape is (glass, casting
 * no shadow, for a see-through shape); and `clear`, its own, see-through, for while the shape is still drawn inside it.
 */
export class SweptBody extends SweptForm {
  /**
   * The body of a shape, or null where it has no pieces or each of them is a round piece that already lies on the axis.
   * A piece is round ({ a, b, radius }) or a convex solid given by its surface's triangles in the shape's frame
   * ({ triangles }: spatial_forms.js, hullOutline).
   */
  static of(shape, index, attachment, scale, { pieces, solid, clear, spacing }) {
    if (!pieces) return null;
    const axis = attachment.axis_in_mount, rest = attachment.rest;
    const outlines = pieces.map((piece) => (piece.triangles ? hullOutline(restOf(piece.triangles, rest), axis) : sweptOutline(apply(rest, piece.a), apply(rest, piece.b), piece.radius, axis, piece.rows)));
    if (outlines.every((outline) => outline === null)) return null;
    // A piece on the axis is its own swept form: its outline is the piece's, turned.
    const loops = outlines.map((outline, k) => outline ?? onAxis(pieces[k], attachment, axis)).map((loop) => Object.assign(loop.map(([r, h]) => [r * scale, h * scale]), { open: Boolean(loop.open) }));
    // Its geometry is made the first time it is shown, once: most runs never turn a part that fast.
    const mesh = new T.Mesh(new T.BufferGeometry(), solid);
    mesh.visible = false;
    mesh.frustumCulled = false;
    mesh.castShadow = mesh.receiveShadow = !solid.transparent; // glass, faint or see-through, casts no shadow
    return new SweptBody(shape, index, attachment, mesh, new T.Vector3(0, 1, 0), 0, { solid, clear, loops, spacing });
  }

  constructor(shape, index, attachment, mesh, local, height, { solid, clear, loops, spacing }) {
    super(shape, index, attachment, mesh, local, height);
    this.solid = solid;
    this.clear = clear;
    this.loops = loops;
    this.spacing = spacing;
    this.made = false;
    this.casts = !solid.transparent;
    this.glass = clear.opacity; // a faded finish is glass already: it stays as faint
    this.wanted = new T.Color(1, 1, 1); // the colour it is to have (linear), or none for the look of no value
    this.wantBlank = 0;
    this.colour = new T.Color(-1, -1, -1); // the colour last written, and whether it was the look of no value
    this.blank = -1;
  }

  /**
   * Its geometry, made where it is not yet: the body of revolution of its outlines, in its colour. Bodies of the same
   * outlines (a part of each of many like bodies) share its places, normals and triangles, made once (SHARED); each has
   * its own colour and look, which it writes.
   */
  ensure() {
    if (!this.made) {
      const key = `${ROUND}|${this.spacing}|${JSON.stringify(this.loops)}|${this.loops.map((loop) => (loop.open ? 1 : 0)).join("")}`;
      let made = SHARED.get(key);
      if (!made) {
        made = revolvedForm(this.loops, ROUND, this.spacing);
        SHARED.set(key, made);
        if (SHARED.size > 64) SHARED.delete(SHARED.keys().next().value); // the oldest let go: its bodies keep what they share
      }
      const geometry = new T.BufferGeometry();
      for (const name of ["position", "normal"]) geometry.setAttribute(name, made.attributes[name]);
      geometry.setAttribute("color", new T.BufferAttribute(new Float32Array(made.attributes.color.array.length).fill(1), 3).setUsage(T.DynamicDrawUsage));
      geometry.setAttribute("aSpLook", new T.BufferAttribute(made.attributes.aSpLook.array.slice(), 4).setUsage(T.DynamicDrawUsage));
      geometry.setIndex(made.index);
      geometry.boundingSphere = made.boundingSphere;
      this.mesh.geometry.dispose();
      this.mesh.geometry = geometry;
      this.base = made; // what it shares with every body of its outlines: a batch of them draws this one geometry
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
    if (on) {
      this.ensure();
      this.write(); // its colour as last asked, written as it is shown (tint): nothing where it is written already
    }
    this.mesh.visible = on;
    this.mesh.material = solid ? this.solid : this.clear;
    if (!solid) this.clear.opacity = this.glass * (1 - sharp);
    this.mesh.castShadow = this.mesh.receiveShadow = solid && this.casts;
  }

  /**
   * Its colour (linear), or null for the look of no value: written into its vertices where it changed, while it is shown;
   * a form not shown keeps the colour asked (`wanted`) and writes it as it is shown again (show). A batch draws it by that
   * colour, not its vertices', so a hidden form's vertices are not written at each change of its part's tone (at 256
   * bodies, 1,280 forms of hundreds of vertices each, at every change of a part's recorded state).
   */
  tint(colour) {
    this.wantBlank = colour ? 0 : 1;
    if (colour) this.wanted.copy(colour);
    if (this.made && this.mesh.visible) this.write();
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

/** A convex piece's triangles in the mount's coordinates at phase zero: each corner taken through the rest transform. */
function restOf(triangles, rest) {
  const out = new Float64Array(triangles.length);
  for (let k = 0; k < triangles.length; k += 3) out.set(apply(rest, [triangles[k], triangles[k + 1], triangles[k + 2]]), k);
  return out;
}

/** The outline of a piece that lies on the axis: the piece itself, which turning leaves where it is. */
function onAxis(piece, attachment, axis) {
  const dot = (p) => p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2];
  const ha = dot(apply(attachment.rest, piece.a)), hb = dot(apply(attachment.rest, piece.b));
  return axialOutline(Math.min(ha, hb), Math.max(ha, hb), piece.radius);
}

/**
 * The swept forms of a scene drawn in a few draws (VIEWER_AND_PACKAGER.md, section 17): the rings of the marks of one size
 * in one instanced draw, and the bodies of revolution of one outline in two (solid and clear), however many like bodies
 * turn. Each form keeps its own object, which it places and shows as before; `update` writes them into the instances
 * after each placing: its turn and place, its colour, and its opacity where it is see-through. A body in the look of no
 * value, whose rings and tone are its own vertices', is drawn by its own mesh, as before. The instances of one draw are
 * not ordered among themselves by distance: like see-through bodies of one outline may blend in either order where they
 * overlap (the picture's own, of forms already said to have no angle of their own). Nothing is made at a frame: a batch's
 * draw is made where it is first needed, with room for every form that may join it.
 */
export class SweptBatch {
  constructor(rings, bodies, group, idOf) {
    this.group = group;
    this.idOf = idOf;
    this.batches = new Map(); // a key -> { mesh, forms, alpha, count }
    this.rings = rings;
    this.bodies = bodies;
    for (const ring of rings) {
      ring.mesh.removeFromParent?.(); // its own mesh is no longer drawn: its object is placed as before, and read here
      const key = `ring|${ring.mesh.geometry.uuid}|${ring.mesh.renderOrder}`;
      if (!this.batches.has(key)) this.batches.set(key, this.made(ring.mesh.geometry, alphaMaterial(new T.MeshBasicMaterial({ transparent: true, depthWrite: false, toneMapped: false })), rings.length, { shadows: false, order: ring.mesh.renderOrder }));
      ring.batch = this.batches.get(key);
    }
  }

  /** A batch's instanced draw over a geometry's own places, made once with room for `most` forms; a press says whose form it met. */
  made(geometry, material, most, { shadows, order }) {
    const room = Math.max(1, most), own = new T.BufferGeometry();
    for (const [name, attribute] of Object.entries(geometry.attributes)) own.setAttribute(name, attribute);
    own.setIndex(geometry.index);
    own.boundingSphere = geometry.boundingSphere;
    const alpha = new T.InstancedBufferAttribute(new Float32Array(room).fill(1), 1).setUsage(T.DynamicDrawUsage);
    own.setAttribute("aSpAlpha", alpha);
    const mesh = new T.InstancedMesh(own, material, room);
    mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
    mesh.instanceColor = new T.InstancedBufferAttribute(new Float32Array(3 * room).fill(1), 3).setUsage(T.DynamicDrawUsage);
    mesh.frustumCulled = false; // its instances move with the parts: drawn wherever they are
    mesh.castShadow = mesh.receiveShadow = Boolean(shadows);
    mesh.renderOrder = order ?? 0;
    mesh.count = 0;
    mesh.name = "swept-batch";
    const batch = { mesh, forms: new Array(room).fill(null), alpha, count: 0 };
    mesh.userData.pick = (hit) => (hit?.instanceId !== undefined && batch.forms[hit.instanceId] ? this.idOf(batch.forms[hit.instanceId]) : null);
    this.group.add(mesh);
    return batch;
  }

  /**
   * The bodies' batch for a body shown (its geometry made then): solid or clear, by its outline and its finish. Found by
   * its key once for each body and each finish, and kept on the body (`batched`): a body is in one scene's batches, and its
   * outline, materials and order do not change, so a placing writes no key.
   */
  bodyBatch(body, solid) {
    const kept = (body.batched ??= [null, null]), at = solid ? 1 : 0;
    if (kept[at]) return kept[at];
    const key = `body|${body.base.uuid}|${solid ? body.solid.uuid : `clear|${body.clear.userData.finishKey ?? body.clear.type}`}|${body.mesh.renderOrder}`;
    if (!this.batches.has(key)) this.batches.set(key, this.made(body.base, solid ? body.solid : alphaMaterial(sameFinish(body.clear)), this.bodies.length, { shadows: solid && body.casts, order: body.mesh.renderOrder }));
    return (kept[at] = this.batches.get(key));
  }

  /** After each placing: every form shown into its batch's instances (its turn and place, colour and opacity); nothing made. */
  update() {
    for (const batch of this.batches.values()) batch.count = 0;
    for (const ring of this.rings) {
      const mesh = ring.mesh, batch = ring.batch;
      if (!mesh.visible) continue;
      this.write(batch, ring, mesh, mesh.material.color, mesh.material.opacity);
    }
    for (const body of this.bodies) {
      const mesh = body.mesh;
      // A body in the look of no value is drawn by its own mesh (on the camera's layer); else in its batch, and its own
      // mesh, still shown as the body's own state, on a layer no camera draws.
      const alone = !mesh.visible || body.wantBlank || !body.base;
      mesh.layers.set(alone ? 0 : APART);
      if (alone) continue;
      const solid = mesh.material === body.solid;
      this.write(this.bodyBatch(body, solid), body, mesh, body.wanted, solid ? 1 : body.clear.opacity);
    }
    for (const batch of this.batches.values()) {
      batch.mesh.count = batch.count;
      if (!batch.count) continue;
      batch.mesh.instanceMatrix.needsUpdate = true;
      batch.mesh.instanceColor.needsUpdate = true;
      batch.alpha.needsUpdate = true;
      batch.mesh.boundingSphere = null; // its instances moved: a press is tested against where they are now
    }
  }

  write(batch, form, object, colour, alpha) {
    const k = batch.count;
    object.updateMatrix();
    batch.mesh.setMatrixAt(k, object.matrix);
    const c = batch.mesh.instanceColor.array;
    c[3 * k] = colour.r;
    c[3 * k + 1] = colour.g;
    c[3 * k + 2] = colour.b;
    batch.alpha.array[k] = alpha;
    batch.forms[k] = form;
    batch.count = k + 1;
  }

  /** How many draws the swept forms take now: one for each batch with an instance, and one for each body drawn alone. */
  get draws() {
    let n = 0;
    for (const batch of this.batches.values()) if (batch.count > 0) n += 1;
    for (const body of this.bodies) if (body.mesh.visible && body.mesh.layers.isEnabled(0)) n += 1;
    return n;
  }

  dispose() {
    for (const batch of this.batches.values()) {
      batch.mesh.removeFromParent();
      batch.mesh.geometry.dispose();
      batch.mesh.dispose();
    }
    this.batches.clear();
  }
}

/** The layer a body's own mesh stands on while its batch draws it: one no camera of the view draws. */
const APART = 31;

/** A copy of a finish's material that keeps its own shaping of the shader (a copy alone would lose it). */
function sameFinish(material) {
  const copy = material.clone();
  copy.onBeforeCompile = material.onBeforeCompile;
  copy.customProgramCacheKey = material.customProgramCacheKey;
  copy.userData = material.userData;
  return copy;
}

/** A material whose each instance has an opacity of its own (aSpAlpha), multiplied into what it draws. */
function alphaMaterial(material) {
  const before = material.onBeforeCompile, key = material.customProgramCacheKey?.() ?? "";
  material.onBeforeCompile = (shader, renderer) => {
    before?.call(material, shader, renderer);
    shader.vertexShader = `attribute float aSpAlpha;\nvarying float vSpAlpha;\n${shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\n\tvSpAlpha = aSpAlpha;")}`;
    shader.fragmentShader = `varying float vSpAlpha;\n${shader.fragmentShader.replace("#include <dithering_fragment>", "#include <dithering_fragment>\n\tgl_FragColor.a *= vSpAlpha;")}`;
  };
  material.customProgramCacheKey = () => `${key}|sp-swept-alpha`;
  material.needsUpdate = true;
  return material;
}
