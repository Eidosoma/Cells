// A body model: the viewer's own picture of one kind of body, drawn in a replay in place of the plain shape its
// package declares for each body, and moved by what the run recorded (docs/spatial_replay_v2/DECISIONS.md, decision 15;
// BODY_MODELS.md; VIEWER_AND_PACKAGER.md, sections 9 and 17).
//
// One parent class, one level of inheritance, and a table of the models there are (registry.js): the next model is a
// class and an entry in that table, and no new branch anywhere else.
//
//   ports     what of a run can drive a model, declared by its class (`static ports`):
//               pose     each body's place and its turn;
//               turning  a number of turning parts of each body, each with a phase and, where it is recorded, a
//                        categorical state;
//               places   named places where a recorded quantity can be shown, each of the body or of the turning
//                        parts, each with the display it is shown by (PLACE_DISPLAYS).
//   bindings  which entity and which track of a run feed which port, one for each body (binding.js): read from the
//             run's `body_models` entries, or by the convention for a run that lists none. A model says in words why
//             one body's binding does not fit it (`misfit`).
//   many      one model draws every body of a run it binds: one drawing for each kind of its parts, however many
//             bodies have it, each body and each turning part an instance of it, at one level of detail for the arm.
//             Each instance is placed on the graphics card by a row of a texture of placings (`Placings`, `placed`):
//             a body's row is its frame, a turning part's its own frame, written each frame from the ports' state.
//             What a press chooses by (a body's envelope, a thread's room) is instanced on the processor, a matrix for
//             each instance, so that a press and the outline go by instance. A level's layers are built once for the
//             arm, the first time the level is shown, and never for a body alone.
//   drawing   at each frame whoever drives the model writes the ports' state into arrays that are made once (`bodyAt`,
//             `bodyTurn`, `bodyShown`, `partAt`, `partTurn`, `partShown`) and calls `apply(scale)`: one matrix for each
//             body and one for each turning part, composed in 64 bits and narrowed as they are written. Nothing is
//             made at a frame, and the cost is that of the bodies' and the parts' number, whatever the layers hold.
//
// A model draws and reads no run. The spatial replay's view drives it (src/lenses/spatial_body.js): it reads each
// frame from the package's reader, applies its own rule to a part that turns too fast to be followed, and says which
// quantity colours which place. Everything of a model that a run did not record is an illustration, and the view marks
// it so (schema/QUANTITY_LAYERS.md, rule 11).

import * as T from "../three.js";
import { colourZone, makeZone, showZone } from "../lenses/cell_dress.js";

/**
 * How a recorded quantity can be shown at a place of a model. One entry is one display: its name, what it takes, and
 * whether it is built. A model's place names its display; the view offers a quantity for a place whose display is
 * built and takes it.
 *
 *   tint   the place takes the colour of the value at the time shown, on the scale the view already makes; with no
 *          value then, the look of no value. One number, or a category, for the body or for each turning part.
 *   beads  a flow (BODY_MODELS.md, "Further displays"): beads that cross the envelope at a machine, as many as the
 *          value's share of its scale says (beadsOf, never the value counted), moving out where the value is positive
 *          and in where it is negative (the picture's own way of showing the sign, which the legend says, quoting the
 *          run's words for it), with the playhead; only for a quantity that states its sign (signedOf).
 *   level  a level: the compartment filled along its length to the value's share of its scale (fillOf), the envelope
 *          left glass; a value past the scale's ends is not drawn as a level.
 */
export const PLACE_DISPLAYS = Object.freeze({
  tint: Object.freeze({ id: "tint", takes: Object.freeze(["scalar", "category"]), built: true, says: "takes the colour of the value at the time shown" }),
  beads: Object.freeze({ id: "beads", takes: Object.freeze(["rate"]), built: true, says: "a flow drawn as beads that cross there" }),
  level: Object.freeze({ id: "level", takes: Object.freeze(["scalar"]), built: true, says: "a level drawn as how full the compartment is" }),
});

/** The most beads a part is drawn with: a value at its scale's end. */
export const MOST_BEADS = 8;

/** How a quantity states its sign, for `beads`: its `sign` in words, or that it is directed; null where it states none. */
export const signedOf = (track) => (typeof track?.declared?.quantity?.sign === "string" && track.declared.quantity.sign.trim() ? track.declared.quantity.sign.trim() : track?.directed ? "directed" : null);

/** A level's share of its scale, 0 to 1: null with no value, or where the value lies past the scale's ends. */
export function fillOf(value, scale) {
  if (typeof value !== "number" || !Number.isFinite(value) || !(scale?.high >= scale?.low) || value < scale.low || value > scale.high) return null;
  return scale.high === scale.low ? 0.5 : (value - scale.low) / (scale.high - scale.low);
}

/** How many beads a rate is drawn with, signed as the value is: its share of the scale's largest magnitude, MOST_BEADS at the end. */
export function beadsOf(value, scale) {
  const most = Math.max(Math.abs(scale?.low ?? 0), Math.abs(scale?.high ?? 0));
  if (typeof value !== "number" || !Number.isFinite(value) || !(most > 0)) return 0;
  return Math.sign(value) * Math.round(Math.min(1, Math.abs(value) / most) * MOST_BEADS);
}

/** A level's size on the screen is judged with this much give, so that a body at the edge of one does not flicker between two. */
const GIVE = 0.1;
/** How much of itself a part shows while another port's place carries a quantity's colour: faint glass, as the view draws a shape the quantity is not recorded for. */
export const FAINT = 0.25;
/** A press passes through what a model draws but what a part of the run, or the picture's own, is chosen by. */
export const noRaycast = () => {};

// ---------------------------------------------------------------- 4 by 4 matrices in 64 bits, column-major, in place

/** out[o..o+15] = the matrix of a place (x, y, z), a unit turn (qx, qy, qz, qw) and a size s, as three.js composes one. */
export function composeInto(out, o, x, y, z, qx, qy, qz, qw, s) {
  const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz, xx = qx * x2, xy = qx * y2, xz = qx * z2, yy = qy * y2, yz = qy * z2, zz = qz * z2, wx = qw * x2, wy = qw * y2, wz = qw * z2;
  out[o] = (1 - (yy + zz)) * s;
  out[o + 1] = (xy + wz) * s;
  out[o + 2] = (xz - wy) * s;
  out[o + 3] = 0;
  out[o + 4] = (xy - wz) * s;
  out[o + 5] = (1 - (xx + zz)) * s;
  out[o + 6] = (yz + wx) * s;
  out[o + 7] = 0;
  out[o + 8] = (xz + wy) * s;
  out[o + 9] = (yz - wx) * s;
  out[o + 10] = (1 - (xx + yy)) * s;
  out[o + 11] = 0;
  out[o + 12] = x;
  out[o + 13] = y;
  out[o + 14] = z;
  out[o + 15] = 1;
}

/** out[oo..oo+15] = a[ao..] times b[bo..]; `out` may be neither. */
export function multiplyInto(out, oo, a, ao, b, bo) {
  for (let c = 0; c < 4; c += 1) {
    const b0 = b[bo + 4 * c], b1 = b[bo + 4 * c + 1], b2 = b[bo + 4 * c + 2], b3 = b[bo + 4 * c + 3];
    for (let r = 0; r < 4; r += 1) out[oo + 4 * c + r] = a[ao + r] * b0 + a[ao + 4 + r] * b1 + a[ao + 8 + r] * b2 + a[ao + 12 + r] * b3;
  }
}

// ---------------------------------------------------------------- placings: instances placed on the graphics card

/**
 * A texture of placings: one 4 by 4 matrix a row, written at each frame, read on the graphics card by an instance's
 * number (`placed`). Row k is instance k's, or every instance whose number leaves k after dividing by `count` (an
 * instanced form of several pieces drawn for each of `count` bodies: its piece's matrix, then its body's row).
 */
export class Placings {
  constructor(count) {
    this.count = Math.max(1, count);
    this.data = new Float32Array(16 * this.count);
    this.texture = new T.DataTexture(this.data, 4, this.count, T.RGBAFormat, T.FloatType);
    this.texture.minFilter = this.texture.magFilter = T.NearestFilter;
    this.texture.generateMipmaps = false;
    this.texture.needsUpdate = true;
    this.uniforms = { uSpPlacings: { value: this.texture }, uSpPlaced: { value: this.count } };
    this.depth = null; // the depth material a shadow of what it places is cast with, made when first wanted
    this.slottedDepth = null; // and of what it places one row at a time (a slot's)
  }

  /** Row k from a matrix of 64 bits (`from`, at `o`), narrowed as written; or nothing drawn (a matrix of naughts). */
  set(k, from, o = 0) {
    const data = this.data, at = 16 * k;
    for (let n = 0; n < 16; n += 1) data[at + n] = from[o + n];
  }

  hide(k) {
    this.data.fill(0, 16 * k, 16 * k + 16);
  }

  upload() {
    this.texture.needsUpdate = true;
  }

  /** A depth material that places each instance as the picture does: for a form that casts a shadow. */
  depthMaterial(slotted = false) {
    if (slotted) return (this.slottedDepth ??= placed(new T.MeshDepthMaterial({ depthPacking: T.RGBADepthPacking }), this, { slotted: true }));
    if (!this.depth) this.depth = placed(new T.MeshDepthMaterial({ depthPacking: T.RGBADepthPacking }), this);
    return this.depth;
  }

  dispose() {
    this.texture.dispose();
    this.depth?.dispose();
    this.slottedDepth?.dispose();
  }
}

// A form drawn for one body of a few (a whole cell near the camera: `slot`) reads its row from its geometry (aSpRow).
const PLACED_COMMON = /* glsl */ `
uniform sampler2D uSpPlacings;
uniform int uSpPlaced;
#ifdef SP_SLOTTED
attribute float aSpRow;
#endif
mat4 spPlacing() {
#ifdef SP_SLOTTED
  int row = int(aSpRow + 0.5);
#else
  int row = gl_InstanceID % uSpPlaced;
#endif
  return mat4(texelFetch(uSpPlacings, ivec2(0, row), 0), texelFetch(uSpPlacings, ivec2(1, row), 0), texelFetch(uSpPlacings, ivec2(2, row), 0), texelFetch(uSpPlacings, ivec2(3, row), 0));
}
`;
const TINTED_VERTEX = /* glsl */ `
attribute vec3 aSpTint;
attribute float aSpShare;
varying vec3 vSpTint;
varying float vSpShare;
`;
const MARKED = new WeakSet(); // the materials already placed by a texture of placings

/**
 * Draw every instance of a material at the placing its number reads from `placings` (a Placings): the instance's own
 * matrix where it has one (an instanced form's piece), then its row of placings, then the arm's. Normals and the world's
 * place (shadows, light) follow. With `tinted`, each instance takes a colour and a share of its opacity from its own
 * numbers (`aSpTint`, `aSpShare`), and an instance whose share is naught draws nothing. The material keeps whatever
 * hook it has (a soft rim, the resting look) and stays out of contact shade, whose stand-ins would not place it.
 */
export function placed(material, placings, { tinted = false, slotted = false } = {}) {
  if (MARKED.has(material)) return material;
  MARKED.add(material);
  const own = (name) => (Object.prototype.hasOwnProperty.call(material, name) ? material[name] : null);
  const before = own("onBeforeCompile"), key = own("customProgramCacheKey")?.call(material) ?? "";
  material.userData.noContact = true;
  material.onBeforeCompile = (shader, renderer) => {
    before?.call(material, shader, renderer);
    Object.assign(shader.uniforms, placings.uniforms);
    const project = T.ShaderChunk.project_vertex.replace("mvPosition = modelViewMatrix * mvPosition;", "mvPosition = spPlacing() * mvPosition;\nmvPosition = modelViewMatrix * mvPosition;");
    const normal = T.ShaderChunk.defaultnormal_vertex.replace("transformedNormal = normalMatrix * transformedNormal;", "transformedNormal = normalMatrix * (mat3(spPlacing()) * transformedNormal);");
    const world = T.ShaderChunk.worldpos_vertex.replace("worldPosition = modelMatrix * worldPosition;", "worldPosition = modelMatrix * (spPlacing() * worldPosition);");
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>\n${slotted ? "#define SP_SLOTTED\n" : ""}${PLACED_COMMON}${tinted ? TINTED_VERTEX : ""}`)
      .replace("#include <project_vertex>", project)
      .replace("#include <defaultnormal_vertex>", normal)
      .replace("#include <worldpos_vertex>", world);
    if (tinted) {
      shader.vertexShader = shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\nvSpTint = aSpTint;\nvSpShare = aSpShare;");
      shader.fragmentShader = shader.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying vec3 vSpTint;\nvarying float vSpShare;")
        .replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.rgb *= vSpTint;\ndiffuseColor.a *= vSpShare;\nif (vSpShare < 0.001) discard;");
    }
  };
  material.customProgramCacheKey = () => `${key}|cells-placed${tinted ? "-tinted" : ""}${slotted ? "-slotted" : ""}`;
  material.needsUpdate = true;
  return material;
}

/**
 * What a drawn object of a model's layout (a mesh, an instanced mesh, a line or points, made once by a builder in the
 * frame its placings stand for, `local` its matrix there) becomes, drawn once for every row of `placings`: one draw
 * however many bodies or parts. An instanced mesh of n pieces is n times the rows' instances, each piece's own matrix
 * read once for every row (the attribute's `meshPerAttribute`). With `slot`, it is drawn for that one row of `placings`
 * alone (its geometry says which: `aSpRow`), as a whole cell is for each of the few bodies near the camera; `held` is then
 * the same object already drawn at another row, whose pieces' matrices and colours it reads (nothing of them made again, nor
 * sent to the graphics card again). Nothing of it can be pressed.
 */
export function manyOf(object, local, placings, slot = null, held = null) {
  const rows = placings.count;
  // Placed through three.js's own vertex chunks (`placed`): a material of a shader of its own has none, and is not drawn.
  if ([].concat(object.material ?? []).some((material) => material.isShaderMaterial)) return null;
  let many;
  if (object.isMesh) {
    const pieces = object.isInstancedMesh ? object.count : 1, per = slot === null ? rows : 1;
    many = new T.InstancedMesh(slot === null ? object.geometry : rowed(object.geometry, slot), object.material, 1);
    many.instanceMatrix = held?.instanceMatrix ?? new T.InstancedBufferAttribute(piecesAt(object, local, pieces), 16, false, per);
    many.count = pieces * per;
    if (held) many.instanceColor = held.instanceColor;
    else if (object.instanceColor) {
      // A colour of each piece, read once for every row as its matrix is.
      many.instanceColor = new T.InstancedBufferAttribute(new Float32Array(object.instanceColor.array), 3, false, per);
    }
  } else if (object.isLine || object.isPoints) {
    const made = held?.geometry ?? object.geometry.clone().applyMatrix4(local), geometry = new T.InstancedBufferGeometry();
    if (made.index) geometry.setIndex(made.index);
    for (const [name, attribute] of Object.entries(made.attributes)) geometry.setAttribute(name, attribute);
    if (slot !== null) geometry.setAttribute("aSpRow", new T.BufferAttribute(new Float32Array(made.attributes.position.count).fill(slot), 1));
    geometry.instanceCount = slot === null ? rows : 1;
    many = new object.constructor(geometry, object.material);
  } else return null;
  for (const material of [].concat(many.material)) placed(material, placings, { slotted: slot !== null });
  many.frustumCulled = false; // its instances stand where their rows put them, not where the form's bounds are
  many.raycast = noRaycast;
  many.castShadow = Boolean(object.castShadow) && object.isMesh;
  many.receiveShadow = Boolean(object.receiveShadow);
  if (many.castShadow) many.customDepthMaterial = placings.depthMaterial(slot !== null);
  many.renderOrder = object.renderOrder;
  many.visible = object.visible;
  many.userData = { ...object.userData };
  return many;
}

/** Each piece's matrix where it stands in the frame its placings stand for: `local` times its own. */
function piecesAt(object, local, pieces) {
  const array = new Float32Array(16 * pieces), m = new T.Matrix4(), own = new T.Matrix4();
  for (let k = 0; k < pieces; k += 1) {
    if (object.isInstancedMesh) object.getMatrixAt(k, own);
    else own.identity();
    m.multiplyMatrices(local, own).toArray(array, 16 * k);
  }
  return array;
}

/** A geometry's own places and faces, with the one row of placings it is drawn at (aSpRow): nothing of them copied. */
function rowed(geometry, slot) {
  const out = new T.BufferGeometry();
  if (geometry.index) out.setIndex(geometry.index);
  for (const [name, attribute] of Object.entries(geometry.attributes)) out.setAttribute(name, attribute);
  out.setAttribute("aSpRow", new T.BufferAttribute(new Float32Array(geometry.attributes.position.count).fill(slot), 1));
  return out;
}

/**
 * A form instanced on the processor, for what is pressed and for what is coloured instance by instance (a body's
 * envelope, a thread's room, a coloured skin): `count` instances of one geometry and material, each placed by a matrix
 * written at each frame, and an instance not drawn given a matrix of naughts.
 */
export function pressable(geometry, material, count) {
  const mesh = new T.InstancedMesh(geometry, material, Math.max(1, count));
  mesh.count = count;
  mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
  mesh.frustumCulled = false;
  return mesh;
}

export class BodyModel {
  /** The id the registry and the page's address name the model by. */
  static id = null;
  /** The kind of body the contract names (body_model@1) that this model draws: "rod_bacterium". */
  static kind = null;
  /** What the kind of body is, in a few words, lower case: "rod-shaped bacterium with flagella". */
  static label = null;
  /** What of a run can drive the model: { pose, turning: { least, most, phase, state }, places: [{ id, of, display, label }] }. */
  static ports = Object.freeze({ pose: true, turning: Object.freeze({ least: 0, most: 0, phase: true, state: "optional" }), places: Object.freeze([]) });
  /**
   * The levels of detail, least first: each { id, layers, from }, shown from the size on the screen `from` gives:
   * { body } pixels of the body's length, or { machine } pixels of a machine's width. The first has no `from`.
   */
  static levels = Object.freeze([{ id: "far", layers: ["silhouette"] }]);

  /**
   * The model's sizes for a species, read from the species' entry in the scene (schema/SPECIES.md), or null where the
   * entry does not hold what the model draws. Never a number of its own: a size is the file's, with its source.
   */
  static preset() {
    return null;
  }

  /** Why one body's binding (binding.js) does not fit the model with a preset's sizes, in words that follow "This run cannot be drawn with the model:"; null where it fits. */
  static misfit(binding) {
    return binding?.refused ?? null;
  }

  /** The places of a port ("body" or "turning") whose display is built: where the view may show a quantity of that port. */
  static placesOf(port) {
    return this.ports.places.filter((place) => place.of === port && PLACE_DISPLAYS[place.display]?.built);
  }

  /**
   * `params` are the sizes a preset gave; `bindings` what of the run feeds the ports, one for each body drawn (each
   * fits: `misfit`); `dress` what the materials need of the page: { numbers, dark } (the look's shared numbers,
   * core/materials.js, and the theme). The palette comes by `setPalette`.
   */
  constructor({ params, bindings, dress = {} }) {
    this.params = params;
    this.bindings = bindings;
    this.dress = dress;
    this.unit = bindings[0]?.unit ?? null;
    this.perMicron = bindings[0]?.perMicron ?? 1;
    const B = (this.bodies = bindings.length);
    // Every turning part of every body, in order: its body, and its place among its body's.
    this.firstPart = new Int32Array(B + 1);
    bindings.forEach((binding, b) => (this.firstPart[b + 1] = this.firstPart[b] + binding.turning.length));
    const P = (this.count = this.firstPart[B]);
    this.partBody = new Int32Array(P);
    this.turning = []; // each part's binding, by its number among all
    bindings.forEach((binding, b) => binding.turning.forEach((part) => (this.partBody[this.turning.length] = b, this.turning.push(part))));
    // The ports' state at the frame to draw, in the picture's coordinates: written by whoever drives the model.
    this.bodyAt = new Float64Array(3 * B);
    this.bodyTurn = new Float64Array(4 * B);
    for (let b = 0; b < B; b += 1) this.bodyTurn[4 * b + 3] = 1;
    this.bodyShown = new Uint8Array(B);
    // Each body's level of detail by its own size on the screen (whoever drives the model judges it: `wantedLevel`,
    // `bodyPixels`), and the level it is drawn at now (`assignLevels`).
    this.wantedLevel = new Uint8Array(B);
    this.bodyPixels = new Float64Array(B);
    this.bodyLevel = new Uint8Array(B);
    this.partAt = new Float64Array(3 * P);
    this.partTurn = new Float64Array(4 * P);
    this.partShown = new Uint8Array(P);
    // Each body's frame and each turning part's in the picture, composed at each frame (apply), in 64 bits.
    this.bodyMatrices = new Float64Array(16 * B);
    this.partMatrices = new Float64Array(16 * P);
    // Where each turning part's foot stands in its body's frame, in the run's length unit: the mount the run declares,
    // unless the model moved it (`moveFoot`), which it may only where the part's foot is the model's to place (an
    // entry's `foot: "placed"`, or the convention's mount declared an illustration). `shift` is how far it was moved.
    this.feet = new Float64Array(3 * P);
    this.shift = new Float64Array(3 * P);
    this.moved = new Uint8Array(P);
    this.turning.forEach((part, p) => this.feet.set(part.attachment.mount.position, 3 * p));
    this.root = new T.Group();
    this.root.visible = false;
    this.zones = []; // what its parts wear (src/lenses/cell_dress.js), each coloured by the page's palette
    this.layers = new Map(); // a layer's name -> { built, groups, rest }: the groups it is drawn in, and what is still to be built of it (buildNext)
    this.level = null;
    this.palette = null;
    this.dark = Boolean(dress.dark);
    this.carrier = null; // the port whose place carries a quantity's colour now: "body", "turning" or null
    /** What a press on a drawn part chooses: given the bound entity's id, the page's id of it. Set by the view. */
    this.pick = null;
    /** What a press on a part the model draws that no port binds chooses: given what it is and whose, the page's id. Set by the view. */
    this.own = null;
    this.scale = 1;
  }

  /**
   * Put turning part p's foot at a point of its body's frame other than the mount the run declares. Only for a part
   * whose foot is the model's to place (`schematic` in its binding): a stated mount is never moved, and this throws for
   * one. The part keeps the turn the reader gives it; only where it stands on the body changes, by a vector that is
   * fixed in the body's frame and turned with the body at each frame (`apply`).
   */
  moveFoot(p, x, y, z) {
    const part = this.turning[p], declared = part.attachment.mount.position;
    if (!part.schematic) throw new Error(`the mount of “${part.entity}” is stated: its foot is not moved`);
    this.feet[3 * p] = x;
    this.feet[3 * p + 1] = y;
    this.feet[3 * p + 2] = z;
    for (let n = 0; n < 3; n += 1) this.shift[3 * p + n] = this.feet[3 * p + n] - declared[n];
    this.moved[p] = this.shift[3 * p] !== 0 || this.shift[3 * p + 1] !== 0 || this.shift[3 * p + 2] !== 0 ? 1 : 0;
  }

  /** The number among all turning parts of part k of body b. */
  partOf(b, k) {
    return this.firstPart[b] + k;
  }

  /** Body b's frame in the picture at the frame last applied, as a three.js matrix written into `out`. */
  bodyMatrix(b, out = new T.Matrix4()) {
    return out.fromArray(this.bodyMatrices, 16 * b);
  }

  /** Turning part p's frame in the picture at the frame last applied (its foot where the model put it), into `out`. */
  partMatrix(p, out = new T.Matrix4()) {
    return out.fromArray(this.partMatrices, 16 * p);
  }

  // ------------------------------------------------------------ what a kind of body gives (each model's own)

  /** The longest body's length, in the run's length unit: what the size on the screen is judged by. */
  get span() {
    return 0;
  }

  /** A machine's width at a turning part's foot, in the run's length unit, or null where the model has none to show closer. */
  get machineSpan() {
    return null;
  }

  /** How far the model reaches from a body's origin, in the run's length unit: what the picture is fitted to. */
  get reach() {
    return this.span / 2;
  }

  /**
   * Draw a layer, by the name the model's levels give it, for every body at once. Called once for each, when it is first
   * shown. A layer that is much work may give an iterator, each step of it a piece of the layer (buildNext).
   */
  buildLayer() {}

  /**
   * What turning part p sweeps as its frame turns about the package's axis: { loops, thick }, each loop a closed
   * outline of [distance from the axis, height along it] in the run's length unit, heights measured from the mount
   * along the axis (src/lenses/spatial_forms.js, revolvedForm), and `thick` the part's own radius. Null where the part
   * is the same all the way round its axis.
   */
  sweptOf() {
    return null;
  }

  /**
   * The whole width the turning parts sweep across their axis (the widest of their swept forms, both sides of the axis),
   * in the run's length unit: what the view judges whether any turn of them can be seen by (spatial_body.js, judge). Null
   * where the model says nothing of it: every part is then read and swept at every size.
   */
  get turnRoom() {
    return null;
  }

  /**
   * Where what turning part p sweeps begins at the frame last placed, along the package's axis from the mount, in the
   * run's length unit (its loops, sweptOf, then stand that much further along the axis): 0 where the part's drawing begins
   * at its foot; further out where the model draws something else of its own there, which the sweep must not stand over.
   */
  sweptFrom() {
    return 0;
  }

  /** How much of turning part p's own drawing shows: 1 as it is, 0 not drawn (the view then draws what it sweeps in its place). */
  showPart() {}

  /**
   * Colour a place by a value: `colour` a three.js colour (linear); null for a place with no value at the time (the
   * look of no value); undefined for the place's own dress again. `n` is the body (for a place of the body) or the
   * turning part (for a place of the parts), by its number among all. `share`, for a level, is its share of its scale
   * (fillFor, null: no level drawn); for beads, how many, signed (beadsFor).
   */
  paint() {}

  /** Forget what the places showed in the frame before (a level's fill, a flow's beads): each frame paints them again. */
  clearPlaces() {}

  /** A level's share of its scale as this model draws it (fillOf), and the beads of a rate (beadsOf). */
  fillFor(value, scale) {
    return fillOf(value, scale);
  }

  beadsFor(value, scale) {
    return beadsOf(value, scale);
  }

  /** Everything painted since the last frame is drawn: called once a frame, after `paint`. */
  painted() {}

  /** What the model says of itself, for the picture, the legend and the panel (each model's own). */
  says() {
    return { species: "", label: this.constructor.label, form: "", moved: "", sizes: [], choices: [], sources: [], mounts: null, unrecorded: [] };
  }

  /** What turning part p's panel says of where its foot stands, where the model placed it itself; null for a part that stands on its mount. */
  footSays() {
    return null;
  }

  /**
   * The words a press on a part of the picture that no port binds is answered with, by what it is and, where it stands at
   * a part, that part's entity and its label in the run: { label, lines }.
   */
  ownSays() {
    return null;
  }

  /** A machine at a turning part's foot, where the model draws one: { id, label, called, file, species, taxon, drawn, why }; null where the kind has none. */
  get machine() {
    return null;
  }

  /** The labels of the parts of the machine drawn at a turning part's foot: { turning, still }; null where none is drawn there. */
  motorParts() {
    return null;
  }

  /** The matrices of what is instanced on the processor and the rows of placings, after the bodies and parts are composed: each model's own. */
  placed() {}

  // ------------------------------------------------------------ what every kind shares

  /**
   * A zone of the model's own: what its parts wear is entered there (src/lenses/cell_dress.js), and takes the page's
   * palette with the rest. `port` says whose it is ("body" or "turning"): while the other port's place carries a
   * quantity's colour, what the zone holds is drawn faint.
   */
  zone(name, port, scale = 1) {
    const zone = makeZone(name, null, scale);
    zone.cutPlanes.length = 0; // a model is drawn whole: a part that asks to be cut open at the Scope view's cut is not
    zone.port = port;
    this.zones.push(zone);
    return zone;
  }

  /** How much of itself a port's own drawing shows now: all of it, or faint while the other port carries a colour. */
  shareOf(port) {
    return this.carrier && this.carrier !== port ? FAINT : 1;
  }

  /** The group of the model's own that a layer draws in, made once and shown with its layer. */
  layer(name) {
    if (!this.layers.has(name)) this.layers.set(name, { built: false, groups: [] });
    const layer = this.layers.get(name);
    if (!layer.groups.length) {
      const group = new T.Group();
      group.name = name;
      this.root.add(group);
      group.visible = this.level !== null && this.constructor.levels[this.level].layers.includes(name);
      layer.groups.push(group);
    }
    return layer.groups[0];
  }

  /**
   * The level that fits the screen: `pixels` is how many pixels one of the run's length units covers at a body, `held`
   * the level it has (kept until the size is clearly another's), and `machinePixels` how many it covers where a machine
   * stands (a part's foot nearest the camera), by which a level `from` a machine's width is judged.
   */
  levelFor(pixels, held = this.level, machinePixels = pixels) {
    const levels = this.constructor.levels;
    let found = 0;
    for (let k = 1; k < levels.length; k += 1) {
      const from = levels[k].from ?? {}, span = from.machine !== undefined ? this.machineSpan : this.span, least = from.machine ?? from.body;
      if (span === null || least === undefined) continue;
      // The level shown keeps its place until the size is clearly another's.
      const kept = held !== null && held >= k;
      if (span * (from.machine !== undefined ? machinePixels : pixels) >= least * (kept ? 1 - GIVE : 1 + GIVE)) found = k;
    }
    return found;
  }

  /**
   * Each body at the level its own size asks for (`wantedLevel`), as far as `most`, the level built: whether any body's
   * changed. A model that draws only a few bodies whole gives its own rule.
   */
  assignLevels(most) {
    let changed = false;
    for (let b = 0; b < this.bodies; b += 1) {
      const level = Math.min(this.wantedLevel[b], most ?? 0);
      if (this.bodyLevel[b] !== level) (this.bodyLevel[b] = level), (changed = true);
    }
    return changed;
  }

  /** Whether every layer of a level (its number among `levels`) is built. */
  has(level) {
    return this.constructor.levels[level].layers.every((name) => this.layers.get(name)?.built && !this.layers.get(name).rest);
  }

  /** Build the layers of a level that are not built yet, without showing it: for whoever builds a level ahead of the frame that shows it. */
  build(level) {
    while (!this.buildNext(level));
  }

  /**
   * Build the next piece of a level: a layer, or the next step of one that is built in steps. Returns whether the whole
   * level is built. For whoever lets the page answer between the pieces: nothing of a level is shown before setLevel.
   */
  buildNext(level) {
    for (const name of this.constructor.levels[level].layers) {
      if (!this.layers.has(name)) this.layers.set(name, { built: false, groups: [] });
      const layer = this.layers.get(name);
      if (layer.built && !layer.rest) continue;
      if (!layer.built) (layer.built = true), (layer.rest = this.buildLayer(name) ?? null);
      if (layer.rest?.next().done) layer.rest = null;
      return this.has(level);
    }
    return true;
  }

  /** Show a level (its number among `levels`): its layers are built where they are not yet, and the others hidden. Returns whether it changed. */
  setLevel(level) {
    if (level === this.level) return false;
    this.build(level);
    this.level = level;
    const wanted = this.constructor.levels[level].layers;
    for (const [name, layer] of this.layers) for (const group of layer.groups) group.visible = wanted.includes(name);
    this.dressed();
    return true;
  }

  get levelId() {
    return this.level === null ? null : this.constructor.levels[this.level].id;
  }

  /** The page's palette: every zone coloured by kind, as the Scope view colours a cell. */
  setPalette(palette) {
    this.palette = palette;
    this.dark = Boolean(palette?.dark);
    this.dressed();
  }

  /** The port whose places carry a quantity's colour ("body" or "turning"), or null: every part of the other port is then drawn faint, and with null each wears its own. */
  carry(port) {
    if ((port ?? null) === this.carrier) return;
    this.carrier = port ?? null;
    this.dressed();
  }

  /** The zones as the palette and the carrier now have them. A model that paints over them paints again after this. */
  dressed() {
    if (!this.palette) return;
    for (const zone of this.zones) {
      colourZone(zone, this.palette, "biology");
      showZone(zone, this.shareOf(zone.port), 1);
    }
  }

  /**
   * Compose each body's frame and each turning part's from the ports' state, in 64 bits: `scale` is the picture's units
   * for one of the run's length units. A body or a part whose state is not there is not drawn. A part whose foot the
   * model moved (`moveFoot`) stands that much from where the reader puts its frame, the move turned with its body; its
   * own turn is the reader's. Then the model writes what it places (`placed`). Nothing is made here.
   */
  apply(scale) {
    const { bodyAt, bodyTurn, bodyShown, partAt, partTurn, partShown, moved, shift, bodyMatrices, partMatrices, partBody } = this;
    this.scale = scale;
    let any = false;
    for (let b = 0; b < this.bodies; b += 1) {
      if (!bodyShown[b]) continue;
      any = true;
      composeInto(bodyMatrices, 16 * b, bodyAt[3 * b], bodyAt[3 * b + 1], bodyAt[3 * b + 2], bodyTurn[4 * b], bodyTurn[4 * b + 1], bodyTurn[4 * b + 2], bodyTurn[4 * b + 3], scale);
    }
    this.root.visible = any;
    for (let p = 0; p < this.count; p += 1) {
      const b = partBody[p];
      if (!partShown[p] || !bodyShown[b]) continue;
      let x = partAt[3 * p], y = partAt[3 * p + 1], z = partAt[3 * p + 2];
      if (moved[p]) {
        // The move, fixed in the body's frame, turned with the body (its matrix's turn, already sized to the picture).
        const sx = shift[3 * p], sy = shift[3 * p + 1], sz = shift[3 * p + 2], m = bodyMatrices, o = 16 * b;
        x += m[o] * sx + m[o + 4] * sy + m[o + 8] * sz;
        y += m[o + 1] * sx + m[o + 5] * sy + m[o + 9] * sz;
        z += m[o + 2] * sx + m[o + 6] * sy + m[o + 10] * sz;
      }
      composeInto(partMatrices, 16 * p, x, y, z, partTurn[4 * p], partTurn[4 * p + 1], partTurn[4 * p + 2], partTurn[4 * p + 3], scale);
    }
    if (any) this.placed();
  }

  dispose() {
    this.root.removeFromParent();
    const materials = new Set(), geometries = new Set();
    this.root.traverse((object) => {
      if (object.isInstancedMesh) object.dispose(); // its pieces' matrices and colours on the graphics card, which are no geometry's
      if (object.geometry) geometries.add(object.geometry);
      for (const material of [].concat(object.material ?? [])) materials.add(material);
      if (object.customDepthMaterial) materials.add(object.customDepthMaterial);
    });
    for (const zone of this.zones) {
      for (const part of zone.parts) for (const material of part.materials) materials.add(material);
      for (const material of zone.neutrals) materials.add(material);
    }
    for (const geometry of geometries) geometry.dispose();
    for (const material of materials) material.dispose();
  }
}
