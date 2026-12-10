// The first body model: a rod-shaped bacterium with flagella that turn (src/bodies/body_model.js;
// docs/spatial_replay_v2/DECISIONS.md, decision 15; BODY_MODELS.md, the kind `rod_bacterium`).
//
// It is the Scope view's cell of a species, drawn whole and to scale by the Scope view's own builders: the cell's
// frame and its layout (shapes.js, cell_layout.js), the cell membrane's glass shell and the shells outside it at the
// widths the species' file measures (parts/shells.js), its chromosome and its ribosomes (cell_structures.js), its hairs
// and the threads of its flagella (cell_scenery.js), dressed as the Scope view dresses them (cell_dress.js). No size
// here is the model's own: every size is the species' file's or the run's, and a choice of the picture is the Scope
// view's choice, read from where the Scope view keeps it. It names no species: `preset` reads whichever species'
// entry holds a rod with flagella.
//
// Many bodies, one drawing of each kind of part. Bodies whose cell has one form (the same length and width) share one
// layout, built once: each of its drawn objects is drawn once for all of them, each body an instance placed by its
// row of placings (body_model.js, Placings and manyOf). Every thread, every foot's drum and every room a press finds a
// thread by is one instance of one form, whatever body it is on.
//
// What the run gives, through each body's binding (binding.js):
//   - the rod's length and width: the capsule the run declares for its body, which its entry says stands for the cell
//     membrane or for the cell's outer surface (the convention takes the cell membrane); the shells stand outside the
//     cell membrane at the file's widths;
//   - where each flagellum stands and what turns it: the mount and the axis of a turning part, as the package gives
//     them, which way along the axis the thread leaves the rod (an entry's `leaves`; the convention takes the end that
//     faces away), and at each frame the turning part's frame, which the recorded phase turns. Where the part's foot
//     is the model's to place (an entry's `foot: "placed"`; the convention reads a mount declared an illustration), the
//     model puts the thread's foot at the point of the rod's surface nearest the declared mount (`byRod`), and says so.
//     A stated mount is held to the rod's surface by `misfit` and never moved.
// What the species' file gives: everything else.
//
// What is the picture's own, each said by `says` and marked as illustration by the view:
//   - a thread stands straight out along the axis its part turns about, as one rigid helix: it does not bend at a
//     hook, trail behind the cell or join a bundle;
//   - a thread whose part is recorded as turning the other way is the same helix, turned the other way by the
//     recorded phase: its form does not change;
//   - how a thread waves (the Scope view's helix), and which way round it winds, a hand no source of the file states;
//   - far off, a thread is a line one pixel wide, wider than it is.
// A part the model draws that no port binds (a body's hairs, the drum at a thread's foot) answers a press with what it
// is and that it is the picture's own (`ownSays`), never with a part of the run.

import * as T from "../three.js";
import { lookNumbers } from "../core/materials.js";
import { cellTypeOf } from "../scene/entries.js";
import { Part, cellContext, neutralOf } from "../lenses/cell_dress.js";
import { makeLayout } from "../lenses/cell_layout.js";
import { APPENDAGES, FOOT_GLASS, MOST, THREAD_GLASS, footDrum, middle, threadPoints, threadSizes, words } from "../lenses/cell_scenery.js";
import { buildStructures } from "../lenses/cell_structures.js";
import { cite } from "../lenses/machine_parts.js";
import { dots, fan, instanced, seeded } from "../lenses/parts/geometry.js";
import { membraneShell, outerShell, shellSolid, shellsOf } from "../lenses/parts/shells.js";
import { BLANK, finishMaterial, ringSpacing, setTheme } from "../lenses/spatial_finish.js";
import { BodyModel, MOST_BEADS, Placings, composeInto, manyOf, multiplyInto, noRaycast, placed, pressable } from "./body_model.js";
import { CONVENTION } from "./binding.js";

const X = new T.Vector3(1, 0, 0), Y = new T.Vector3(0, 1, 0);
const LINE_BASE = 0.85; // how opaque a thread drawn as a line is, as the Scope view's neutral line
/** How many bodies of a form are drawn whole at once at most: the nearest of those whose size on the screen asks for it (the picture's own bound). */
export const WHOLE_SLOTS = 4;

/** How far along a segment's axis from its middle the segment's nearest point to a point lies. */
const alongOf = (point, centre, axis, half) => Math.min(half, Math.max(-half, (point[0] - centre[0]) * axis.x + (point[1] - centre[1]) * axis.y + (point[2] - centre[2]) * axis.z));

/**
 * Where a point stands by a rod, all in the body's frame: the rod is a capsule about `centre` along `axis` (a unit
 * vector), `half` its half length between the centres of its round ends, `radius` its radius. Gives `away`, the
 * vector to the point from the nearest point of the rod's axis segment; `off`, how far the point is from the rod's
 * surface; and `foot`, the point of the surface nearest to it, or null for a point on the axis segment itself, which
 * has no one nearest point. The one rule for both questions asked of a mount: whether it stands on the rod (`misfit`),
 * and where the model puts a foot that is its to place (the constructor).
 */
export const byRod = (point, centre, axis, half, radius) => {
  const s = alongOf(point, centre, axis, half);
  const away = [point[0] - centre[0] - s * axis.x, point[1] - centre[1] - s * axis.y, point[2] - centre[2] - s * axis.z], far = Math.hypot(away[0], away[1], away[2]);
  const foot = far > radius * 1e-9 ? away.map((value, n) => point[n] - value + (value / far) * radius) : null;
  return { away, off: Math.abs(far - radius), foot };
};

/** A length in the run's unit, in words with that unit, to three figures. */
const lengthWords = (value, unit) => `${Number(value.toPrecision(3)).toLocaleString("en-US")} ${unit}`;

/** A capsule's axis, its middle and its half length, in the body's frame. */
const lieOf = (capsule) => ({ axis: new T.Vector3(...capsule.axis).normalize(), centre: capsule.position ?? [0, 0, 0], half: capsule.length / 2 });

/**
 * Where a ray (`o` + t `d`, t >= 0) first meets a round rod about a segment from `a` to `b` of radius `r`, all numbers in
 * one frame: the ray's t at its nearest approach where that is within `r`, else Infinity. Nothing is made.
 */
function rayToRod(ox, oy, oz, dx, dy, dz, ax, ay, az, bx, by, bz, r) {
  const ux = bx - ax, uy = by - ay, uz = bz - az, wx = ox - ax, wy = oy - ay, wz = oz - az;
  const a = dx * dx + dy * dy + dz * dz, b = dx * ux + dy * uy + dz * uz, c = ux * ux + uy * uy + uz * uz, d = dx * wx + dy * wy + dz * wz, e = ux * wx + uy * wy + uz * wz;
  const under = a * c - b * b;
  let s = under > 1e-12 ? (a * e - b * d) / under : 0;
  s = Math.max(0, Math.min(1, s));
  let t = (b * s - d) / a;
  if (t < 0) t = 0;
  const px = ox + t * dx - (ax + s * ux), py = oy + t * dy - (ay + s * uy), pz = oz + t * dz - (az + s * uz);
  return px * px + py * py + pz * pz <= r * r ? t : Infinity;
}

export class RodBacterium extends BodyModel {
  static id = "rod-bacterium";
  static kind = "rod_bacterium";
  static label = "rod-shaped bacterium with flagella";
  /** What a turning part may be, by an entry's `role`: the model draws a flagellum's thread. */
  static roles = Object.freeze(["flagellum"]);
  static ports = Object.freeze({
    pose: true,
    turning: Object.freeze({ least: 1, most: Infinity, phase: true, state: "optional" }),
    places: Object.freeze([
      Object.freeze({ id: "envelope", of: "body", display: "tint", label: "its envelope" }),
      Object.freeze({ id: "filament", of: "turning", display: "tint", label: "each flagellum's thread" }),
      // To come, each an entry (docs/spatial_replay_v2/BODY_MODELS.md): a flow at a motor, a level in the cytoplasm.
      Object.freeze({ id: "motor", of: "turning", display: "beads", label: "the motor at each flagellum's foot" }),
      Object.freeze({ id: "cytoplasm", of: "body", display: "level", label: "its cytoplasm" }),
    ]),
  });
  // Far off, a silhouette: the envelope as one form and each thread a line. Nearer, the whole cell; its threads stay
  // lines until a thread is about a pixel and a half wide, and are tubes to scale from there. The machine at a thread's
  // foot is the Scope view's plain drum: the Machines side's motor is not drawn yet (VIEWER_AND_PACKAGER.md, section 9).
  static levels = Object.freeze([
    Object.freeze({ id: "far", layers: Object.freeze(["silhouette", "lines"]) }),
    Object.freeze({ id: "whole", layers: Object.freeze(["whole", "lines"]), from: Object.freeze({ body: 36 }) }),
    Object.freeze({ id: "near", layers: Object.freeze(["whole", "tubes"]), from: Object.freeze({ body: 125 }) }),
  ]);

  /**
   * A species' cell as this model draws it, from its entry in the scene, read as the Scope view reads it (cell.js,
   * plan): its default cell type's shape and parts. Null unless the cell is a rod (a capsule that does not narrow to a
   * tip) with flagella.
   */
  static preset(species) {
    const type = cellTypeOf(species);
    const level = (type?.levels ?? []).find((item) => item.id === "cell") ?? (species?.levels ?? []).find((item) => item.id === "cell");
    const parts = type?.parts ?? species?.cell?.parts ?? {};
    const flagellum = (parts.appendages ?? []).find((item) => item.kind === "flagellum");
    if (level?.shape?.kind !== "capsule" || level.shape.tip_um !== undefined || !flagellum) return null;
    return {
      species: { id: species.id, label: species.label, taxon: Number.isInteger(species.taxon) ? species.taxon : null },
      shape: level.shape,
      shapeSources: level.sources ?? [],
      parts,
      flagellum,
      hairs: (parts.appendages ?? []).filter((item) => item.kind === "pilus"),
      // The machine the species' entry names at a flagellum's foot (schema/MACHINES.md): kept for the level that will draw it.
      machine: (species.machines ?? []).find((item) => flagellum.base && item.at?.base === flagellum.base.id) ?? null,
      sources: species.sources ?? {},
    };
  }

  /** A cell's layout as the Scope view lays it out to scale, at a shape in micrometres. */
  static layoutOf(params, shape) {
    return makeLayout("real", { shape, parts: params.parts, has: () => true, neighbours: false, notes: [] });
  }

  /**
   * The cell membrane's shape for one body, in micrometres: the run's own capsule where it stands for the cell membrane
   * (an entry's `stands_for: "cell_membrane"`, and the convention's reading), or, where its entry says it stands for the
   * cell's outer surface, that capsule less the envelope the species' file measures outside the cell membrane.
   * { kind, length_um, across_um, inside_um }: `inside_um` how far inside the declared capsule the cell membrane lies.
   */
  static membraneOf(binding, params) {
    const capsule = binding.body.capsule, perMicron = binding.perMicron;
    const long = (capsule.length + 2 * capsule.radius) / perMicron, across = (2 * capsule.radius) / perMicron;
    if (binding.body.standsFor !== "outer_surface") return { kind: "capsule", length_um: long, across_um: across, inside_um: 0 };
    const layout = RodBacterium.layoutOf(params, { kind: "capsule", length_um: long, across_um: across });
    const inside = Math.max(0, ...shellsOf(layout).map((shell) => shell.gap)) * layout.frame.u;
    return { kind: "capsule", length_um: long - 2 * inside, across_um: across - 2 * inside, inside_um: inside };
  }

  /**
   * Why one body's binding does not fit: no capsule to say how the rod lies, no turning part, a part that is no
   * flagellum, a rod of another size where the viewer chose the species, or a stated mount off the rod.
   */
  static misfit(binding, params) {
    if (binding.refused) return binding.refused;
    const { body, turning, perMicron, unit } = binding, capsule = body.capsule;
    if (!capsule || capsule.kind !== "capsule") return binding.declared ? `the shape its entry names (“${capsule?.representation_id ?? "none"}”) is no capsule, and a rod is drawn from one` : "it declares no capsule for its body, so nothing says how a rod lies in the body's frame, nor how long and how wide it is";
    if (!turning.length) return "no part of it turns on the body by a recorded angle, and each of the model's flagella is turned by one";
    const other = turning.find((part) => part.role !== null && !this.roles.includes(part.role));
    if (other) return `its entry says its part “${other.entity}” is a ${other.role}, which this model does not draw`;
    // The bound of a factor of two is the viewer's own check of the species it chose: where the run names its organism
    // (`taxon`), the size is the run's to state, and the bound goes.
    if (binding.taxon === null) {
      const membrane = this.membraneOf(binding, params), own = params.shape;
      const apart = Math.max(membrane.length_um / own.length_um, own.length_um / membrane.length_um, membrane.across_um / own.across_um, own.across_um / membrane.across_um);
      if (apart > CONVENTION.sizeFactor) return `its rod is ${lengthWords(membrane.length_um * perMicron, unit)} long and ${lengthWords(membrane.across_um * perMicron, unit)} across, more than ${CONVENTION.sizeFactor} times away from the ${words(own.length_um, "µm")} by ${words(own.across_um, "µm")} the file of ${params.species.label} draws its cell (the bound is this viewer's own, for want of a declared one${binding.declared ? ": the run names no organism" : ""})`;
    }
    const { axis, centre, half } = lieOf(capsule);
    for (const part of turning) {
      const by = byRod(part.attachment.mount.position, centre, axis, half, capsule.radius);
      // A foot that is the model's to place is not held to the rod's surface: it is put at the nearest point, where there is one.
      if (part.schematic) {
        if (!by.foot) return binding.declared ? `the mount of its part “${part.entity}”, whose foot its entry says the model places, stands on the rod's own long axis, so no one point of the rod's surface is nearest to it for the model to put a flagellum's foot at` : `the mount of its part “${part.entity}”, which the run declares an illustration, stands on the rod's own long axis, so no one point of the rod's surface is nearest to it for the model to put a flagellum's foot at`;
        continue;
      }
      // A stated mount is not moved, and stands on the declared shape.
      if (by.off > CONVENTION.mountGive * capsule.radius) return binding.declared ? `the mount of its part “${part.entity}” stands ${lengthWords(by.off, unit)} off the shape its entry names, where the entry says the part stands on its mount (the bound, a tenth of the rod's radius, is this viewer's own)` : `the mount of its part “${part.entity}” stands ${lengthWords(by.off, unit)} off the rod's surface, and a flagellum starts at the cell membrane (the bound, a tenth of the rod's radius, is this viewer's own)`;
    }
    return null;
  }

  constructor(options) {
    super(options);
    const { params, bindings } = this, perMicron = this.perMicron, B = this.bodies, P = this.count;
    // Each body's form: the cell membrane's shape. Bodies of one form share one layout and one drawing of each part.
    this.forms = [];
    this.formOf = new Int32Array(B);
    this.rowOf = new Int32Array(B);
    this.cellPlace = new Float64Array(16 * B); // the cell's frame in each body's: its middle at the capsule's, its long way along the capsule's axis
    bindings.forEach((binding, b) => {
      const shape = RodBacterium.membraneOf(binding, params), key = `${shape.length_um}|${shape.across_um}`;
      let f = this.forms.findIndex((form) => form.key === key);
      if (f < 0) {
        f = this.forms.length;
        this.forms.push(this.formFor(key, shape));
      }
      this.formOf[b] = f;
      this.rowOf[b] = this.forms[f].bodies.length;
      this.forms[f].bodies.push(b);
      const { axis, centre } = lieOf(binding.body.capsule), turn = new T.Quaternion().setFromUnitVectors(X, axis);
      composeInto(this.cellPlace, 16 * b, centre[0], centre[1], centre[2], turn.x, turn.y, turn.z, turn.w, 1);
    });
    // Each form's silhouettes, a row for each body; and its whole cells, a row for each of the few bodies drawn whole
    // (`slots`: which body each draws, or -1), each slot a drawing of its own of every object of the cell.
    for (const form of this.forms) {
      form.placings = new Placings(form.bodies.length);
      form.slots = new Int32Array(Math.min(WHOLE_SLOTS, form.bodies.length)).fill(-1);
      form.wholePlacings = new Placings(form.slots.length);
      form.wholeSets = Array.from(form.slots, () => []);
    }
    this.bodySlot = new Int32Array(B).fill(-1);
    // A flagellum's thread and its foot, in the run's length unit: the species' sizes, and the Scope view's helix and drum.
    this.thread = threadSizes(params.flagellum, 1 / perMicron);
    this.outermost = Math.max(0, ...this.forms.map((form) => form.outermost * form.unit));
    this.foot = footDrum(1 / perMicron, this.outermost, this.thread.radius);
    // Which way each thread leaves its rod, in its mount's coordinates: along the part's axis, as its entry says
    // (`leaves`), or for the convention on the side that faces away from the rod. And where its foot stands: on the
    // mount the run states; or, where the foot is the model's to place, at the point of the rod's surface nearest that
    // mount, which lies the same way from the rod.
    this.out = this.turning.map((part, p) => {
      const capsule = bindings[this.partBody[p]].body.capsule, { axis, centre, half } = lieOf(capsule), { mount, axis_in_mount: about } = part.attachment;
      const by = byRod(mount.position, centre, axis, half, capsule.radius);
      if (part.schematic && by.foot) this.moveFoot(p, by.foot[0], by.foot[1], by.foot[2]);
      const along = new T.Vector3(...about).normalize();
      if (part.leaves !== null && part.leaves !== undefined) return along.multiplyScalar(part.leaves);
      const inBody = along.clone().applyQuaternion(new T.Quaternion(...mount.orientation));
      return along.multiplyScalar(inBody.dot(new T.Vector3(...by.away)) < 0 ? -1 : 1);
    });
    // Each thread's frame in its turning part's (its rest undone, its +y the way out), and each foot's in its body's
    // (on its mount, or where the model put it): what is built along +y stands so.
    this.threadLocal = new Float64Array(16 * P);
    this.footLocal = new Float64Array(16 * P);
    const m = new T.Matrix4(), rest = new T.Matrix4(), up = new T.Matrix4(), q = new T.Quaternion(), one = new T.Vector3(1, 1, 1);
    this.turning.forEach((part, p) => {
      up.makeRotationFromQuaternion(q.setFromUnitVectors(Y, this.out[p]));
      const { position, orientation } = part.attachment.rest;
      rest.compose(new T.Vector3(...position), new T.Quaternion(...orientation), one).invert();
      m.multiplyMatrices(rest, up).toArray(this.threadLocal, 16 * p);
      const { orientation: turn } = part.attachment.mount;
      m.compose(new T.Vector3(this.feet[3 * p], this.feet[3 * p + 1], this.feet[3 * p + 2]), new T.Quaternion(...turn), one).multiply(up).toArray(this.footLocal, 16 * p);
    });
    this.threads = new Placings(P); // each thread's frame in the picture, drawn as a line
    this.tubeRows = new Placings(P); // and of the threads drawn as tubes (those of bodies near the camera), first to last
    this.tubeTints = new T.InstancedBufferAttribute(new Float32Array(3 * P), 3).setUsage(T.DynamicDrawUsage);
    this.tubeShares = new T.InstancedBufferAttribute(new Float32Array(P), 1).setUsage(T.DynamicDrawUsage);
    this.footings = new Placings(P); // each foot's
    // What colours each thread and how much of it shows, written once a frame (painted): its own dress (0), the look
    // of no value (1) or a colour (2), and its share of being drawn (1 as it is, 0 in place of its swept form).
    this.tintKind = new Uint8Array(P);
    this.tintRgb = new Float32Array(3 * P);
    this.tints = new T.InstancedBufferAttribute(new Float32Array(3 * P), 3).setUsage(T.DynamicDrawUsage);
    this.shares = new T.InstancedBufferAttribute(new Float32Array(P).fill(1), 1).setUsage(T.DynamicDrawUsage);
    this.partShare = new Float32Array(P).fill(1);
    // The envelope while a quantity of the body colours it: each body's colour (2) or the look of no value (1).
    this.skinKind = new Uint8Array(B);
    this.skinRgb = new Float32Array(3 * B);
    this.skinned = false; // whether a body's envelope is painted this frame (a level leaves the envelope glass)
    // A level in each body's cytoplasm: its share of the scale (-1: none drawn) and its colour; and the beads at each
    // motor: how many, signed, their colour, and where along their path they are (`beadClock`, the playhead's).
    this.fill = new Float32Array(B).fill(-1);
    this.fillRgb = new Float32Array(3 * B);
    this.beadCount = new Int8Array(P);
    this.beadRgb = new Float32Array(3 * P);
    this.beadClock = 0;
    this.inners = []; // the groups that draw the cell under the envelope: not drawn while its skin is
    this.lineMaterial = null;
    this.tubeMaterial = null;
    // Scratch a frame writes through: made here, once.
    this.scratch = new Float64Array(32);
    this.colour = new T.Color();
    this.ghost = new T.Color("#8a94a0");
    this.blank = new T.Color(BLANK.light[0]);
  }

  /** A form of cell: its key, its shape, its layout, its shells, the bodies of that form and what is built of it. */
  formFor(key, shape) {
    const layout = RodBacterium.layoutOf(this.params, shape), frame = layout.frame, shells = shellsOf(layout);
    // The cell's frame in micrometres as the Scope view's zones are, sized to the run's length unit: what the builders
    // draw stands in `inner`, each zone at the cell's frame's own scale; the envelope's outside in `outside`. Never drawn
    // itself: each object built in it is drawn once for every body of the form (manyOf).
    const template = new T.Group(), inner = new T.Group(), outside = new T.Group();
    template.scale.setScalar(this.perMicron);
    outside.scale.setScalar(frame.u);
    template.add(inner, outside);
    const unit = frame.u * this.perMicron;
    return { key, shape, layout, frame, unit, shells, outermost: Math.max(0, ...shells.map((shell) => shell.gap)), bodies: [], template, inner, outside, placings: null, proxy: null, proxyLocal: new T.Matrix4().makeScale(unit, unit, unit).toArray(new Float64Array(16)), skins: null, hairs: null };
  }

  get span() {
    return Math.max(0, ...this.forms.map((form) => form.shape.length_um * this.perMicron));
  }

  get reach() {
    let far = this.span / 2;
    for (let p = 0; p < this.count; p += 1) far = Math.max(far, Math.hypot(this.feet[3 * p], this.feet[3 * p + 1], this.feet[3 * p + 2]) + this.thread.length + this.thread.wave.reach);
    return far;
  }

  /** How far the model put turning part p's foot from the mount the run declares, in the run's length unit: zero for a stated mount. */
  footMoved(p) {
    return Math.hypot(this.shift[3 * p], this.shift[3 * p + 1], this.shift[3 * p + 2]);
  }

  /** Whether turning part p's thread is drawn at the frame last placed: its part is there, and the thread is not wholly its swept form. */
  threadDrawn(p) {
    return this.root.visible && this.bodyShown[this.partBody[p]] === 1 && this.partShown[p] === 1 && this.partShare[p] > 0.001;
  }

  // ------------------------------------------------------------ the layers

  /** A level shown with the first level's layers built too: the bodies not near the camera are drawn by them. */
  setLevel(level) {
    this.build(0);
    return super.setLevel(level);
  }

  buildLayer(name) {
    if (name === "silhouette") this.buildSilhouette();
    else if (name === "whole") this.buildWhole();
    else if (name === "lines") this.buildLines();
    else if (name === "tubes") this.buildTubes();
  }

  /** A group that draws the cell under the envelope in a layer: hidden while a quantity colours the envelope's skin. */
  innerOf(name) {
    const group = new T.Group();
    this.layer(name).add(group);
    group.visible = this.carrier !== "body";
    this.inners.push(group);
    return group;
  }

  /** A zone of a form's cell for what is built in the cell's frame, and the builders' context for it. */
  cellZone(form, name) {
    const zone = this.zone(name, "body", form.frame.u);
    form.inner.add(zone.root);
    return { zone, ctx: cellContext(this.hostOf(form), zone) };
  }

  /** What the Scope view's builders ask of their host (cell_dress.js): every part is drawn, and none is bound to an entity of a map. */
  hostOf(form) {
    if (form.host) return form.host;
    const everything = { has: () => true, get: () => undefined };
    form.host = { stage: { numbers: this.dress.numbers ?? lookNumbers() }, colourBy: "biology", dustFade: 1, capabilityByPart: everything, absent: new Map(), model: { get: () => null }, zones: this.zones, sceneryLooks: new Map(), neutral: neutralOf };
    form.host.bind = (entity, zone, anchor) => new Part(form.host, null, zone, anchor);
    return form.host;
  }

  /** Every object a zone of a form holds, drawn once for each body of the form, or with `slot` for the one body that slot draws whole, into a layer's group. */
  drawMany(form, zone, group, slot = null) {
    form.template.updateMatrixWorld(true);
    zone.root.traverse((object) => {
      if (!(object.isMesh || object.isLine || object.isPoints)) return;
      const many = manyOf(object, object.matrixWorld, slot === null ? form.placings : form.wholePlacings, slot);
      if (!many) return;
      group.add(many);
      if (slot === null) return;
      many.userData.base = many.visible; // shown with its slot, where it is shown at all
      form.wholeSets[slot].push(many);
    });
  }


  /** Far off: each envelope's outside as one solid form in the membrane's tone. */
  buildSilhouette() {
    const group = this.innerOf("silhouette");
    for (const form of this.forms) {
      const { zone, ctx } = this.cellZone(form, "silhouette"), membrane = ctx.part("membrane");
      membrane.add(new T.Mesh(shellSolid(form.layout, form.outermost), membrane.material({ hue: "bioMembrane", roughness: 0.35, rim: 0.5 })));
      this.drawMany(form, zone, group);
    }
    this.buildProxy();
  }

  /** A thread's middle line along +y from its foot, as the Scope view winds a flagellum's, started at no angle of its own: one for every thread. */
  get threadLine() {
    return (this.line ??= threadPoints(new T.Vector3(), Y.clone(), this.thread, 0));
  }

  /** Each thread as a line, one pixel wide whatever its distance: for while a thread to scale would be thinner than that. One draw for all. */
  buildLines() {
    const made = new T.BufferGeometry().setFromPoints(this.threadLine.points), geometry = new T.InstancedBufferGeometry();
    geometry.setAttribute("position", made.attributes.position);
    geometry.setAttribute("aSpTint", this.tints);
    geometry.setAttribute("aSpShare", this.shares);
    geometry.instanceCount = this.count;
    this.lineMaterial = placed(new T.LineBasicMaterial({ transparent: true, color: 0xffffff, toneMapped: false }), this.threads, { tinted: true });
    this.lineMaterial.userData.base = LINE_BASE;
    const line = new T.Line(geometry, this.lineMaterial);
    line.frustumCulled = false;
    line.raycast = noRaycast;
    this.lines = line;
    this.layer("lines").add(line);
    this.wear();
  }

  /** Each thread as a tube to scale: one form, an instance for every thread. */
  buildTubes() {
    const { points, steps } = this.threadLine, geometry = new T.TubeGeometry(new T.CatmullRomCurve3(points), steps * 2, this.thread.radius, 6);
    geometry.setAttribute("aSpTint", this.tubeTints);
    geometry.setAttribute("aSpShare", this.tubeShares);
    const zone = this.zone("threads", "turning", 1 / this.perMicron), material = cellContext(this.hostOf(this.forms[0]), zone).neutral({ ...THREAD_GLASS });
    // Its colour and how much of it shows are each thread's own (painted), not the zone's.
    zone.neutrals.splice(zone.neutrals.indexOf(material), 1);
    material.color.set(0xffffff);
    material.userData.base = THREAD_GLASS.opacity;
    // Only the threads of the bodies near the camera are tubes, first to last (placed): the rest are lines.
    this.tubeMaterial = placed(material, this.tubeRows, { tinted: true });
    const tubes = new T.InstancedMesh(geometry, material, 1);
    tubes.instanceMatrix = new T.InstancedBufferAttribute(new T.Matrix4().toArray(new Float32Array(16)), 16, false, this.count);
    tubes.count = 0;
    tubes.frustumCulled = false;
    tubes.raycast = noRaycast;
    this.tubes = tubes;
    this.layer("tubes").add(tubes);
    this.wear();
  }

  /**
   * What a press chooses, at every level of detail, by forms that draw nothing themselves, each instance one body or
   * one part: on a rod the run's own body, by the outside of its envelope; on a thread its turning part, by the room
   * the thread turns in (a cylinder about its axis as wide as its helix, from the top of its foot's drum to its tip),
   * since a thread drawn as a line a pixel wide is too thin to press. And the picture's own parts (a body's hairs, a
   * foot's drum), each found along the ray where the whole cell is drawn (`ownRaycast`).
   */
  buildProxy() {
    if (this.rooms) return;
    const unseen = (this.unseen = new T.MeshBasicMaterial({ colorWrite: false, depthWrite: false }));
    for (const form of this.forms) {
      const proxy = pressable(shellSolid(form.layout, form.outermost), unseen, form.bodies.length);
      proxy.userData.pick = (hit) => (Number.isInteger(hit?.instanceId) && hit.instanceId < form.bodies.length ? (this.pick?.(this.bindings[form.bodies[hit.instanceId]].body.entity) ?? null) : null);
      proxy.userData.modelBodies = true;
      form.proxy = proxy;
      this.root.add(proxy);
    }
    const { length: long, radius, wave } = this.thread, bottom = this.drumTop, height = Math.max(long - bottom, long / 2);
    const rooms = pressable(new T.CylinderGeometry(wave.reach + radius, wave.reach + radius, height, 8, 1, true), unseen, this.count);
    rooms.userData.pick = (hit) => (Number.isInteger(hit?.instanceId) && hit.instanceId < this.count ? (this.pick?.(this.turning[hit.instanceId].entity) ?? null) : null);
    rooms.userData.modelParts = true;
    this.roomLocal = new T.Matrix4().makeTranslation(0, long - height / 2, 0).toArray(new Float64Array(16));
    this.rooms = rooms;
    this.root.add(rooms);
    // The picture's own parts, found along a ray by their own numbers where the whole cell is drawn.
    const own = new T.Mesh(new T.BufferGeometry(), unseen);
    own.frustumCulled = false;
    own.raycast = (caster, out) => this.ownRaycast(own, caster, out);
    own.userData.pick = (hit) => hit?.ownId ?? null;
    this.ownProxy = own;
    this.layer("whole").add(own);
  }

  /** How high above a thread's foot its drum reaches, in the run's length unit: a press below it is the drum's, above it the thread's. */
  get drumTop() {
    return this.params.flagellum.base ? this.foot.through - this.foot.sunk : 0;
  }

  /** Nearer: the whole cell of each form as the Scope view draws it to scale, uncut, and a drum at the foot of each thread. */
  buildWhole() {
    const { params } = this, group = this.innerOf("whole");
    for (const form of this.forms) {
      const { layout } = form, { frame, parts } = layout;
      const { zone, ctx } = this.cellZone(form, "cell");
      // The envelope: the cell membrane's glass shell, and the wall and the outer membrane as clear shells outside it.
      const membrane = ctx.part("membrane");
      membrane.add(membraneShell(layout, membrane, { clip: false }));
      for (const shell of form.shells) ctx.illustrate(outerShell(layout, ctx, shell.gap, { clip: false }));
      // The inside: the chromosome as a thread through the cell's middle, and every ribosome the file counts, as the
      // Scope view draws them where a cell is not cut open: the cut stands above the cell, and every ribosome is kept.
      const above = frame.top * 4, slim = frame.equator.apothem, radius = slim * 0.42;
      const { mode, real, style, has, organelle, outline, inside, inCytoplasm, ER_FACING, GOLGI, CENTROSOME, vacuole, nm, slab, ribosome } = layout;
      buildStructures({
        ctx, mode, real, style, frame, parts, has, organelle, cut: above, outline, inside, inCytoplasm, instanced, dots,
        nucleusAt: null, erFacing: ER_FACING, golgiAt: GOLGI, centrosomeAt: CENTROSOME, vacuole,
        core: { at: new T.Vector3(frame.middle, 0, 0), radius, reach: radius + Math.max(0, frame.long / 2 - slim) * 0.8 },
        random: seeded(3103),
        fine: false, nm, slab, ribosome, ribosomeFactor: 1, keptShare: 1,
      });
      // Its hairs, all over it: kept, to be found by a press as the picture's own.
      const hairs = [], gap = (name) => form.shells.find((shell) => shell.name === name)?.gap ?? 0;
      const env = { frame, u: frame.u, real: true, cut: above, parts, random: seeded(4203), skinAt: layout.skinAt, instanced, shells: { wallGap: gap("wall"), outerGap: gap("outer") }, thinnest: 0, clear: [], clearBy: 0, glass: (options) => ctx.neutral(options), line: (options) => ctx.neutralLine(options), fan, add: (object) => (hairs.push(object), ctx.illustrate(object)) };
      for (const spec of params.hairs) APPENDAGES.pilus(env, spec, null);
      // A drawing of the whole cell for each of the few bodies near enough to be drawn whole (slots).
      for (let slot = 0; slot < form.slots.length; slot += 1) this.drawMany(form, zone, group, slot);
      form.hairs = this.hairSegments(form, hairs);
      form.hairObjects = hairs; // and the forms they are drawn with, for the outline (ownMatrices)
    }
    // The foot of each thread on its mount, where the species' file names a machine there: the Scope view's plain drum.
    if (params.flagellum.base) {
      const zone = this.zone("feet", "turning", 1 / this.perMicron), ctx = cellContext(this.hostOf(this.forms[0]), zone);
      const drum = new T.Mesh(new T.CylinderGeometry(this.foot.across, this.foot.across, this.foot.through, 14), ctx.neutral({ ...FOOT_GLASS }));
      this.drumLocal = new T.Matrix4().makeTranslation(0, this.foot.through / 2 - this.foot.sunk, 0);
      this.drumGeometry = drum.geometry;
      // One form for every drum of the bodies drawn whole, first to last (placed).
      this.drums = manyOf(drum, this.drumLocal, this.footings);
      if (this.drums) this.layer("whole").add(this.drums);
    }
    this.buildProxy();
  }

  /** Each hair of a form as a segment and a radius in the cell's frame as it stands in a body's (after the cell's place), in the run's length unit: [ax, ay, az, bx, by, bz, r] each. */
  hairSegments(form, objects) {
    form.template.updateMatrixWorld(true);
    const out = [], m = new T.Matrix4(), own = new T.Matrix4(), a = new T.Vector3(), b = new T.Vector3(), scale = new T.Vector3();
    for (const object of objects) {
      const geometry = object.geometry;
      if (!geometry?.attributes?.position) continue;
      geometry.computeBoundingBox();
      const box = geometry.boundingBox, position = geometry.attributes.position;
      let round = 0;
      for (let v = 0; v < position.count; v += 1) round = Math.max(round, Math.hypot(position.getX(v), position.getZ(v)));
      const pieces = object.isInstancedMesh ? object.count : 1;
      for (let k = 0; k < pieces; k += 1) {
        if (object.isInstancedMesh) object.getMatrixAt(k, own);
        else own.identity();
        m.multiplyMatrices(object.matrixWorld, own);
        a.set(0, box.min.y, 0).applyMatrix4(m);
        b.set(0, box.max.y, 0).applyMatrix4(m);
        scale.setFromMatrixScale(m);
        out.push(a.x, a.y, a.z, b.x, b.y, b.z, round * Math.max(scale.x, scale.z));
      }
    }
    return Float64Array.from(out);
  }

  /**
   * Where a ray meets a part the model draws that no port binds, nearest first: a body's hairs and each thread's drum,
   * each as a round rod about its own line, in the frame of the body or the foot it stands in. Its hit carries the
   * page's id of what it met (`ownId`), from the view (`own`). Nothing is made but the hit.
   */
  ownRaycast(object, caster, out) {
    if (!this.own || !this.root.visible || !object.parent?.visible) return;
    const inverse = (this.inverse ??= new T.Matrix4()), placing = (this.placing ??= new T.Matrix4()), whole = (this.whole ??= new T.Matrix4()), ray = (this.ray ??= new T.Ray());
    let best = Infinity, found = null, point = null;
    const test = (matrix, segments, from, count, what) => {
      whole.copy(object.matrixWorld).multiply(matrix);
      inverse.copy(whole).invert();
      ray.copy(caster.ray).applyMatrix4(inverse);
      const o = ray.origin, d = ray.direction;
      for (let n = from; n < from + count; n += 1) {
        const s = segments, k = 7 * n, t = rayToRod(o.x, o.y, o.z, d.x, d.y, d.z, s[k], s[k + 1], s[k + 2], s[k + 3], s[k + 4], s[k + 5], s[k + 6]);
        if (t === Infinity) continue;
        const at = ray.at(t, (this.met ??= new T.Vector3())).applyMatrix4(whole), distance = caster.ray.origin.distanceTo(at);
        if (distance < best && distance >= caster.near && distance <= caster.far) (best = distance), (found = what), (point = at.clone());
      }
    };
    const scratch = this.scratch;
    for (const form of this.forms) {
      if (!form.hairs?.length) continue;
      form.bodies.forEach((b) => {
        if (!this.bodyShown[b] || this.bodySlot[b] < 0) return; // its hairs are drawn only where it is drawn whole
        multiplyInto(scratch, 0, this.bodyMatrices, 16 * b, this.cellPlace, 16 * b);
        test(placing.fromArray(scratch), form.hairs, 0, form.hairs.length / 7, { what: "hairs", entity: this.bindings[b].body.entity });
      });
    }
    if (this.params.flagellum.base) {
      const drum = (this.drumSegment ??= Float64Array.of(0, -this.foot.sunk, 0, 0, this.foot.through - this.foot.sunk, 0, this.foot.across));
      for (let p = 0; p < this.count; p += 1) {
        const b = this.partBody[p];
        if (!this.bodyShown[b] || this.bodySlot[b] < 0) continue;
        multiplyInto(scratch, 0, this.bodyMatrices, 16 * b, this.footLocal, 16 * p);
        test(placing.fromArray(scratch), drum, 0, 1, { what: "foot", entity: this.turning[p].entity });
      }
    }
    if (!found) return;
    out.push({ distance: best, point, object, ownId: this.own(found.what, found.entity) });
  }

  // ------------------------------------------------------------ placing

  /**
   * At most WHOLE_SLOTS bodies of each form drawn whole: the nearest of those whose size asks for it, a body keeping its
   * slot while it still does; every other body is drawn as its silhouette, its threads as lines. Whether any body's
   * level changed.
   */
  assignLevels(most) {
    const { wantedLevel, bodyPixels, bodyShown, bodySlot, bodyLevel } = this, top = most ?? 0;
    for (const form of this.forms) {
      const slots = form.slots;
      for (let s = 0; s < slots.length; s += 1) {
        const b = slots[s];
        if (b >= 0 && (!bodyShown[b] || Math.min(wantedLevel[b], top) < 1)) (slots[s] = -1), (bodySlot[b] = -1);
      }
      for (let s = 0; s < slots.length; s += 1) {
        if (slots[s] >= 0) continue;
        let best = -1;
        for (const b of form.bodies) if (bodyShown[b] && bodySlot[b] < 0 && Math.min(wantedLevel[b], top) >= 1 && (best < 0 || bodyPixels[b] > bodyPixels[best])) best = b;
        if (best < 0) break;
        slots[s] = best;
        bodySlot[best] = s;
      }
    }
    let changed = false;
    for (let b = 0; b < this.bodies; b += 1) {
      const level = bodySlot[b] >= 0 ? Math.min(wantedLevel[b], top) : 0;
      if (bodyLevel[b] !== level) (bodyLevel[b] = level), (changed = true);
    }
    return changed;
  }

  placed() {
    const { bodyMatrices, partMatrices, bodyShown, partShown, partBody, cellPlace, scratch, bodySlot, bodyLevel } = this;
    let far = 0, whole = 0;
    for (const form of this.forms) {
      const proxy = form.proxy?.instanceMatrix.array ?? null, skins = form.skins, bodies = form.bodies;
      let valued = 0, blank = 0;
      for (let j = 0; j < bodies.length; j += 1) {
        const b = bodies[j];
        if (!bodyShown[b]) {
          form.placings.hide(j);
          proxy?.fill(0, 16 * j, 16 * j + 16);
          continue;
        }
        multiplyInto(scratch, 0, bodyMatrices, 16 * b, cellPlace, 16 * b);
        // Its silhouette, unless it is drawn whole.
        if (bodySlot[b] >= 0) form.placings.hide(j);
        else (form.placings.set(j, scratch), (far += 1));
        // The envelope's outside, in the cell's frame sized from its own units: what a press finds the body by, and its skin.
        multiplyInto(scratch, 16, scratch, 0, form.proxyLocal, 0);
        if (proxy) for (let n = 0; n < 16; n += 1) proxy[16 * j + n] = scratch[16 + n];
        // The skin, where a quantity of the body colours it: each body in its colour, or in the look of no value.
        if (skins && this.carrier === "body" && this.skinned) {
          const kind = this.skinKind[b], mesh = kind === 2 ? skins.valued : skins.blank, k = kind === 2 ? valued++ : blank++;
          for (let n = 0; n < 16; n += 1) mesh.instanceMatrix.array[16 * k + n] = scratch[16 + n];
          if (kind === 2) mesh.setColorAt(k, this.colour.setRGB(this.skinRgb[3 * b], this.skinRgb[3 * b + 1], this.skinRgb[3 * b + 2]));
        }
      }
      // The few bodies drawn whole, each by its slot's own drawings.
      for (let slot = 0; slot < form.slots.length; slot += 1) {
        const b = form.slots[slot], shown = b >= 0 && bodyShown[b] === 1;
        if (shown) {
          multiplyInto(scratch, 0, bodyMatrices, 16 * b, cellPlace, 16 * b);
          form.wholePlacings.set(slot, scratch);
          whole += 1;
        } else form.wholePlacings.hide(slot);
        for (const many of form.wholeSets[slot]) many.visible = shown && many.userData.base;
      }
      // A level in each body's cytoplasm, filled to its share of the scale, in its colour.
      let filled = 0;
      for (let j = 0; j < bodies.length; j += 1) {
        const b = bodies[j];
        if (!bodyShown[b] || this.fill[b] < 0) continue;
        form.fills ??= this.makeFills(form);
        multiplyInto(scratch, 0, bodyMatrices, 16 * b, cellPlace, 16 * b);
        multiplyInto(scratch, 16, scratch, 0, form.proxyLocal, 0);
        for (let n = 0; n < 16; n += 1) form.fills.instanceMatrix.array[16 * filled + n] = scratch[16 + n];
        form.fills.geometry.attributes.aSpFill.array[filled] = this.fill[b];
        form.fills.setColorAt(filled, this.colour.setRGB(this.fillRgb[3 * b], this.fillRgb[3 * b + 1], this.fillRgb[3 * b + 2]));
        filled += 1;
      }
      if (form.fills) {
        form.fills.count = filled;
        form.fills.visible = filled > 0;
        form.fills.instanceMatrix.needsUpdate = form.fills.geometry.attributes.aSpFill.needsUpdate = true;
        if (form.fills.instanceColor) form.fills.instanceColor.needsUpdate = true;
      }
      form.placings.upload();
      form.wholePlacings.upload();
      if (form.proxy) {
        form.proxy.instanceMatrix.needsUpdate = true;
        form.proxy.boundingSphere = null; // its instances moved: a press is tested against where they are now
      }
      if (skins) {
        skins.valued.count = valued;
        skins.blank.count = blank;
        skins.valued.instanceMatrix.needsUpdate = skins.blank.instanceMatrix.needsUpdate = true;
        if (skins.valued.instanceColor) skins.valued.instanceColor.needsUpdate = true;
      }
    }
    const rooms = this.rooms?.instanceMatrix.array ?? null, tints = this.tints.array, shares = this.shares.array;
    let feet = 0, tubes = 0, lines = 0;
    for (let p = 0; p < this.count; p += 1) {
      const b = partBody[p];
      if (!bodyShown[b]) {
        this.threads.hide(p);
        rooms?.fill(0, 16 * p, 16 * p + 16);
        continue;
      }
      // A drum at the foot of each thread of a body drawn whole, first to last.
      if (bodySlot[b] >= 0) {
        multiplyInto(scratch, 0, bodyMatrices, 16 * b, this.footLocal, 16 * p);
        this.footings.set(feet, scratch);
        feet += 1;
      }
      if (!partShown[p]) {
        this.threads.hide(p);
        rooms?.fill(0, 16 * p, 16 * p + 16);
        continue;
      }
      multiplyInto(scratch, 0, partMatrices, 16 * p, this.threadLocal, 16 * p);
      // A tube where its body is near (first to last, its tone and share with it), else a line.
      if (bodyLevel[b] === 2) {
        this.threads.hide(p);
        this.tubeRows.set(tubes, scratch);
        for (let n = 0; n < 3; n += 1) this.tubeTints.array[3 * tubes + n] = tints[3 * p + n];
        this.tubeShares.array[tubes] = shares[p];
        tubes += 1;
      } else (this.threads.set(p, scratch), (lines += 1));
      if (rooms) {
        multiplyInto(scratch, 16, scratch, 0, this.roomLocal, 0);
        for (let n = 0; n < 16; n += 1) rooms[16 * p + n] = scratch[16 + n];
      }
    }
    this.placeBeads();
    this.footings.upload();
    this.threads.upload();
    this.tubeRows.upload();
    this.tubeTints.needsUpdate = this.tubeShares.needsUpdate = true;
    if (this.drums) this.drums.count = feet;
    if (this.tubes) this.tubes.count = tubes;
    if (this.rooms) {
      this.rooms.instanceMatrix.needsUpdate = true;
      this.rooms.boundingSphere = null; // as the envelopes'
    }
    // Each layer drawn where a body is at its level: silhouettes for those far, whole cells near, lines and tubes.
    const shown = (name, on) => {
      const group = this.layers.get(name)?.built ? this.layers.get(name).groups[0] : null;
      if (group) group.visible = on;
    };
    shown("silhouette", far > 0);
    shown("whole", whole > 0);
    shown("lines", lines > 0);
    shown("tubes", tubes > 0);
  }

  /** Thread p's frame in the picture at the frame last placed: its foot at the origin, its +y the way out, turned by its part's recorded phase. */
  threadMatrix(p, out = new T.Matrix4()) {
    multiplyInto(this.scratch, 0, this.partMatrices, 16 * p, this.threadLocal, 16 * p);
    return out.fromArray(this.scratch);
  }

  /** Body b's cell's frame in the picture at the frame last placed: what its envelope, its hairs and its inside stand in. */
  cellMatrix(b, out = new T.Matrix4()) {
    multiplyInto(this.scratch, 0, this.bodyMatrices, 16 * b, this.cellPlace, 16 * b);
    return out.fromArray(this.scratch);
  }

  // ------------------------------------------------------------ what turns, and what colours

  /**
   * What thread p sweeps as its part turns: the ring between its helix's inside and its outside at each height along
   * the axis, from the mount to its tip, in the run's length unit. Heights are along the package's axis, whichever way
   * the thread leaves the rod.
   */
  sweptOf(p) {
    const { length: long, radius, wave } = this.thread, about = this.turning[p].attachment.axis_in_mount;
    const way = this.out[p].x * about[0] + this.out[p].y * about[1] + this.out[p].z * about[2] < 0 ? -1 : 1;
    // The helix opens over its first half turn (cell_scenery.js, threadPoints), and keeps its width from there on.
    const open = wave.pitch * 0.5, heights = [...Array.from({ length: 9 }, (_, n) => (open * n) / 8).filter((s) => s < long), long];
    const far = heights.map((s) => [wave.reach * Math.min(1, s / open) + radius, way * s]), near = heights.map((s) => [Math.max(0, wave.reach * Math.min(1, s / open) - radius), way * s]);
    // Up the far side and down the near side, as the outline of a body of revolution runs (spatial_forms.js).
    return { loops: [way > 0 ? [...far, ...near.reverse()] : [...far.reverse(), ...near]], thick: radius };
  }

  showPart(p, share) {
    this.partShare[p] = share;
  }

  clearPlaces() {
    this.fill.fill(-1);
    this.beadCount.fill(0);
    this.skinned = false;
  }

  paint(place, n, colour, share) {
    if (place === "cytoplasm") {
      this.fill[n] = share ?? -1;
      if (colour) (this.fillRgb[3 * n] = colour.r), (this.fillRgb[3 * n + 1] = colour.g), (this.fillRgb[3 * n + 2] = colour.b);
    } else if (place === "motor") {
      this.beadCount[n] = share ?? 0;
      if (colour) (this.beadRgb[3 * n] = colour.r), (this.beadRgb[3 * n + 1] = colour.g), (this.beadRgb[3 * n + 2] = colour.b);
    } else if (place === "filament") {
      this.tintKind[n] = colour === undefined ? 0 : colour === null ? 1 : 2;
      if (colour) (this.tintRgb[3 * n] = colour.r), (this.tintRgb[3 * n + 1] = colour.g), (this.tintRgb[3 * n + 2] = colour.b);
    } else if (place === "envelope") {
      this.skinned = true;
      this.skinKind[n] = colour ? 2 : 1;
      if (colour) (this.skinRgb[3 * n] = colour.r), (this.skinRgb[3 * n + 1] = colour.g), (this.skinRgb[3 * n + 2] = colour.b);
    }
  }

  /**
   * The beads at each motor that shows a flow: as many as painted, on a path that crosses the envelope along the foot's
   * way out, as long as the rod is wide, each a share of a lap apart, moving out where the count is positive and in where
   * it is negative as the playhead moves (`beadClock`), and standing still when it does.
   */
  placeBeads() {
    const { beadCount, bodyShown, partBody, bodyMatrices, footLocal, scratch } = this, { through, sunk } = this.foot;
    let drawn = 0;
    for (let p = 0; p < this.count; p += 1) {
      const count = beadCount[p], many = Math.abs(count);
      if (!many || !bodyShown[partBody[p]]) continue;
      this.beads ??= this.makeBeads();
      multiplyInto(scratch, 0, bodyMatrices, 16 * partBody[p], footLocal, 16 * p);
      const lap = Math.sign(count) * this.beadClock, middle = through / 2 - sunk, out = this.beads.instanceMatrix.array;
      for (let k = 0; k < many; k += 1) {
        const y = middle + this.beadPath * ((((k / many + lap) % 1) + 1) % 1 - 0.5), at = 16 * drawn;
        for (let n = 0; n < 12; n += 1) out[at + n] = scratch[n];
        for (let n = 0; n < 3; n += 1) out[at + 12 + n] = scratch[12 + n] + y * scratch[4 + n];
        out[at + 15] = 1;
        this.beads.setColorAt(drawn, this.colour.setRGB(this.beadRgb[3 * p], this.beadRgb[3 * p + 1], this.beadRgb[3 * p + 2]));
        drawn += 1;
      }
    }
    if (!this.beads) return;
    this.beads.count = drawn;
    this.beads.visible = drawn > 0;
    this.beads.instanceMatrix.needsUpdate = true;
    if (this.beads.instanceColor) this.beads.instanceColor.needsUpdate = true;
  }

  /**
   * The beads of every motor: one form, an instance for each bead (MOST_BEADS at each motor at most), each in its value's
   * colour. Their path is as long as the rod is wide and a bead a tenth of that across: the picture's own sizes, so that
   * they are seen where the body is.
   */
  makeBeads() {
    this.beadPath = (this.forms[0].shape.across_um / 2) * this.perMicron * 2;
    const mesh = new T.InstancedMesh(new T.IcosahedronGeometry(this.beadPath / 20, 1), new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.45 }), this.count * MOST_BEADS);
    mesh.setColorAt(0, this.colour.set(0xffffff));
    mesh.frustumCulled = false;
    mesh.raycast = noRaycast;
    this.root.add(mesh);
    return mesh;
  }

  /**
   * A form's level: its cytoplasm, a solid just inside the cell membrane, cut along the cell's length at each body's
   * share of the scale (`aSpFill`), in its value's colour, the envelope over it left as it is. Made when first wanted.
   */
  makeFills(form) {
    const { frame, BEVEL } = form.layout, geometry = shellSolid(form.layout, -Math.min(0.05 * frame.equator.apothem, BEVEL / 2));
    geometry.computeBoundingBox();
    const size = geometry.boundingBox.getSize(new T.Vector3()), axis = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2;
    const low = geometry.boundingBox.min.getComponent(axis), high = geometry.boundingBox.max.getComponent(axis), along = new T.Vector3().setComponent(axis, 1);
    geometry.setAttribute("aSpFill", new T.InstancedBufferAttribute(new Float32Array(form.bodies.length), 1).setUsage(T.DynamicDrawUsage));
    const material = new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6, transparent: true, opacity: 0.85, side: T.DoubleSide });
    material.onBeforeCompile = (shader) => {
      shader.uniforms.uSpAlong = { value: along };
      shader.uniforms.uSpSpan = { value: new T.Vector2(low, high) };
      shader.vertexShader = shader.vertexShader
        .replace("#include <common>", "#include <common>\nattribute float aSpFill;\nuniform vec3 uSpAlong;\nuniform vec2 uSpSpan;\nvarying float vSpAlong;\nvarying float vSpFill;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\n\tvSpAlong = (dot(position, uSpAlong) - uSpSpan.x) / (uSpSpan.y - uSpSpan.x);\n\tvSpFill = aSpFill;");
      shader.fragmentShader = shader.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying float vSpAlong;\nvarying float vSpFill;")
        .replace("void main() {", "void main() {\n\tif (vSpAlong > vSpFill) discard;");
    };
    material.customProgramCacheKey = () => "sp-level-fill";
    const mesh = new T.InstancedMesh(geometry, material, form.bodies.length);
    mesh.setColorAt(0, this.colour.set(0xffffff));
    mesh.count = 0;
    mesh.frustumCulled = false;
    mesh.raycast = noRaycast;
    this.root.add(mesh);
    return mesh;
  }

  /** Each thread's colour and share, as painted and as its sharpness has it, written for the graphics card once a frame. */
  painted() {
    const tints = this.tints.array, shares = this.shares.array, ghost = this.ghost, blank = this.blank;
    for (let p = 0; p < this.count; p += 1) {
      const kind = this.tintKind[p], from = kind === 2 ? null : kind === 1 ? blank : ghost;
      tints[3 * p] = from ? from.r : this.tintRgb[3 * p];
      tints[3 * p + 1] = from ? from.g : this.tintRgb[3 * p + 1];
      tints[3 * p + 2] = from ? from.b : this.tintRgb[3 * p + 2];
      shares[p] = this.partShare[p];
    }
    this.tints.needsUpdate = true;
    this.shares.needsUpdate = true;
    this.wearSkin();
  }

  /** The threads' materials as the port's share has it, and the tones of their own dress and of no value, from the palette. */
  wear() {
    const port = this.shareOf("turning");
    for (const material of [this.lineMaterial, this.tubeMaterial]) if (material) material.opacity = material.userData.base * port;
    if (this.palette) this.ghost.set(this.palette.ghost || "#8a94a0");
    this.blank.set(BLANK[this.dark ? "dark" : "light"][0]);
  }

  /**
   * The envelopes while a quantity of the body colours them: each body's outside as one surface in the illustration's
   * finish (spatial_finish.js), which shows the colour as the legend gives it and, with no value, the look of no value.
   * The cell under it is not drawn meanwhile: the skin is opaque. Made when first wanted, for each form.
   */
  wearSkin() {
    const shown = this.carrier === "body" && this.skinned;
    for (const group of this.inners) group.visible = !shown;
    for (const form of this.forms) {
      if (shown && !form.skins) form.skins = this.makeSkins(form);
      if (!form.skins) continue;
      form.skins.valued.visible = form.skins.blank.visible = shown;
    }
  }

  /** A form's skins: one in the colours of the bodies that have a value, one in the look of no value. */
  makeSkins(form) {
    const make = (blank) => {
      const geometry = shellSolid(form.layout, form.outermost), position = geometry.attributes.position, look = new Float32Array(position.count * 4);
      const inPicture = form.unit * this.scale, spacing = ringSpacing((form.shape.across_um / 2) * this.perMicron * this.scale);
      for (let v = 0; v < position.count; v += 1) {
        look[4 * v] = position.getX(v) * inPicture;
        look[4 * v + 2] = blank;
        look[4 * v + 3] = spacing;
      }
      geometry.setAttribute("aSpLook", new T.BufferAttribute(look, 4));
      const mesh = pressable(geometry, finishMaterial("illustrated", { numbers: this.dress.numbers ?? null, dark: this.dark }), form.bodies.length);
      mesh.raycast = noRaycast;
      mesh.castShadow = mesh.receiveShadow = true;
      if (!blank) mesh.setColorAt(0, this.colour.set(0xffffff));
      this.root.add(mesh);
      return mesh;
    };
    return { valued: make(0), blank: make(1), scale: this.scale };
  }

  /** The picture's units for one of the run's length units, where it changed: the skins' rings keep the finish's own size in the picture. */
  setScale(scale) {
    if (scale === this.scale) return;
    this.scale = scale;
    for (const form of this.forms) {
      if (!form.skins) continue;
      for (const mesh of [form.skins.valued, form.skins.blank]) {
        const look = mesh.geometry.attributes.aSpLook, position = mesh.geometry.attributes.position, inPicture = form.unit * scale, spacing = ringSpacing((form.shape.across_um / 2) * this.perMicron * scale);
        for (let v = 0; v < look.count; v += 1) {
          look.array[4 * v] = position.getX(v) * inPicture;
          look.array[4 * v + 3] = spacing;
        }
        look.needsUpdate = true;
      }
    }
  }

  dressed() {
    super.dressed();
    this.wear();
    for (const form of this.forms) if (form.skins) for (const mesh of [form.skins.valued, form.skins.blank]) setTheme(mesh.material, this.dark);
  }

  // ------------------------------------------------------------ what it says

  says() {
    const { params, bindings, thread, forms } = this, first = bindings[0], unit = first.unit, per = this.perMicron, file = params.species.label;
    const sourced = (keys) => {
      const names = (keys ?? []).map((key) => cite(params.sources[key])).filter(Boolean);
      return names.length ? ` (${names.join("; ")})` : "";
    };
    const spec = params.flagellum, layout = forms[0].layout, envelope = layout.envelope, n = this.count, B = this.bodies;
    const placedHere = this.turning.filter((part) => part.schematic).length;
    // The entries' own words where a part's foot is the model's to place on a frame the run states; where every such
    // frame is one the run declares an illustration (a schematic mount), the words that say so, as for the convention.
    const declared = first.declared, entriesPlace = this.turning.some((part) => part.schematic && !part.illustrated);
    const shellWords = (shell) => `the ${shell.name === "wall" ? "wall" : "outer membrane"} ${envelope?.[shell.name] ? `${Number(envelope[shell.name].at.toPrecision(3))} nm` : lengthWords(shell.gap * forms[0].unit, unit)} outside the cell membrane`;
    // Which sizes are the run's: each body's declared capsule, and what the run says it stands for.
    const capsules = [...new Set(bindings.map((binding) => `${lengthWords(binding.body.capsule.length + 2 * binding.body.capsule.radius, unit)} long and ${lengthWords(2 * binding.body.capsule.radius, unit)} across`))];
    const standsFor = [...new Set(bindings.map((binding) => binding.body.standsFor))];
    const inside = forms.find((form) => form.shape.inside_um > 0)?.shape.inside_um ?? 0;
    const taken = !declared ? "taken as the cell membrane" : standsFor.length > 1 ? "each the surface its entry names" : standsFor[0] === "outer_surface" ? `its outer surface, as the run's entries say: the cell membrane is drawn ${lengthWords(inside * per, unit)} inside it, where the species' file puts the outermost of its shells` : "the cell membrane, as the run's entries say";
    const rod = B > 1 ? `The run's own capsules, ${capsules.join("; ")}: ${taken}.` : `${capsules[0]}: the run's own capsule, ${taken}.`;
    const sizes = [
      ["The rod", `${rod.replace(/^./, (c) => c.toUpperCase())} The file of ${file} draws its cell ${words(params.shape.length_um, "µm")} long and ${words(params.shape.across_um, "µm")} across${sourced(params.shapeSources)}.`],
      ...(forms[0].shells.length ? [["Its envelope", `${forms[0].shells.map(shellWords).join(" and ")}${envelope ? `, each where the file measures it${sourced(params.parts.envelope?.sources)}` : ": the picture's choice, as in the Scope view"}.`.replace(/^t/, "T")]] : []),
      ["Its flagella", `${B > 1 ? `${n} threads on ${B} bodies, one for each turning part of the run` : `${n} ${n === 1 ? "thread" : "threads"}, one for each turning part of the run`} (the file gives ${words(spec.count)} on a cell), each ${lengthWords(thread.length, unit)} long and ${lengthWords(thread.radius * 2, unit)} wide: the middle of the ${words(spec.length_um, "µm")} and ${words(spec.width_nm, "nm")} the file gives${sourced(spec.sources)}.`],
      ...params.hairs.map((hair) => [hair.label ?? "Its hairs", `${words(hair.count)} on a cell by the file, each ${words(hair.length_um, "µm")} long and ${words(hair.width_nm, "nm")} wide${sourced(hair.sources)}; ${Math.min(Math.round(middle(hair.count)), MOST.pilus)} of them are drawn, as in the Scope view, and where they stand is the picture's choice.`]),
      ...(params.parts.ribosomes ? [["Its ribosomes", `${params.parts.ribosomes.toLocaleString("en-US")}, the file's count${params.parts.ribosome ? `, each as the two subunits the viewer measured from the Protein Data Bank's entry ${params.parts.ribosome.entry}` : ""}; where each lies is the picture's choice.`]] : []),
      ...(params.parts.chromosome_kbp ? [["Its chromosome", `One closed thread through the cell's middle, for the ${params.parts.chromosome_kbp.toLocaleString("en-US")} kbp the file gives: its width, its length and how it winds are the picture's choice.`]] : []),
    ];
    const cited = [...new Set([...(params.shapeSources ?? []), ...(params.parts.envelope?.sources ?? []), ...(spec.sources ?? []), ...params.hairs.flatMap((hair) => hair.sources ?? []), ...(params.parts.ribosome?.sources ?? [])])];
    const leaving = declared ? "along the axis its part turns about, the way the run's entry says it leaves the rod" : "along the axis its part turns about, on the side of its mount that faces away from the rod";
    const states = this.turning.some((part) => part.state);
    return {
      species: file,
      label: `${file}, a ${this.constructor.label}`,
      form: `The viewer's model of ${file}, a ${this.constructor.label}: the cell its Scope view draws, whole and to scale.`,
      moved: B > 1 ? `The run records where each of its ${B} rods is and how it is turned, and the angle${states ? " and the state" : ""} of each of their ${n} turning parts: each thread is turned by its part's angle, by the amount recorded and no more.` : `The run records where the rod is and how it is turned, and the angle${states ? " and the state" : ""} of each of its ${n} turning ${n === 1 ? "part" : "parts"}: each thread is turned by its part's angle, by the amount recorded and no more.`,
      sizes,
      // What the run did not record, and so is an illustration (answer 4): each said, and marked so by the view.
      unrecorded: ["its envelope's wall and outer membrane", ...(params.parts.ribosomes ? ["its ribosomes"] : []), ...(params.parts.chromosome_kbp ? ["its chromosome"] : []), ...(params.hairs.length ? ["its hairs"] : []), "each thread's form, length and width", ...(params.flagellum.base ? ["the drum at each thread's foot"] : [])],
      choices: [
        `Each thread stands straight out ${leaving}, as one rigid helix: it does not bend at a hook, trail behind the cell or join a bundle. The run records none of that.`,
        "A thread whose part is recorded as turning the other way is the same helix turned the other way: the run records no change of its form.",
        "How a thread waves is the Scope view's choice, and so is the hand of its helix: no source of the species' file states one.",
        "Until a thread to scale would be about a pixel and a half wide on the screen, it is drawn as a line one pixel wide, which is wider than it is.",
        ...(placedHere ? [entriesPlace ? `The run's entries say that the feet of ${placedHere === n ? "its turning parts" : `${placedHere} of its ${n} turning parts`} are the model's to place: the run records that each such part turns and by how much, and not where it stands on the rod. The model puts each such thread's foot at the point of the rod's surface nearest the mount the run declares, and the thread stands there as every thread does. A mount the run states is never moved.` : `The run declares ${placedHere === n ? "the mounts of its turning parts" : `the mounts of ${placedHere} of its ${n} turning parts`} as illustrations: it records that each such part turns and by how much, and not where the part stands on the rod. The model puts each such thread's foot at the point of the rod's surface nearest the mount the run declares, and the thread stands there as every thread does. A mount the run records is never moved.`] : []),
      ],
      // For the legend, in a line: that the run's mounts are schematic and where the model put the feet; null where every mount is stated.
      mounts: placedHere ? (entriesPlace ? `The run's entries leave ${placedHere === n ? "its parts' feet" : `the feet of ${placedHere} of its ${n} turning parts`} to the model: it puts each such thread's foot on the rod's surface, at the point nearest its mount.` : `The run's mounts are schematic${placedHere === n ? "" : ` for ${placedHere} of its ${n} turning parts`}: the model puts each such thread's foot on the rod's surface, at the point nearest its mount.`) : null,
      sources: cited.map((key) => ({ id: key, short: cite(params.sources[key]), ...params.sources[key] })).filter((source) => source.text),
    };
  }

  /**
   * What turning part p's panel says of where its thread's foot stands, where the model placed it: null for a part
   * whose mount the run states, which stands on that mount.
   */
  footSays(p) {
    const part = this.turning[p];
    if (!part?.schematic) return null;
    const lead = !part.illustrated ? "The run's entry says this part's foot is the model's to place: the run does not record where the part stands on the rod." : "The run declares this part's mount an illustration: it does not record where the part stands on the rod.";
    return `${lead} The model puts its thread's foot at the point of the rod's surface nearest that mount, ${lengthWords(this.footMoved(p), this.unit)} from it. Kept in the middle, the picture still centres on the mount the run declares; and nothing is measured to this part, since the run records no place for it.`;
  }

  /**
   * A part the model draws that no port binds, outlined as a press finds it (spatial_outline.js): { geometry, most }, the
   * form it is drawn with and room for its pieces (a body's hairs, or a foot's drum); null where it is not drawn.
   */
  ownHull(what, entity) {
    if (what === "hairs") {
      const b = this.bindings.findIndex((binding) => binding.body.entity === entity), object = b >= 0 ? this.forms[this.formOf[b]].hairObjects?.[0] : null;
      return object ? { geometry: object.geometry, most: object.isInstancedMesh ? object.count : 1 } : null;
    }
    return what === "foot" && this.drumGeometry && this.turning.some((part) => part.entity === entity) ? { geometry: this.drumGeometry, most: 1 } : null;
  }

  /** The matrices of that part's pieces in the model's own coordinates at the frame last placed, into `out`: how many, 0 where it is not drawn. */
  ownMatrices(what, entity, out) {
    const m = (this.ownScratch ??= new T.Matrix4()), piece = (this.pieceScratch ??= new T.Matrix4());
    if (what === "hairs") {
      const b = this.bindings.findIndex((binding) => binding.body.entity === entity), form = b >= 0 ? this.forms[this.formOf[b]] : null, object = form?.hairObjects?.[0];
      if (!object || !this.bodyShown[b] || this.bodySlot[b] < 0) return 0; // drawn only where its body is drawn whole
      form.template.updateMatrixWorld(true);
      const pieces = object.isInstancedMesh ? object.count : 1;
      for (let k = 0; k < pieces; k += 1) {
        if (object.isInstancedMesh) object.getMatrixAt(k, piece);
        else piece.identity();
        this.cellMatrix(b, m).multiply(object.matrixWorld).multiply(piece).toArray(out, 16 * k);
      }
      return pieces;
    }
    const p = this.turning.findIndex((part) => part.entity === entity);
    if (what !== "foot" || p < 0 || !this.drumLocal || !this.bodyShown[this.partBody[p]] || this.bodySlot[this.partBody[p]] < 0) return 0;
    multiplyInto(this.scratch, 0, this.bodyMatrices, 16 * this.partBody[p], this.footLocal, 16 * p);
    m.fromArray(this.scratch).multiply(this.drumLocal).toArray(out, 0);
    return 1;
  }

  /** What a press on a part the model draws that no port binds is answered with: a body's hairs, or the drum at a thread's foot. */
  ownSays(what) {
    const file = this.params.species.label;
    if (what === "hairs") {
      const hair = this.params.hairs[0];
      return { label: hair?.label ?? "Its hairs", lines: [`The picture's own: the viewer's model of ${file} draws ${Math.min(Math.round(middle(hair?.count ?? 0)), MOST.pilus)} hairs on each cell, each at the size the species' file gives, where the picture puts them. No port of the run binds them, and the run records nothing of them: they are no part of the run.`] };
    }
    if (what === "foot") return { label: "The drum at a thread's foot", lines: [`The picture's own: the Scope view's plain drum for the machine the species' file names at a flagellum's foot. No port of the run binds it, and the run records nothing of it: it is no part of the run. The thread above it is its turning part's.`] };
    return null;
  }

  dispose() {
    this.unseen?.dispose();
    for (const placings of [this.threads, this.footings, ...this.forms.map((form) => form.placings)]) placings?.dispose();
    super.dispose();
  }
}
