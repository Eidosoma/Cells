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
//   - where the species' file gives a flagellum's forms (filament_forms.js; VIEWER_AND_PACKAGER.md, section 19), the
//     standard picture: each thread in the form its motor's recorded turning calls for (the form its species swims by
//     while the motor turns that way, the reversed forms while it turns the other way, as it stood while it stands
//     still), each change running from the foot to the tip over the file's time, its hook bent, and the threads whose
//     motors turn the swimming way in a bundle behind the body, which end of the rod is behind read from the body's
//     recorded places; each thread turned about its own centreline by its own part's recorded angle and by nothing else
//     (thread_forms.js draws it). The forms, the hook, the bundle and the times are the file's, and the picture's own;
//   - otherwise (a file with no forms, or the visitor's choice of rigid threads): a thread stands straight out along the
//     axis its part turns about, as one rigid helix: it does not bend at a hook, trail behind the cell or join a bundle;
//     a thread whose part is recorded as turning the other way is the same helix, turned the other way by the recorded
//     phase; how it waves (the Scope view's helix), and which way round it winds, a hand no source of the file states;
//   - far off, a thread is a line one pixel wide, wider than it is.
// A part the model draws that no port binds (a body's hairs, the drum at a thread's foot) answers a press with what it
// is and that it is the picture's own (`ownSays`), never with a part of the run.
//
// The machine at a thread's foot (foot_machine.js). Where a body's entry names its organism (a taxon) and that organism's
// file names a machine at a flagellum's foot, whose own file the viewer has read and which holds, a body drawn whole and
// near enough has that machine at each thread's foot in place of the drum: the Machines side's parts at its level
// "Parts", every size the machine file's in nanometres, unscaled, about the axis the part turns about, its zero (the
// middle of the membrane it stands in) on the cell membrane. Its parts that the file names as the rotor turn with the
// thread, by the part's recorded angle and nothing else (they are placed by the thread's own frame); every other part
// stands still at the foot. A press on a part that turns answers with the turning part's own entity, which its port binds;
// a press on a part that stands is the picture's own (`motor`). Otherwise the drum stays, and the model says why
// (`machine`).

import * as T from "../three.js";
import { lookNumbers } from "../core/materials.js";
import { cellTypeOf } from "../scene/entries.js";
import { Part, cellContext, neutralOf } from "../lenses/cell_dress.js";
import { makeLayout } from "../lenses/cell_layout.js";
import { APPENDAGES, FOOT_GLASS, MOST, THREAD_GLASS, footDrum, middle, threadPoints, threadSizes, words } from "../lenses/cell_scenery.js";
import { structurePieces } from "../lenses/cell_structures.js";
import { cite } from "../lenses/machine_parts.js";
import { ROLES, roleColour } from "../lenses/machine_view.js";
import { dots, fan, instanced, seeded, tube } from "../lenses/parts/geometry.js";
import { membraneShell, outerShell, shellSolid, shellsOf } from "../lenses/parts/shells.js";
import { BLANK, finishMaterial, ringSpacing, setTheme } from "../lenses/spatial_finish.js";
import { BodyModel, FAINT, MOST_BEADS, Placings, composeInto, manyOf, multiplyInto, noRaycast, placed, pressable } from "./body_model.js";
import { CONVENTION } from "./binding.js";
import { filamentOf, newThreadState } from "./filament_forms.js";
import { FootMachine, MOTOR_DETAIL, machineProblems } from "./foot_machine.js";
import { ThreadForms } from "./thread_forms.js";
import { ENVELOPE_ORDER } from "../lenses/spatial_cloud.js";

const X = new T.Vector3(1, 0, 0), Y = new T.Vector3(0, 1, 0);
const LINE_BASE = 0.85; // how opaque a thread drawn as a line is, as the Scope view's neutral line
/** How opaque the room a thread in its forms turns in is drawn, where the thread turns too fast to be followed: as faint as the view's swept forms (spatial_body.js, SHEATH). */
// The shell a thread in its forms turns in where it turns too fast to be followed (section 19.11): as a long exposure shows
// a helix turning, a thin wall at the helix's radius, faint, and seen most at its edges; and the thread itself, drawn
// softly at its angle at that instant (never less than SOFT_THREAD of its opacity), so that a still at true speed reads
// as a cell with its bundle behind it. Both the picture's own.
const SHEATH_GLASS = 0.18;
/**
 * How a thread too fast to be followed is drawn, by strength (section 19.13): `thread`, the least share of its own opacity
 * it is drawn with at its angle at that instant, and `shell`, how opaque the faint shell it turns in is where the line of
 * sight grazes it. `held` is the strength the view draws; the others are kept for a picture beside it. As before 13
 * December 2026 (0.4 and 0.18), the bundle at true speed read as a solid shape behind a swimmer; drawn as a whisper, it
 * reads as motion behind the cell.
 */
export const FAST = Object.freeze({
  before: Object.freeze({ thread: 0.4, shell: SHEATH_GLASS }),
  lighter: Object.freeze({ thread: 0.22, shell: 0.11 }),
  whisper: Object.freeze({ thread: 0.1, shell: 0.06 }),
  held: "whisper",
});
/**
 * The colour a far body is drawn in (buildSilhouette), in each theme, the picture's own, lit as the cell is: found so
 * that on the screen it comes to what a whole cell comes to just above the size where the level changes, so that a
 * body keeps its tone as it crosses that size (VIEWER_AND_PACKAGER.md, section 19.12: measured on the demonstration,
 * bodies about 45 pixels long seen from above, a whole cell's middle #5579a3 in the light theme and #5b7ba3 in the
 * dark, the far bodies beside them within a level of it; lit, so that it follows the light as the cell does).
 */
export const FAR_TONE = { light: "#6d92ba", dark: "#7fa2cc" };
export const SOFT_THREAD = 0.4;
/** How many bodies of a form are drawn whole at once at most: the nearest of those whose size on the screen asks for it (the picture's own bound; 4 before section 19.11, which left 28 of 32 bodies of one length silhouettes). */
export const WHOLE_SLOTS = 64;
/** The level that draws the machine at each foot (its number among `levels`). */
export const MOTOR_LEVEL = 3;
/**
 * The least magnitude of the cosine of the angle between a part's axis and the normal of the rod's surface at its foot,
 * by which the machine's zero is set back along that axis (`motorShift`): an axis that lies nearer the surface than that
 * (past about 84 degrees from the normal) is taken at it. The picture's own bound.
 */
const LEAST_LEAN = 0.1;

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

/** The mean length of a geometry's edges in its own units, from at most about 2,000 of its faces (one edge each): how fine its faces are (lightOf). */
function meanEdge(geometry) {
  const p = geometry.attributes.position, index = geometry.index, count = index ? index.count : p.count, a = new T.Vector3(), b = new T.Vector3();
  const step = 3 * Math.max(1, Math.floor(count / 3 / 2000));
  let sum = 0, n = 0;
  for (let k = 0; k + 2 < count; k += step) {
    a.fromBufferAttribute(p, index ? index.getX(k) : k);
    b.fromBufferAttribute(p, index ? index.getX(k + 1) : k + 1);
    sum += a.distanceTo(b);
    n += 1;
  }
  return n ? sum / n : Infinity;
}

/**
 * How large on the screen, in pixels, a part of a whole cell is before the near level draws it in more detail (detailOf,
 * VIEWER_AND_PACKAGER.md, section 19.12): a small piece four-faced under `dot` across, eight-faced under `small` and
 * twenty-faced under `round`, a tube with fewer rings and faces under `tube` across, faces much finer than a pixel not
 * drawn under `fine`; a drawing kept until the size is `give` past the bound, either way.
 */
export const DETAIL = Object.freeze({ dot: 2.5, small: 5, round: 8, tube: 2, fine: 1, give: 0.1 });

/** How much a hair's glass is lit from within (paleHair): its pale tone, as the middle of the glass reads. */
export const HAIR_LIFT = 0.35;

/**
 * A hair's glass in its pale tone, without the darker rim of glass seen edge-on (VIEWER_AND_PACKAGER.md, section 19.12):
 * the hairs stay as thin as the species' file gives them, which on a whole or near cell is about a pixel, all edge, where
 * the rim drew each as a dense dark line; here the glass is lit a little from within (HAIR_LIFT), as its middle reads.
 */
function paleHair(material) {
  material.emissive.setScalar(HAIR_LIFT);
  material.userData.paleHair = true;
  return material;
}

/** A geometry's surface, the sum of its faces' areas, in its own units. */
function surfaceOf(geometry) {
  const p = geometry.attributes.position, index = geometry.index, count = index ? index.count : p.count, a = new T.Vector3(), b = new T.Vector3(), c = new T.Vector3();
  let sum = 0;
  for (let k = 0; k + 2 < count; k += 3) {
    a.fromBufferAttribute(p, index ? index.getX(k) : k);
    b.fromBufferAttribute(p, index ? index.getX(k + 1) : k + 1);
    c.fromBufferAttribute(p, index ? index.getX(k + 2) : k + 2);
    sum += b.sub(a).cross(c.sub(a)).length() / 2;
  }
  return sum;
}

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
  // lines until a thread is about a pixel and a half wide, and are tubes to scale from there, each foot the Scope view's
  // plain drum. Nearer still, where a body drawn whole has a machine to show at its feet (the file of the organism its
  // entry names), the machine in place of each drum, from where its widest part is 24 pixels across on the screen (the
  // picture's own threshold), judged at the body's nearest foot.
  static levels = Object.freeze([
    Object.freeze({ id: "far", layers: Object.freeze(["silhouette", "lines"]) }),
    Object.freeze({ id: "whole", layers: Object.freeze(["whole", "lines"]), from: Object.freeze({ body: 36 }) }),
    Object.freeze({ id: "near", layers: Object.freeze(["whole", "tubes"]), from: Object.freeze({ body: 125 }) }),
    Object.freeze({ id: "motor", layers: Object.freeze(["whole", "tubes", "motors"]), from: Object.freeze({ machine: 24 }) }),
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
      // The machine the species' entry names at a flagellum's foot (schema/MACHINES.md): its file is read for the level `motor`.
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
    // A thread too fast to be followed (section 19.11): the least share it is drawn with, and its shell's opacity; and the
    // threads the outline lights in its ink (BodyScene.light: chosen, under the pointer or marked, where thinner on the
    // screen than its band; a wider one is outlined), each drawn at least as SOFT_THREAD however faint the others, so that
    // a chosen thread is found as before.
    this.fast = { ...FAST[FAST.held] };
    const { params, bindings } = this, perMicron = this.perMicron, B = this.bodies, P = this.count;
    this.litPart = new Uint8Array(P);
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
      form.tiers = Array.from(form.slots, () => []); // each slot's parts drawn by their size on the screen (detailOf)
    }
    this.bodySlot = new Int32Array(B).fill(-1);
    // A flagellum's thread and its foot, in the run's length unit: the species' sizes, and the Scope view's helix and drum.
    this.thread = threadSizes(params.flagellum, 1 / perMicron);
    this.outermost = Math.max(0, ...this.forms.map((form) => form.outermost * form.unit));
    this.foot = footDrum(1 / perMicron, this.outermost, this.thread.radius);
    // The threads in their forms and the bundle (section 19), where the species' file gives a flagellum's forms and the
    // visitor has not asked for rigid threads (`threads: "rigid"`): drawn so once the view has read the motors' turning
    // (`formsLive`), and until then as the rigid helix. `formStates` and `bodyEnd` are written by the view at each frame:
    // each thread's state (filament_forms.js, threadState) and the end of each rod its bundle stands behind (sideOf).
    this.threadsAsked = options.threads === "rigid" ? "rigid" : "forms";
    this.filament = this.threadsAsked === "rigid" ? null : filamentOf(params.flagellum, 1 / perMicron);
    this.formsLive = false;
    this.threadForm = this.filament ? new ThreadForms(this.filament, P, this.thread.length + this.filament.hook.length, this.thread.radius) : null;
    this.formStates = this.filament ? this.turning.map(() => newThreadState()) : [];
    this.bodyEnd = new Float64Array(B);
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
    // Each body's long axis in its own frame, and the end of its rod its parts lean to on average (the run's own mounts:
    // +1 the end at +axis, -1 the other, 0 neither), where a bundle stands while the body does not move along its axis.
    this.axisOf = new Float64Array(3 * B);
    this.lean = new Int8Array(B);
    bindings.forEach((binding, b) => {
      const { axis } = lieOf(binding.body.capsule);
      this.axisOf.set([axis.x, axis.y, axis.z], 3 * b);
      let sum = 0;
      for (let p = this.firstPart[b]; p < this.firstPart[b + 1]; p += 1) sum += this.out[p].clone().applyQuaternion(new T.Quaternion(...this.turning[p].attachment.mount.orientation)).dot(axis);
      this.lean[b] = Math.abs(sum) > 1e-9 ? Math.sign(sum) : 0;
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
    this.inners = []; // the groups that draw the cell under the envelope: drawn under its skin too, which tints them
    this.lineMaterial = null;
    this.tubeMaterial = null;
    // Scratch a frame writes through: made here, once.
    this.scratch = new Float64Array(32);
    this.colour = new T.Color();
    this.ghost = new T.Color("#8a94a0");
    this.blank = new T.Color(BLANK.light[0]);
    // The machine at each foot (foot_machine.js): for the bodies whose entry names their organism (`motorOf`), once its
    // file is read and holds (`takeMachine`). Its parts that turn are placed by each thread's own frame (`motorTurns`),
    // its parts that stand by each foot's (`motorFeet`), a row for each foot of a body at the machine's level, first to
    // last; each row is the foot's frame with the machine's own (`motorLocal`): its nanometres in the run's length unit,
    // and its zero set back along the axis to the cell membrane where the declared capsule stands for the outer surface.
    this.motorOf = Uint8Array.from(bindings, (binding) => (binding.taxon !== null && binding.taxon !== undefined ? 1 : 0));
    this.motor = null;
    this.machineRead = null; // what reading its file gave: { data } or { error }
    this.motorShift = new Float64Array(P);
    const normal = new T.Vector3(), turn = new T.Quaternion();
    this.turning.forEach((part, p) => {
      const b = this.partBody[p], shape = this.forms[this.formOf[b]].shape;
      // Where the part's axis crosses the cell membrane as the model draws it, from the foot, along the thread's +y: the
      // membrane lies `inside_um` inside the declared surface along its normal (none where the capsule is the cell
      // membrane), and the foot stands `off` from that surface (none where the model placed it); the axis leans from the
      // normal by an angle whose cosine is `lean` (its magnitude at least LEAST_LEAN, its sign kept: a thread may leave
      // inwards). The machine's zero is set back by that much: none for a foot on a capsule that is the cell membrane.
      const capsule = bindings[b].body.capsule, { axis, centre, half } = lieOf(capsule), by = byRod([this.feet[3 * p], this.feet[3 * p + 1], this.feet[3 * p + 2]], centre, axis, half, capsule.radius);
      const off = Math.hypot(...by.away) - capsule.radius, depth = (shape.inside_um ?? 0) * perMicron + off;
      if (Math.abs(depth) < 1e-9 * capsule.radius) return;
      const cosine = this.out[p].clone().applyQuaternion(turn.set(...part.attachment.mount.orientation)).dot(normal.set(...by.away).normalize()), lean = (cosine < 0 ? -1 : 1) * Math.max(LEAST_LEAN, Math.abs(cosine));
      this.motorShift[p] = depth / lean;
    });
    this.motorLocal = new Float64Array(16 * P);
    this.motorTurns = new Placings(P);
    this.motorFeet = new Placings(P);
    this.motorRowPart = new Int32Array(P); // the turning part each row of the machines drawn now stands at
    this.motorsDrawn = 0;
    this.markTints = new T.InstancedBufferAttribute(new Float32Array(3 * P).fill(1), 3);
    this.markShares = new T.InstancedBufferAttribute(new Float32Array(P), 1).setUsage(T.DynamicDrawUsage);
    this.motorMeshes = [];
    // What a press last met of a machine, for the forms a press finds a body or a thread by to give way to it (`motorAhead`).
    this.motorMet = { found: false, distance: Infinity, body: -1, part: -1, turns: false, label: null, origin: new T.Vector3(), direction: new T.Vector3() };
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

  // The longest body and the model's reach are those of its forms and its feet, fixed once it is made: worked out once
  // (each body's level and size on the screen ask for them at every frame).
  get span() {
    return (this.longest ??= Math.max(0, ...this.forms.map((form) => form.shape.length_um * this.perMicron)));
  }

  get reach() {
    if (this.farthest === undefined) {
      // A thread in its forms is its hook longer and its widest form's helix wide: wherever it runs from its foot (into the
      // bundle or not), no point of it stands further than that from its foot.
      const longest = this.filament ? Math.max(this.thread.length + this.thread.wave.reach, this.thread.length + this.filament.hook.length + this.filament.widest) : this.thread.length + this.thread.wave.reach;
      let far = this.span / 2;
      for (let p = 0; p < this.count; p += 1) far = Math.max(far, Math.hypot(this.feet[3 * p], this.feet[3 * p + 1], this.feet[3 * p + 2]) + longest);
      this.farthest = far;
    }
    return this.farthest;
  }

  /** A thread's room across, in the run's length unit: its helix's whole width with the thread's own, as what it sweeps is (sweptOf); in its forms, the widest form's. */
  get turnRoom() {
    return 2 * (Math.max(this.thread.wave.reach, this.filament?.widest ?? 0) + this.thread.radius);
  }

  /** +1 where part p's thread leaves along +axis of its part's turn, -1 along -axis: the sense of a positive phase seen from the thread's far end is counter-clockwise where it is +1. */
  wayOf(p) {
    const about = this.turning[p].attachment.axis_in_mount, out = this.out[p];
    return out.x * about[0] + out.y * about[1] + out.z * about[2] < 0 ? -1 : 1;
  }

  /** The filament's length past its hook, in the run's length unit (the thread's length the file gives). */
  get filamentLength() {
    return this.thread.length;
  }

  /**
   * The threads drawn in their forms from now on: called by the view once it has read the motors' turning (spatial_body.js,
   * readMotors). Each thread's centreline in the bundle is written then, once (writeSpines).
   */
  goLive() {
    if (!this.threadForm || this.formsLive) return;
    this.writeSpines();
    this.formsLive = true;
  }

  /**
   * Each thread's centreline in the bundle, in its foot's frame, behind either end of its rod (thread_forms.js,
   * writeSpine), from the run's capsule and mount and the file's sizes: the clearance from the rod's axis its radius, the
   * widest form's helix and the thread's own; the convergence past its end one swimming form's pitch. Threads of one
   * capsule, foot and way out share one centreline, worked out once.
   */
  writeSpines() {
    const done = new Map(), inverse = new T.Matrix4(), turn = new T.Quaternion(), filament = this.filament, pitch = filament.forms[filament.swims.form].pitch;
    for (let p = 0; p < this.count; p += 1) {
      const capsule = this.bindings[this.partBody[p]].body.capsule, { axis, centre, half } = lieOf(capsule);
      const out = this.out[p].clone().applyQuaternion(turn.set(...this.turning[p].attachment.mount.orientation));
      const foot = [this.feet[3 * p], this.feet[3 * p + 1], this.feet[3 * p + 2]], key = [...centre, axis.x, axis.y, axis.z, half, capsule.radius, ...foot, out.x, out.y, out.z, ...this.footLocal.subarray(16 * p, 16 * p + 16)].join(",");
      if (done.has(key)) {
        this.threadForm.copySpine(done.get(key), p);
        continue;
      }
      inverse.fromArray(this.footLocal, 16 * p).invert();
      this.threadForm.writeSpine(p, { centre, axis: [axis.x, axis.y, axis.z], half, radius: capsule.radius, clear: capsule.radius + filament.widest + this.thread.radius, foot, out: [out.x, out.y, out.z], toFoot: inverse, pitch });
      done.set(key, p);
    }
  }

  /** How far the model put turning part p's foot from the mount the run declares, in the run's length unit: zero for a stated mount. */
  footMoved(p) {
    return Math.hypot(this.shift[3 * p], this.shift[3 * p + 1], this.shift[3 * p + 2]);
  }

  /** Whether turning part p's thread is drawn at the frame last placed: its part is there, and the thread is not wholly its swept form. */
  threadDrawn(p) {
    return this.root.visible && this.bodyShown[this.partBody[p]] === 1 && this.partShown[p] === 1 && this.partShare[p] > 0.001;
  }

  // ------------------------------------------------------------ the machine at each foot

  /** The machine's widest part across, in the run's length unit, where one is drawn at the feet of some body; else null (no level shows it). */
  get machineSpan() {
    return this.motor && this.motorOf.some(Boolean) ? (this.motor.widest * this.perMicron) / 1000 : null;
  }

  /** The machine's file to read (the species entry's `file`, beside the page), where a body names its organism and it is not read yet; else null. */
  machineFile() {
    return this.params.machine && this.motorOf.some(Boolean) && !this.machineRead ? this.params.machine.file : null;
  }

  /**
   * What reading the machine's file gave: { data } or { error }. Once. Where it holds (its own rules, `problemsOf`), its
   * parts are built in nanometres (foot_machine.js) and each foot's frame for it is set: from now on a body near enough
   * asks for the machine's level. Nothing of it is drawn until that level is built.
   */
  takeMachine(read) {
    if (this.machineRead) return;
    this.machineRead = { ...(read ?? { error: new Error("nothing was read") }) };
    if (!this.machineRead.data) return;
    this.machineRead.problems = machineProblems(this.machineRead.data);
    if (this.machineRead.problems.length) return;
    this.motor = new FootMachine(this.params.machine, this.machineRead.data, { level: MOTOR_DETAIL });
    const nm = this.perMicron / 1000, m = new T.Matrix4(), back = new T.Matrix4();
    for (let p = 0; p < this.count; p += 1) m.makeScale(nm, nm, nm).premultiply(back.makeTranslation(0, -this.motorShift[p], 0)).toArray(this.motorLocal, 16 * p);
  }

  /**
   * The machine at a thread's foot, for the card and the legend: { id, label, called, file, species: { id, label }, taxon,
   * drawn, why }. `drawn` is whether the machine is drawn at the feet of the bodies shown (where they are near enough);
   * `why` the words where it is not (the drum stays), null where it is. `taxon` is the one the run's entries name, or null.
   */
  get machine() {
    const entry = this.params.machine, taxon = this.bindings.find((binding) => binding.taxon !== null && binding.taxon !== undefined)?.taxon ?? null;
    const drawn = Boolean(this.motor) && this.motorOf.some(Boolean);
    return { id: entry?.id ?? null, label: entry?.label ?? null, called: entry?.called ?? null, file: entry?.file ?? null, species: { id: this.params.species.id, label: this.params.species.label }, taxon, drawn, why: drawn ? null : this.machineWhy() };
  }

  /** Why the machine is not drawn at the feet, in words that follow "The machine at each thread's foot is not drawn:"; null where it is. */
  machineWhy() {
    const entry = this.params.machine, label = this.params.species.label;
    if (!entry) return `the species' file of ${label} names no machine at a flagellum's foot`;
    if (!this.motorOf.some(Boolean)) return `the run names no organism, and the viewer draws an organism's machine only where the run names it`;
    const read = this.machineRead;
    if (!read) return `its file (${entry.file}) is still being read`;
    if (!read.data) return `its file (${entry.file}) could not be read: ${read.error?.message ?? String(read.error)}`;
    if (read.problems?.length) return `its file (${entry.file}) does not hold: ${read.problems.slice(0, 3).join("; ")}${read.problems.length > 3 ? `; and ${read.problems.length - 3} more` : ""}`;
    return this.motor ? null : `its file (${entry.file}) was not drawn`;
  }

  /** The labels of the machine's parts drawn at a turning part's foot, as its file gives them: { turning, still }; null where none is drawn there. */
  motorParts(entity) {
    const p = this.turning.findIndex((part) => part.entity === entity);
    return this.motor && p >= 0 && this.motorOf[this.partBody[p]] ? this.motor.labels : null;
  }

  /** Whether body b is drawn at the machine's level now: drawn whole, near enough, with a machine to show. */
  atMotor(b) {
    return this.motor !== null && this.motorOf[b] === 1 && this.bodySlot[b] >= 0 && this.bodyLevel[b] === MOTOR_LEVEL;
  }

  /** The row of the parts that stand of the machine at part p's foot, into the scratch at 16: its body's frame, the foot's, the machine's own. */
  footRow(p) {
    multiplyInto(this.scratch, 0, this.bodyMatrices, 16 * this.partBody[p], this.footLocal, 16 * p);
    multiplyInto(this.scratch, 16, this.scratch, 0, this.motorLocal, 16 * p);
    return 16;
  }

  /** The row of the parts that turn of the machine at part p's foot, into the scratch at 16: the thread's own frame (the recorded angle turns it), the machine's own. */
  turnRow(p) {
    multiplyInto(this.scratch, 0, this.partMatrices, 16 * p, this.threadLocal, 16 * p);
    multiplyInto(this.scratch, 16, this.scratch, 0, this.motorLocal, 16 * p);
    return 16;
  }

  /** How far along its own +y the thread of part p begins at the machine's level, in the run's length unit: where the machine's turning line ends. */
  threadStart(p) {
    return (this.motor.top * this.perMicron) / 1000 - this.motorShift[p];
  }

  // ------------------------------------------------------------ the layers

  /** A level shown with the first level's layers built too: the bodies not near the camera are drawn by them. */
  setLevel(level) {
    this.build(0);
    return super.setLevel(level);
  }

  buildLayer(name) {
    if (name === "whole") return this.buildWhole(); // in pieces, a form of cell each
    if (name === "silhouette") this.buildSilhouette();
    else if (name === "lines") this.buildLines();
    else if (name === "tubes") this.buildTubes();
    else if (name === "motors") this.buildMotors();
    return null;
  }

  /** A group that draws the cell under the envelope in a layer: drawn under the skin while a quantity colours it, tinted. */
  innerOf(name) {
    const group = new T.Group();
    this.layer(name).add(group);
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
    for (const piece of this.drawnPieces(form, zone, group, slot)) void piece;
  }

  /** The same in pieces, an object each. */
  *drawnPieces(form, zone, group, slot) {
    form.template.updateMatrixWorld(true);
    const objects = [];
    zone.root.traverse((object) => objects.push(object));
    for (const object of objects) {
      if (!(object.isMesh || object.isLine || object.isPoints)) continue;
      // What draws nothing (a form a press in the Scope view finds the chromatin by, no colour and no depth) is not drawn:
      // nothing presses it here, and it was a draw a body for no mark (VIEWER_AND_PACKAGER.md, section 19.12).
      if ([].concat(object.material ?? []).every((material) => material.colorWrite === false && material.depthWrite === false)) continue;
      // (Every slot's drawing of an object reads the pieces' matrices and colours the first made.)
      const drawn = slot === null ? null : (form.drawn ??= new Map()), many = manyOf(object, object.matrixWorld, slot === null ? form.placings : form.wholePlacings, slot, drawn?.get(object));
      if (!many) continue;
      if (drawn && !drawn.has(object)) drawn.set(object, many);
      group.add(many);
      yield;
      if (slot === null) continue;
      many.userData.base = many.visible; // shown with its slot, where it is shown at all
      form.wholeSets[slot].push(many);
      if (form.hairObjects?.includes(object)) this.hairOf(form, zone, object, many, slot);
      // What is finer than a pixel at the whole level is drawn lighter there, and at the near level while it is still
      // small on the screen: each part's drawings by its size there (detailOf), one of them shown (showTiers).
      const tiers = this.detailOf(form, zone, object, many, slot);
      if (!tiers) continue;
      many.userData.lod = "near";
      for (const tier of tiers) {
        if (!tier.mesh || tier.mesh === many) continue;
        tier.mesh.userData = { ...many.userData, lod: tier.lod };
        group.add(tier.mesh);
        form.wholeSets[slot].push(tier.mesh);
      }
      const entry = { meshes: tiers.map((tier) => tier.mesh), from: tiers.map((tier) => tier.from), shown: -1 };
      // Many small pieces at their lightest, and an opaque form's lightest (the chromosome's): every body's in one draw
      // (crowdOf), not a draw a body. What is seen through stays a draw a body, drawn from far to near.
      if (tiers.length >= 3 || (tiers[0].mesh && !many.material.transparent && !object.isInstancedMesh)) entry.crowd = this.crowdOf(form, object, many, group);
      form.tiers[slot].push(entry);
    }
  }

  /**
   * Every body's small pieces of one kind (the ribosomes' subunits) at their lightest, four-faced (detailOf), in one draw
   * for all the form's bodies drawn so (VIEWER_AND_PACKAGER.md, section 19.12): the pieces' four-faced forms set once in
   * one form, each at its piece's place and in its piece's colour, flat as they were, and that form drawn once for each
   * such body by its row of the whole cells' placings (`aSpRow`, one an instance, written where the bodies drawn so
   * change: crowdRows). A draw a body of some 6,800 forms of four faces each kept the graphics card waiting.
   */
  crowdOf(form, object, many, group) {
    const crowds = (form.crowds ??= new Map());
    if (crowds.has(object)) return crowds.get(object);
    if (!object.isInstancedMesh) return this.crowdOne(form, object, many, group);
    const tetra = form.lightGeometries.get(object)[0].geometry, pieces = object.count, local = object.matrixWorld;
    // A four-faced form's four corners (its faces flat: the material draws each face by its own slope).
    const corners = [], p = tetra.attributes.position;
    for (let i = 0; i < p.count; i += 1) {
      const v = new T.Vector3().fromBufferAttribute(p, i);
      if (!corners.some((c) => c.distanceToSquared(v) < 1e-18)) corners.push(v);
    }
    const n = corners.length;
    const position = new Float32Array(3 * n * pieces), color = new Float32Array(3 * n * pieces), index = new Uint32Array(12 * pieces);
    const m = new T.Matrix4(), own = new T.Matrix4(), c = new T.Color(1, 1, 1), middle = new T.Vector3(), e = m.elements;
    for (const corner of corners) middle.add(corner);
    middle.divideScalar(n);
    // Each face wound outwards, as the form's own were: the same for every piece.
    const faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]].flatMap(([a, b, d]) => (corners[b].clone().sub(corners[a]).cross(corners[d].clone().sub(corners[a])).dot(corners[a].clone().sub(middle)) > 0 ? [a, b, d] : [a, d, b]));
    for (let k = 0; k < pieces; k += 1) {
      object.getMatrixAt(k, own);
      m.multiplyMatrices(local, own);
      if (object.instanceColor) object.getColorAt(k, c);
      for (let i = 0, at = 3 * k * n; i < n; i += 1, at += 3) {
        const { x, y, z } = corners[i]; // moved by the piece's matrix, whose last row is 0, 0, 0, 1
        for (let j = 0; j < 3; j += 1) position[at + j] = e[j] * x + e[4 + j] * y + e[8 + j] * z + e[12 + j];
        color[at] = c.r;
        color[at + 1] = c.g;
        color[at + 2] = c.b;
      }
      for (let f = 0; f < 12; f += 1) index[12 * k + f] = k * n + faces[f];
    }
    const geometry = new T.InstancedBufferGeometry();
    geometry.setIndex(new T.BufferAttribute(index, 1));
    geometry.setAttribute("position", new T.BufferAttribute(position, 3));
    geometry.setAttribute("color", new T.BufferAttribute(color, 3));
    const rows = new T.InstancedBufferAttribute(new Float32Array(form.slots.length), 1);
    rows.setUsage(T.DynamicDrawUsage);
    geometry.setAttribute("aSpRow", rows);
    geometry.instanceCount = 0;
    const from = many.material, material = from.clone();
    material.onBeforeCompile = from.onBeforeCompile;
    material.customProgramCacheKey = from.customProgramCacheKey;
    material.vertexColors = Boolean(object.instanceColor);
    material.flatShading = true;
    const mesh = new T.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.raycast = noRaycast;
    mesh.renderOrder = many.renderOrder;
    mesh.castShadow = many.castShadow;
    mesh.receiveShadow = many.receiveShadow;
    if (many.customDepthMaterial) mesh.customDepthMaterial = many.customDepthMaterial;
    mesh.visible = false;
    mesh.userData.crowd = true;
    group.add(mesh);
    const crowd = { mesh, rows, from, n: 0, pieces };
    crowds.set(object, crowd);
    return crowd;
  }

  /** A crowd of one opaque form at its lightest (crowdOf): its lighter faces set once where the form stands in the cell, drawn once for each body drawn so. */
  crowdOne(form, object, many, group) {
    const light = form.lightGeometries.get(object)[0].geometry, made = light.clone().applyMatrix4(object.matrixWorld), geometry = new T.InstancedBufferGeometry();
    if (made.index) geometry.setIndex(made.index);
    for (const name of ["position", "normal"]) if (made.attributes[name]) geometry.setAttribute(name, made.attributes[name]);
    const rows = new T.InstancedBufferAttribute(new Float32Array(form.slots.length), 1);
    rows.setUsage(T.DynamicDrawUsage);
    geometry.setAttribute("aSpRow", rows);
    geometry.instanceCount = 0;
    const from = many.material, material = from.clone();
    material.onBeforeCompile = from.onBeforeCompile;
    material.customProgramCacheKey = from.customProgramCacheKey;
    const mesh = new T.Mesh(geometry, material);
    for (const key of ["frustumCulled", "raycast", "renderOrder", "castShadow", "receiveShadow", "customDepthMaterial"]) mesh[key] = many[key];
    mesh.frustumCulled = false;
    mesh.visible = false;
    mesh.userData.crowd = true;
    group.add(mesh);
    const crowd = { mesh, rows, from, n: 0 };
    form.crowds.set(object, crowd);
    return crowd;
  }

  /** Which bodies each crowd of a form draws (crowdOf): those whose pieces of its kind are at their lightest now. */
  crowdRows(form) {
    if (!form.crowds) return;
    for (const crowd of form.crowds.values()) crowd.n = 0;
    for (let slot = 0; slot < form.slots.length; slot += 1) for (const entry of form.tiers[slot]) if (entry.crowd && entry.shown === 0) entry.crowd.rows.array[entry.crowd.n++] = slot;
    for (const crowd of form.crowds.values()) {
      crowd.mesh.geometry.instanceCount = crowd.n;
      crowd.mesh.visible = crowd.n > 0;
      crowd.rows.needsUpdate = true;
    }
  }

  /**
   * The drawings of an object of a whole cell, lightest first, each with the length of the cell on the screen (in pixels)
   * from which it is shown at the near level (VIEWER_AND_PACKAGER.md, section 19.12): the whole level (a body at most 125
   * pixels long) shows the first, the motor level the last, the full drawing, and the near level the one its size on the
   * screen asks for, so that a part's detail follows its size there. Null for an object drawn as it is at every level.
   *  - many small pieces (the ribosomes: a few hundred and more): a four-faced form at the piece's own middle that covers
   *    as much of the screen as the piece, on the mean over every way it is seen (its surface the piece's: a convex form's
   *    mean shadow is a quarter of its surface), while a piece is under DETAIL.dot pixels across; an eight-faced one of
   *    the same surface while it is under DETAIL.small, a twenty-faced one under DETAIL.round; the full piece above, so
   *    that the cell reads in the same tone
   *  - a tube (the chromosome): a quarter of its rings and three faces round, at its own width and path, while it is
   *    under DETAIL.tube pixels across; the full tube above
   *  - an object whose faces are much finer than a pixel at the whole level (the messenger threads, a few nanometres
   *    across): not drawn while its faces are under DETAIL.fine pixels on the screen; drawn above
   * Each made once with its slot, never at a frame.
   */
  detailOf(form, zone, object, many, slot) {
    const made = (form.lightGeometries ??= new Map()), cell = form.layout.frame.long * new T.Vector3().setFromMatrixScale(zone.root.matrixWorld).x;
    const scale = new T.Vector3().setFromMatrixScale(object.matrixWorld).x, g = object.geometry;
    let kinds = made.get(object);
    if (kinds === undefined) {
      kinds = null;
      const triangles = (g.index ? g.index.count : g.attributes.position.count) / 3, glass = [].concat(object.material)[0];
      if (object.isMesh && !object.isInstancedMesh && (object.renderOrder === 6 || object.renderOrder === 7) && glass?.transparent && glass.side === T.DoubleSide) {
        // The envelope's glass at the whole level (a body at most 125 pixels long): each of its three shells drawn from
        // both sides in one pass, in a material of its own (envelopeOf), not in two, its back and then its front; near,
        // each in its two passes as the Scope view draws it.
        kinds = [{ geometry: g, material: "envelope", from: 0, lod: "whole" }, { geometry: null, from: 0, lod: "near" }];
      } else if (object.isInstancedMesh && object.count >= 300) {
        g.computeBoundingSphere();
        const middle = g.boundingSphere.center, surface = surfaceOf(g), across = (2 * g.boundingSphere.radius * scale) / cell;
        // A regular four-faced form of circumradius R has a surface of 8 R^2 / sqrt(3); an eight-faced one, 4 sqrt(3) R^2;
        // a twenty-faced one, 9.5745 R^2.
        kinds = [
          { geometry: new T.TetrahedronGeometry(Math.sqrt((surface * Math.sqrt(3)) / 8), 0).translate(middle.x, middle.y, middle.z), from: 0, lod: "whole" },
          { geometry: new T.OctahedronGeometry(Math.sqrt(surface / (4 * Math.sqrt(3))), 0).translate(middle.x, middle.y, middle.z), from: DETAIL.dot / across, lod: "between" },
          { geometry: new T.IcosahedronGeometry(Math.sqrt(surface / 9.5745), 0).translate(middle.x, middle.y, middle.z), from: DETAIL.small / across, lod: "between" },
          { geometry: null, from: DETAIL.round / across, lod: "near" },
        ];
      } else if (object.isMesh && g.type === "TubeGeometry" && triangles > 4000) {
        const q = g.parameters, across = (2 * q.radius * scale) / cell;
        kinds = [
          { geometry: tube(q.path, Math.max(16, Math.round(q.tubularSegments / 4)), q.radius, 3, q.closed), from: 0, lod: "whole" },
          { geometry: null, from: DETAIL.tube / across, lod: "near" },
        ];
      } else if (object.isMesh && triangles > 20000) {
        const edge = (meanEdge(g) * scale) / cell;
        if (edge * 125 < 1 / 4) kinds = [{ geometry: "none", from: 0, lod: null }, { geometry: null, from: DETAIL.fine / edge, lod: "near" }];
      }
      made.set(object, kinds);
    }
    return kinds && kinds.map((kind) => ({ mesh: kind.geometry === null ? many : kind.geometry === "none" ? null : this.lighter(kind.geometry, many, slot, kind.material === "envelope" ? this.envelopeOf(form, many.material) : many.material), from: kind.from, lod: kind.lod }));
  }

  /**
   * A shell of a form's envelope at the whole level (detailOf): the shell's own material, placed as it is, both its
   * sides drawn in one pass (three.js draws a see-through form seen from both sides in two, its back and then its front:
   * at the whole level 203 draws of 328 on the public example's opening, and most of its frame,
   * VIEWER_AND_PACKAGER.md, section 19.12), its colours set with the shell's own (dressed). One for every slot of the form.
   */
  envelopeOf(form, from) {
    const glass = (form.envelope ??= new Map());
    if (glass.has(from)) return glass.get(from);
    const own = from.clone();
    own.onBeforeCompile = from.onBeforeCompile;
    own.customProgramCacheKey = from.customProgramCacheKey;
    own.forceSinglePass = true;
    glass.set(from, own);
    return own;
  }

  /**
   * A slot's hairs with a material of their own, whose strength follows the hairs' width on the screen (hairStrength,
   * VIEWER_AND_PACKAGER.md, section 19.12): a hair is as wide as the species' file gives it, a fraction of a pixel on a
   * whole cell, and drawn at a whole pixel's strength there each one gathered with the others into a halo stronger than
   * the cell. Its colours are the form's hairs' own, set again with them (dressed).
   */
  hairOf(form, zone, object, many, slot) {
    const from = object.material, own = from.clone();
    own.onBeforeCompile = from.onBeforeCompile;
    own.customProgramCacheKey = from.customProgramCacheKey;
    many.material = own;
    const cell = form.layout.frame.long * new T.Vector3().setFromMatrixScale(zone.root.matrixWorld).x, scale = new T.Vector3().setFromMatrixScale(object.matrixWorld).x;
    const g = object.geometry, radius = g.parameters?.radiusTop ?? (g.computeBoundingBox(), Math.min(g.boundingBox.max.x - g.boundingBox.min.x, g.boundingBox.max.z - g.boundingBox.min.z) / 2);
    (form.hairSlots ??= [])[slot] = { mesh: many, from, across: (2 * radius * scale) / cell, strength: 1 };
    many.userData.thin = true; // drawn over a cloud (spatial_cloud.js)
  }

  /**
   * How strongly a slot's hairs are drawn (hairOf): as much of a pixel as a hair is wide on the screen there, at most a
   * whole one (a hair a third of a pixel wide at a third of its strength), so that the hairs fade with distance and do
   * not gather; full where nothing judged the body's size on a screen. Whether it changed.
   */
  hairStrength(form, slot, b) {
    const hair = form.hairSlots?.[slot];
    if (!hair) return false;
    const pixels = b >= 0 && this.bodyPixels[b] > 0 ? this.bodyPixels[b] * form.shape.length_um * this.perMicron : Infinity;
    const strength = Math.min(1, hair.across * pixels);
    if (Math.abs(strength - hair.strength) < 0.01) return false;
    hair.strength = strength;
    hair.mesh.material.opacity = hair.from.opacity * strength;
    return true;
  }

  /** A lighter drawing of `many` (an object of a slot's whole cell): `light`'s faces at this slot's row, with the full drawing's own pieces and colours (nothing of them copied). */
  lighter(light, many, slot, material = many.material) {
    const geometry = new T.BufferGeometry();
    if (light.index) geometry.setIndex(light.index);
    for (const [name, attribute] of Object.entries(light.attributes)) geometry.setAttribute(name, attribute);
    geometry.setAttribute("aSpRow", new T.BufferAttribute(new Float32Array(light.attributes.position.count).fill(slot), 1));
    const mesh = new T.InstancedMesh(geometry, material, 1);
    mesh.instanceMatrix = many.instanceMatrix;
    if (many.instanceColor) mesh.instanceColor = many.instanceColor;
    mesh.count = many.count;
    for (const key of ["frustumCulled", "raycast", "castShadow", "receiveShadow", "customDepthMaterial", "renderOrder", "visible"]) mesh[key] = many[key];
    return mesh;
  }

  /**
   * Which of a part's drawings (detailOf) a body at `level`, its cell `pixels` long on the screen, shows: the lightest at
   * the whole level, the full one at the motor level and where nothing was judged on a screen (pixels not known), and at
   * the near level the one its size asks for, the one shown kept until the size is clearly another's (DETAIL.give).
   */
  tierOf(entry, level, pixels) {
    const last = entry.from.length - 1;
    if (level <= 1) return 0;
    if (level >= MOTOR_LEVEL || !(pixels > 0)) return last;
    let k = 0;
    for (let j = 1; j <= last; j += 1) if (pixels >= entry.from[j] * (j <= entry.shown ? 1 - DETAIL.give : 1 + DETAIL.give)) k = j;
    return k;
  }

  /** Each part of a slot's whole cell drawn as body `b`'s level and size ask (tierOf), or none where `b` is -1: whether any changed (`always`: set again whatever was shown). */
  showTiers(form, slot, b, always = false) {
    const level = b >= 0 ? this.bodyLevel[b] : 0, pixels = b >= 0 ? this.bodyPixels[b] * form.shape.length_um * this.perMicron : 0;
    let changed = false;
    for (const entry of form.tiers[slot]) {
      const k = b >= 0 ? this.tierOf(entry, level, pixels) : -1;
      if (k === entry.shown && !always) continue;
      changed ||= k !== entry.shown;
      entry.shown = k;
      // (The lightest of a kind drawn in a crowd for every body is not drawn by the slot: crowdRows.)
      entry.meshes.forEach((mesh, j) => mesh && (mesh.visible = j === k && !(j === 0 && entry.crowd) && Boolean(mesh.userData.base)));
    }
    return changed;
  }

  /**
   * At a frame whose levels did not change (BodyScene.fit): each body drawn near takes the drawings its size on the
   * screen now asks for (showTiers). Whether any changed; nothing is made, and a body whose drawings stand is untouched.
   */
  detail() {
    let changed = false;
    for (const form of this.forms) {
      let tiers = false;
      for (let slot = 0; slot < form.slots.length; slot += 1) {
        const b = form.slots[slot];
        if (!(b >= 0 && this.bodyShown[b] === 1)) continue;
        if (this.bodyLevel[b] > 1 && this.bodyLevel[b] < MOTOR_LEVEL) tiers = this.showTiers(form, slot, b) || tiers;
        changed = this.hairStrength(form, slot, b) || changed; // its hairs as strong as they are wide on the screen
      }
      if (tiers) this.crowdRows(form);
      changed ||= tiers;
    }
    return changed;
  }


  /**
   * Far off: each cell in the tone a whole cell comes to on the screen just above the size where the level changes
   * (FAR_TONE, measured; VIEWER_AND_PACKAGER.md, section 19.12), lit as the cell is: one solid form of its envelope's
   * outside, as before, no longer in the membrane's teal, so that a body keeps its tone as it crosses that size. One
   * form a body, as before: the far level costs what it did.
   */
  buildSilhouette() {
    const group = this.innerOf("silhouette");
    for (const form of this.forms) {
      const { zone, ctx } = this.cellZone(form, "silhouette"), membrane = ctx.part("membrane");
      // Entered in the membrane's part, so that it fades with it where the other port carries a colour; its colour is set
      // after the part's colours, in the page's theme (dressed); no rim, as a whole cell's middle has none.
      const tone = membrane.material({ hue: null, roughness: 0.42, rim: 0 });
      (this.farTones ??= []).push(tone);
      membrane.add(new T.Mesh(shellSolid(form.layout, form.outermost), tone));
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
    // And each thread in its form (thread_forms.js), placed by its foot's frame: shown in place of the rigid line once the
    // motors' turning is read (placed). The same rows, colours and shares as the rigid line's.
    if (this.threadForm) {
      const formed = this.threadForm.lineGeometry();
      formed.setAttribute("aSpTint", this.tints);
      formed.setAttribute("aSpShare", this.shares);
      formed.setAttribute("aSpPart", new T.InstancedBufferAttribute(Float32Array.from({ length: this.count }, (_, p) => p), 1));
      this.formLineMaterial = placed(this.threadForm.formed(new T.LineBasicMaterial({ transparent: true, color: 0xffffff, toneMapped: false })), this.threads, { tinted: true });
      this.formLineMaterial.userData.base = LINE_BASE;
      const formLine = new T.Line(formed, this.formLineMaterial);
      formLine.frustumCulled = false;
      formLine.raycast = noRaycast;
      formLine.visible = false;
      this.formLines = formLine;
      this.layer("lines").add(formLine);
      this.buildSheaths();
    }
    this.wear();
  }

  /**
   * The room each thread's helix turns in, about its centreline as it is drawn (thread_forms.js, `sheath`): where a thread
   * in its forms turns too fast to be followed, this stands in its place, faded in by the lens's sharpness for the part as
   * the view's swept form is for a rigid thread (whose swept form stands about the part's axis, which a thread in the bundle
   * has left). One form, an instance for each thread shown so, first to last; clear glass in the thread's own colour.
   */
  buildSheaths() {
    if (this.sheaths || !this.threadForm) return;
    const P = this.count, geometry = this.threadForm.tubeGeometry(8);
    this.sheathRows = new Placings(P);
    this.sheathTints = new T.InstancedBufferAttribute(new Float32Array(3 * P), 3).setUsage(T.DynamicDrawUsage);
    this.sheathShares = new T.InstancedBufferAttribute(new Float32Array(P), 1).setUsage(T.DynamicDrawUsage);
    this.sheathPart = new T.InstancedBufferAttribute(new Float32Array(P), 1).setUsage(T.DynamicDrawUsage);
    geometry.setAttribute("aSpTint", this.sheathTints);
    geometry.setAttribute("aSpShare", this.sheathShares);
    geometry.setAttribute("aSpPart", this.sheathPart);
    const material = new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.4, metalness: 0, transparent: true, opacity: this.fast.shell, depthWrite: false, side: T.DoubleSide });
    material.userData.base = this.fast.shell;
    // A thin wall: seen most where the line of sight grazes it, a fifth of that where it looks straight through.
    material.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace("#include <opaque_fragment>", "float spFacing = abs(dot(normalize(normal), normalize(vViewPosition)));\ndiffuseColor.a *= mix(0.2, 1.0, pow(1.0 - spFacing, 2.0));\n#include <opaque_fragment>");
    };
    material.customProgramCacheKey = () => "cells-sheath-wall";
    this.sheathMaterial = placed(this.threadForm.formed(material, { sheath: true }), this.sheathRows, { tinted: true });
    const mesh = new T.InstancedMesh(geometry, this.sheathMaterial, 1);
    mesh.instanceMatrix = new T.InstancedBufferAttribute(new T.Matrix4().toArray(new Float32Array(16)), 16, false, P);
    mesh.count = 0;
    mesh.frustumCulled = false;
    mesh.raycast = noRaycast;
    mesh.visible = false;
    mesh.userData.thin = true; // drawn over a cloud (spatial_cloud.js)
    this.sheaths = mesh;
    this.root.add(mesh);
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
    tubes.userData.thin = true; // drawn over a cloud (spatial_cloud.js)
    this.tubes = tubes;
    this.layer("tubes").add(tubes);
    // And each thread in its form, a tube to scale moved onto it on the graphics card: the same rows (its foot's frame), its
    // part read by `aSpPart` (the rows are packed first to last).
    if (this.threadForm) {
      const formed = this.threadForm.tubeGeometry(6);
      formed.setAttribute("aSpTint", this.tubeTints);
      formed.setAttribute("aSpShare", this.tubeShares);
      this.tubePart = new T.InstancedBufferAttribute(new Float32Array(this.count), 1).setUsage(T.DynamicDrawUsage);
      formed.setAttribute("aSpPart", this.tubePart);
      const glass = cellContext(this.hostOf(this.forms[0]), zone).neutral({ ...THREAD_GLASS });
      zone.neutrals.splice(zone.neutrals.indexOf(glass), 1);
      glass.color.set(0xffffff);
      glass.userData.base = THREAD_GLASS.opacity;
      this.formTubeMaterial = placed(this.threadForm.formed(glass), this.tubeRows, { tinted: true });
      const formTubes = new T.InstancedMesh(formed, this.formTubeMaterial, 1);
      formTubes.instanceMatrix = new T.InstancedBufferAttribute(new T.Matrix4().toArray(new Float32Array(16)), 16, false, this.count);
      formTubes.count = 0;
      formTubes.frustumCulled = false;
      formTubes.raycast = noRaycast;
      formTubes.visible = false;
      formTubes.userData.thin = true; // drawn over a cloud (spatial_cloud.js)
      this.formTubes = formTubes;
      this.layer("tubes").add(formTubes);
    }
    this.wear();
  }

  /**
   * The machine at each foot of the bodies at its level: one form for each way its parts are drawn (foot_machine.js:
   * what turns, its marks, and what stands by role), an instance for each foot, first to last (placed). What turns is
   * placed by the threads' own frames, what stands by the feet's; the marks show as much of themselves as their thread
   * does (`markShares`), so that where a thread is wholly its swept form they are not drawn: no blur of the machine's own.
   * Each wears its role's colour as the Machines side gives it (machine_view.js, ROLES). It casts no shadow.
   */
  buildMotors() {
    if (!this.motor) return;
    const group = this.layer("motors");
    for (const set of this.motor.groups) {
      const look = ROLES[set.role] ?? ROLES.rotor, rows = set.turns ? this.motorTurns : this.motorFeet;
      const material = new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.5, metalness: 0, transparent: set.mark, opacity: look.opacity });
      material.userData = { role: set.role, base: look.opacity, mark: set.mark };
      if (set.mark) {
        set.geometry.setAttribute("aSpTint", this.markTints);
        set.geometry.setAttribute("aSpShare", this.markShares);
      }
      placed(material, rows, { tinted: set.mark });
      const mesh = new T.InstancedMesh(set.geometry, material, 1);
      mesh.instanceMatrix = new T.InstancedBufferAttribute(new T.Matrix4().toArray(new Float32Array(16)), 16, false, this.count);
      mesh.count = 0;
      mesh.frustumCulled = false;
      mesh.raycast = noRaycast;
      mesh.userData.motor = { key: set.key, turns: set.turns, mark: set.mark, rows };
      group.add(mesh);
      this.motorMeshes.push(mesh);
    }
    this.wear();
  }

  /**
   * What a press chooses, at every level of detail, by forms that draw nothing themselves, each instance one body or
   * one part: on a rod the run's own body, by the outside of its envelope; on a thread its turning part, by the room
   * the thread turns in (a cylinder about its axis as wide as its helix, from the top of its foot's drum, or where the
   * thread begins above a machine drawn, to its tip), since a thread drawn as a line a pixel wide is too thin to press.
   * And the picture's own parts (a body's hairs, a foot's drum) and the machine at a foot, each found along the ray where
   * it is drawn (`ownRaycast`); where the ray meets a machine drawn, the envelope's form and the room give way to it.
   */
  buildProxy() {
    if (this.rooms) return;
    // What a press finds the bodies and the threads' rooms by draws nothing, and is not drawn at all (a material not
    // visible is left out of every frame, and a press's ray still meets it): drawn with no colour and no depth, it cost
    // 8 draws and 175,232 triangles a frame at 32 bodies for no mark (VIEWER_AND_PACKAGER.md, section 19.12).
    const unseen = (this.unseen = new T.MeshBasicMaterial({ colorWrite: false, depthWrite: false, visible: false }));
    // The bodies' envelopes in a material of their own: while a cloud is drawn they write their depth (cloud).
    const envelope = (this.unseenBody = new T.MeshBasicMaterial({ colorWrite: false, depthWrite: false, visible: false }));
    for (const form of this.forms) {
      const proxy = pressable(shellSolid(form.layout, form.outermost), envelope, form.bodies.length);
      proxy.userData.pick = (hit) => (Number.isInteger(hit?.instanceId) && hit.instanceId < form.bodies.length ? (this.pick?.(this.bindings[form.bodies[hit.instanceId]].body.entity) ?? null) : null);
      // A machine drawn at a foot is seen through the envelope's glass: where a press's ray meets it, the envelope gives way.
      proxy.userData.pickFilter = (hit) => !(Number.isInteger(hit?.instanceId) && this.motorAhead(hit, form.bodies[hit.instanceId]));
      proxy.userData.modelBodies = true;
      form.proxy = proxy;
      this.root.add(proxy);
    }
    const { length: long, radius, wave } = this.thread, bottom = this.drumTop, height = Math.max(long - bottom, long / 2);
    const rooms = pressable(new T.CylinderGeometry(wave.reach + radius, wave.reach + radius, height, 8, 1, true), unseen, this.count);
    rooms.userData.pick = (hit) => (Number.isInteger(hit?.instanceId) && hit.instanceId < this.count ? (this.pick?.(this.turning[hit.instanceId].entity) ?? null) : null);
    // And so does the room a thread turns in, which is wider than the machine and draws nothing: to the machine at its own
    // body's foot, and to one drawn at another body's foot behind it, unless its own thread as drawn lies before that
    // machine on the ray (roomGivesWay). Where the machine is drawn, the thread is outlined as it is drawn there, a tube to
    // scale (ownHull "thread"), and not by its room.
    rooms.userData.pickFilter = (hit) => !(Number.isInteger(hit?.instanceId) && hit.instanceId < this.count && this.roomGivesWay(hit, hit.instanceId));
    // In their forms the threads have left their parts' axes: a press finds each by the room its helix turns in about its
    // own centreline as it is drawn now (formsRaycast), and each is outlined by its own form (ownHull "thread"), not by
    // this room about its part's axis.
    const plain = rooms.raycast.bind(rooms);
    rooms.raycast = (caster, out) => (this.formsLive && this.threadForm ? this.formsRaycast(rooms, caster, out) : plain(caster, out));
    rooms.userData.outlineSkip = (k) => (this.formsLive && Boolean(this.threadForm)) || (k < this.count && this.atMotor(this.partBody[k]));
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

  /**
   * Nearer: the whole cell of each form as the Scope view draws it to scale, uncut, and a drum at the foot of each thread.
   * In pieces (BodyModel.buildNext), each a few milliseconds: bodies of many lengths are many forms, and a whole form at once held the page.
   */
  *buildWhole() {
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
      yield* structurePieces({
        ctx, mode, real, style, frame, parts, has, organelle, cut: above, outline, inside, inCytoplasm, instanced, dots,
        nucleusAt: null, erFacing: ER_FACING, golgiAt: GOLGI, centrosomeAt: CENTROSOME, vacuole,
        core: { at: new T.Vector3(frame.middle, 0, 0), radius, reach: radius + Math.max(0, frame.long / 2 - slim) * 0.8 },
        random: seeded(3103),
        fine: false, nm, slab, ribosome, ribosomeFactor: 1, keptShare: 1,
      });
      // Its hairs, all over it: kept, to be found by a press as the picture's own.
      const hairs = [], gap = (name) => form.shells.find((shell) => shell.name === name)?.gap ?? 0;
      const env = { frame, u: frame.u, real: true, cut: above, parts, random: seeded(4203), skinAt: layout.skinAt, instanced, shells: { wallGap: gap("wall"), outerGap: gap("outer") }, thinnest: 0, clear: [], clearBy: 0, glass: (options) => paleHair(ctx.neutral({ ...options, glass: 0 })), line: (options) => ctx.neutralLine(options), fan, add: (object) => (hairs.push(object), ctx.illustrate(object)) };
      yield;
      for (const spec of params.hairs) APPENDAGES.pilus(env, spec, null);
      // A drawing of the whole cell for each of the few bodies near enough to be drawn whole (slots).
      form.hairObjects = hairs; // and the forms they are drawn with, for the outline (ownMatrices) and their strength (hairOf)
      for (let slot = 0; slot < form.slots.length; slot += 1) {
        yield;
        yield* this.drawnPieces(form, zone, group, slot);
      }
      yield;
      form.hairs = this.hairSegments(form, hairs);
      yield;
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
   * each as a round rod about its own line, in the frame of the body or the foot it stands in; and the machine at each
   * foot drawn, each of its parts on its own form, what turns answering with its turning part's own entity (`pick`).
   * Its hit carries the page's id of what it met (`ownId`), from the view (`own`, `pick`); what it met of a machine is
   * kept for the forms that give way to it (`motorMet`). Nothing is made but the hit.
   */
  ownRaycast(object, caster, out) {
    const met = this.motorMet;
    met.found = false;
    met.distance = Infinity;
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
        if (!this.bodyShown[b] || this.bodySlot[b] < 0 || this.atMotor(b)) continue; // no drum where the machine is drawn
        multiplyInto(scratch, 0, this.bodyMatrices, 16 * b, this.footLocal, 16 * p);
        test(placing.fromArray(scratch), drum, 0, 1, { what: "foot", entity: this.turning[p].entity });
      }
    }
    // The machine at each foot drawn: each part met on its own form, in its own frame (what turns in the thread's, what
    // stands in the foot's). What turns answers with the turning part's own entity; what stands is the picture's own.
    for (let k = 0; k < this.motorsDrawn; k += 1) {
      const p = this.motorRowPart[k], b = this.partBody[p];
      for (const turns of [false, true]) {
        if (turns && !this.partShown[p]) continue;
        whole.copy(object.matrixWorld).multiply(placing.fromArray(scratch, turns ? this.turnRow(p) : this.footRow(p)));
        inverse.copy(whole).invert();
        ray.copy(caster.ray).applyMatrix4(inverse);
        const hit = this.motor.raycast(ray, turns);
        if (!hit) continue;
        const at = ray.at(hit.t, (this.met ??= new T.Vector3())).applyMatrix4(whole), distance = caster.ray.origin.distanceTo(at);
        if (distance < caster.near || distance > caster.far) continue;
        if (distance < met.distance) Object.assign(met, { found: true, distance, body: b, part: p, turns, label: hit.part.label });
        if (distance < best) (best = distance), (found = { what: turns ? "rotor" : "motor", entity: this.turning[p].entity }), (point = at.clone());
      }
    }
    if (met.found) (met.origin.copy(caster.ray.origin), met.direction.copy(caster.ray.direction));
    if (!found) return;
    out.push({ distance: best, point, object, ownId: found.what === "rotor" ? this.pick(found.entity) : this.own(found.what, found.entity) });
  }

  /**
   * Whether a hit on a form that draws nothing (a body's envelope, a thread's room) of body b lies in front of a part of
   * the machine at one of b's feet that the same press's ray meets (ownRaycast, `motorMet`): that form then gives way, so
   * that what is drawn and seen through the envelope's glass is what a press chooses.
   */
  motorAhead(hit, b) {
    const met = this.motorMet;
    if (!met.found || met.body !== b || !(hit.distance < met.distance) || !hit.point) return false;
    return this.onMetRay(hit);
  }

  /** Whether a hit's point lies on the line the machine was met along by the same press (`motorMet`'s ray). */
  onMetRay(hit) {
    const met = this.motorMet;
    if (!hit.point) return false;
    const v = (this.onRay ??= new T.Vector3()).copy(hit.point).sub(met.origin), along = v.dot(met.direction);
    return v.lengthSq() - along * along <= (1e-5 * Math.max(1, Math.abs(along))) ** 2;
  }

  /**
   * Whether the room of thread p, met by a press in front of the machine the same press meets (`motorMet`), gives way to
   * it. The room draws nothing: it is how a thread too thin to press is pressed. So it gives way to the machine at its
   * own body's foot (motorAhead), and to one drawn at another body's foot behind it, unless its own thread, as it is drawn
   * (threadOnRay), lies on the ray before that machine: what the press then meets first is drawn there.
   */
  roomGivesWay(hit, p) {
    const b = this.partBody[p], met = this.motorMet;
    if (this.motorAhead(hit, b)) return true;
    return met.found && met.body !== b && hit.distance < met.distance && this.onMetRay(hit) && !this.threadOnRay(hit.object, p, met.origin, met.direction, met.distance);
  }

  /**
   * Whether thread p, as it is drawn (its middle line, `threadLine`, a tube of the thread's own radius, begun above the
   * machine where one is drawn at its foot), lies on the ray from `origin` along `direction` (in the world) nearer than
   * `before`. `object` is the room's mesh, whose world the threads are placed in. Nothing is made but the matrices once.
   * In their forms: the thread's own helix as drawn now (thread_forms.js `nearest`), within its own radius, not its room.
   */
  threadOnRay(object, p, origin, direction, before) {
    if (this.formsLive && this.threadForm) {
      const b = this.partBody[p];
      if (!this.bodyShown[b] || !this.partShown[p]) return false;
      const row = (this.formRow ??= new Float64Array(16)), whole = (this.formWhole ??= new T.Matrix4()), inverse = (this.formInverse ??= new T.Matrix4());
      multiplyInto(row, 0, this.bodyMatrices, 16 * b, this.footLocal, 16 * p);
      whole.copy(object.matrixWorld).multiply((this.formPlacing ??= new T.Matrix4()).fromArray(row));
      inverse.copy(whole).invert();
      const local = (this.formRay ??= new T.Ray()).set(origin, direction).applyMatrix4(inverse), found = this.threadForm.nearest(p, local.origin, local.direction);
      if (found.t === Infinity || found.distance > this.thread.radius) return false;
      return origin.distanceTo(local.at(found.t, (this.formOn ??= new T.Vector3())).applyMatrix4(whole)) < before;
    }
    const row = (this.threadRow ??= new Float64Array(16));
    multiplyInto(row, 0, this.partMatrices, 16 * p, this.threadLocal, 16 * p);
    const start = this.atMotor(this.partBody[p]) ? this.threadStart(p) : 0;
    const whole = (this.threadWhole ??= new T.Matrix4()).copy(object.matrixWorld).multiply((this.threadPlacing ??= new T.Matrix4()).fromArray(row)).multiply((this.threadShift ??= new T.Matrix4()).makeTranslation(0, start, 0));
    const inverse = (this.threadInverse ??= new T.Matrix4()).copy(whole).invert(), ray = (this.threadRay ??= new T.Ray()).set(origin, direction).applyMatrix4(inverse);
    const o = ray.origin, d = ray.direction, points = this.threadLine.points, r = this.thread.radius, at = (this.threadAt ??= new T.Vector3());
    for (let k = 0; k + 1 < points.length; k += 1) {
      const a = points[k], c = points[k + 1], t = rayToRod(o.x, o.y, o.z, d.x, d.y, d.z, a.x, a.y, a.z, c.x, c.y, c.z, r);
      if (t === Infinity) continue;
      if (origin.distanceTo(ray.at(t, at).applyMatrix4(whole)) < before) return true;
    }
    return false;
  }

  /**
   * Where a ray (in the world `object` stands in) first meets the room thread p's helix turns in, about its centreline as
   * it is drawn at the frame last placed (its weight in the bundle, the bundle's end, where it begins: its row of the forms'
   * state): { distance, point } along the ray, or a distance of Infinity. Nothing is made but the matrices, once.
   */
  formsMeet(object, p, ray) {
    const found = (this.metForm ??= { distance: Infinity, point: new T.Vector3() }), data = this.threadForm.stateData, o = 16 * p;
    found.distance = Infinity;
    const b = this.partBody[p];
    if (!this.bodyShown[b] || !this.partShown[p]) return found;
    const row = (this.formRow ??= new Float64Array(16)), whole = (this.formWhole ??= new T.Matrix4()), inverse = (this.formInverse ??= new T.Matrix4()), local = (this.formRay ??= new T.Ray());
    multiplyInto(row, 0, this.bodyMatrices, 16 * b, this.footLocal, 16 * p);
    whole.copy(object.matrixWorld).multiply((this.formPlacing ??= new T.Matrix4()).fromArray(row));
    inverse.copy(whole).invert();
    local.copy(ray).applyMatrix4(inverse);
    const t = this.threadForm.raycast(p, local.origin, local.direction, data[o + 1], data[o + 2], data[o + 3], data[o + 13] + this.thread.radius);
    if (t === Infinity) return found;
    local.at(t, found.point).applyMatrix4(whole);
    found.distance = ray.origin.distanceTo(found.point);
    return found;
  }

  /**
   * A press on the threads in their forms: of the threads whose room (the room their helix turns in about their own
   * centreline, formsMeet) the ray meets, the first along the ray that the ray passes through as it is drawn (within the
   * thread's own width of its helix as drawn now, thread_forms.js `nearest`); where it passes through none, the one drawn
   * nearest the ray as it is seen (how near it comes over how far along the ray). Its hit stands on the ray, where the ray
   * comes nearest the thread, by its part's number: as a hit on the room about a part's axis does, so that the room gives
   * way to a machine on the same ray (roomGivesWay) by the same rule. Threads in a bundle share its room: the one whose
   * own helix the press meets is what was pressed.
   */
  formsRaycast(object, caster, out) {
    if (!this.root.visible) return;
    let best = -1, score = Infinity, distance = Infinity;
    const local = (this.pressRay ??= new T.Ray()), whole = (this.pressWhole ??= new T.Matrix4()), inverse = (this.pressInverse ??= new T.Matrix4()), row = (this.pressRow ??= new Float64Array(16));
    const point = (this.pressPoint ??= new T.Vector3()), kept = (this.pressKept ??= new T.Vector3()), column = (this.pressColumn ??= new T.Vector3());
    for (let p = 0; p < this.count; p += 1) {
      const met = this.formsMeet(object, p, caster.ray);
      if (met.distance === Infinity || met.distance < caster.near || met.distance > caster.far) continue;
      multiplyInto(row, 0, this.bodyMatrices, 16 * this.partBody[p], this.footLocal, 16 * p);
      whole.copy(object.matrixWorld).multiply((this.pressPlacing ??= new T.Matrix4()).fromArray(row));
      inverse.copy(whole).invert();
      local.copy(caster.ray).applyMatrix4(inverse);
      const found = this.threadForm.nearest(p, local.origin, local.direction), scale = column.setFromMatrixColumn(whole, 0).length();
      if (found.t === Infinity) continue;
      // The point of the ray nearest the thread (its point on the thread, carried back onto the ray).
      caster.ray.closestPointToPoint(local.at(found.t, point).applyMatrix4(whole), point);
      // Through it (scored naught, and the nearest along the ray of those), else how near it is seen.
      const along = caster.ray.origin.distanceTo(point), seen = found.distance <= this.thread.radius ? 0 : (found.distance * scale) / Math.max(along, 1e-12);
      if (seen < score || (seen === score && along < distance)) (score = seen), (best = p), (distance = along), kept.copy(point);
    }
    if (best >= 0 && distance >= caster.near && distance <= caster.far) out.push({ distance, point: kept.clone(), object, instanceId: best });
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
    // A body with no machine to show (its entry names no organism) is drawn at most at the level before the machine's.
    let changed = false;
    for (let b = 0; b < this.bodies; b += 1) {
      const level = bodySlot[b] >= 0 ? Math.min(wantedLevel[b], top, this.motor && this.motorOf[b] ? MOTOR_LEVEL : MOTOR_LEVEL - 1) : 0;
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
        // Each part by the body's level and its size on the screen (showTiers); an object with one drawing, at every level.
        for (const many of form.wholeSets[slot]) if (many.userData.lod === undefined) many.visible = shown && many.userData.base;
        this.showTiers(form, slot, shown ? b : -1, true);
        this.hairStrength(form, slot, shown ? b : -1);
      }
      this.crowdRows(form);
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
    const rooms = this.rooms?.instanceMatrix.array ?? null, tints = this.tints.array, shares = this.shares.array, markShares = this.markShares.array;
    // The threads in their forms, once the motors' turning is read: each placed by its foot's frame, its turn and its form
    // in its row of the forms' state (thread_forms.js), the rigid line and tube not drawn; else as before.
    const live = this.formsLive && Boolean(this.threadForm);
    if (this.formLines) (this.formLines.visible = live), (this.lines.visible = !live);
    if (this.formTubes) (this.formTubes.visible = live), (this.tubes.visible = !live);
    let feet = 0, tubes = 0, lines = 0, motors = 0, sheaths = 0;
    for (let p = 0; p < this.count; p += 1) {
      const b = partBody[p], motor = this.atMotor(b);
      if (!bodyShown[b]) {
        this.threads.hide(p);
        rooms?.fill(0, 16 * p, 16 * p + 16);
        continue;
      }
      if (motor) {
        // The machine at the foot of each thread of a body at its level, in place of the drum, first to last: what stands
        // in the foot's frame, and what turns in the thread's, where the part is there (else nothing of what turns).
        this.motorFeet.set(motors, scratch, this.footRow(p));
        if (partShown[p]) this.motorTurns.set(motors, scratch, this.turnRow(p));
        else this.motorTurns.hide(motors);
        markShares[motors] = partShown[p] ? this.partShare[p] : 0;
        this.motorRowPart[motors] = p;
        motors += 1;
      } else if (bodySlot[b] >= 0) {
        // A drum at the foot of each thread of a body drawn whole, first to last.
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
      // At the machine's level the thread begins where the machine's turning line ends: its row moved along its own +y.
      const start = motor ? this.threadStart(p) : 0;
      if (live) {
        // Its turn about its own axis: the part's own frame as the reader composes it (the recorded angle) against its
        // foot's, taken in 64 bits and within a turn: its thread's frame is its foot's turned about +y by it. The row is the
        // foot's frame; the bundle's end and the thread's weight in it, the body's and its own (written by the view).
        multiplyInto(scratch, 16, bodyMatrices, 16 * b, this.footLocal, 16 * p);
        const turn = Math.atan2(-(scratch[0] * scratch[24] + scratch[1] * scratch[25] + scratch[2] * scratch[26]), scratch[0] * scratch[16] + scratch[1] * scratch[17] + scratch[2] * scratch[18]);
        const end = this.bodyEnd[b], state = this.formStates[p], sheath = this.partShare[p] < 0.999 ? 1 - this.partShare[p] : 0;
        this.threadForm.write(p, turn, Math.abs(end) * state.join, end < 0 ? -1 : 1, start, state, sheath);
        for (let n = 0; n < 16; n += 1) scratch[n] = scratch[16 + n];
        if (sheath > 0 && this.sheaths) {
          this.sheathRows.set(sheaths, scratch);
          if (start) for (let n = 0; n < 3; n += 1) this.sheathRows.data[16 * sheaths + 12 + n] += start * scratch[4 + n];
          for (let n = 0; n < 3; n += 1) this.sheathTints.array[3 * sheaths + n] = tints[3 * p + n];
          this.sheathShares.array[sheaths] = sheath;
          this.sheathPart.array[sheaths] = p;
          sheaths += 1;
        }
      }
      // A tube where its body is near (first to last, its tone and share with it), else a line.
      if (bodyLevel[b] >= 2) {
        this.threads.hide(p);
        this.tubeRows.set(tubes, scratch);
        if (start) for (let n = 0; n < 3; n += 1) this.tubeRows.data[16 * tubes + 12 + n] += start * scratch[4 + n];
        for (let n = 0; n < 3; n += 1) this.tubeTints.array[3 * tubes + n] = tints[3 * p + n];
        this.tubeShares.array[tubes] = shares[p];
        if (this.tubePart) this.tubePart.array[tubes] = p;
        tubes += 1;
      } else (this.threads.set(p, scratch), (lines += 1));
      if (rooms) {
        // The room a press finds the thread by begins where the thread does: above the machine, where it is drawn.
        multiplyInto(scratch, 16, scratch, 0, this.roomLocal, 0);
        const up = motor ? start - this.drumTop : 0;
        for (let n = 0; n < 16; n += 1) rooms[16 * p + n] = scratch[16 + n] + (n >= 12 && n < 15 ? up * scratch[4 + n - 12] : 0);
      }
    }
    this.placeBeads();
    this.footings.upload();
    this.threads.upload();
    this.tubeRows.upload();
    this.tubeTints.needsUpdate = this.tubeShares.needsUpdate = true;
    if (live) {
      this.threadForm.upload();
      if (this.tubePart) this.tubePart.needsUpdate = true;
    }
    if (this.sheaths) {
      this.sheaths.count = live ? sheaths : 0;
      this.sheaths.visible = live && sheaths > 0;
      if (live && sheaths) {
        this.sheathRows.upload();
        this.sheathTints.needsUpdate = this.sheathShares.needsUpdate = this.sheathPart.needsUpdate = true;
      }
    }
    this.motorsDrawn = motors;
    if (motors) {
      this.motorFeet.upload();
      this.motorTurns.upload();
      this.markShares.needsUpdate = true;
    }
    for (const mesh of this.motorMeshes) mesh.count = motors;
    if (this.drums) this.drums.count = feet;
    if (this.tubes) this.tubes.count = tubes;
    if (this.formTubes) this.formTubes.count = tubes;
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
    shown("motors", motors > 0);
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

  /**
   * Where what thread p sweeps begins, along the package's axis from the mount: where its thread begins. At the machine's
   * level that is where the machine's turning line ends (threadStart, out along the thread's way, signed along the axis
   * as sweptOf's heights are), so that what it sweeps never stands over the machine's rings, which a press there then
   * meets; where the drum stands, at the foot.
   */
  sweptFrom(p) {
    if (!this.atMotor(this.partBody[p])) return 0;
    const about = this.turning[p].attachment.axis_in_mount, out = this.out[p];
    return (out.x * about[0] + out.y * about[1] + out.z * about[2] < 0 ? -1 : 1) * this.threadStart(p);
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
   * The beads at each motor that shows a flow: as many as painted, each a share of a lap apart, moving out where the count
   * is positive and in where it is negative as the playhead moves (`beadClock`), and standing still when it does. At a
   * drum, on a path that crosses the envelope along the foot's way out, as long as the rod is wide, through the drum's
   * middle. At a machine drawn, on a path along the machine's axis over its drawn span (from the lowest of its parts to
   * the highest), standing beside it, its widest part's half width and a bead's radius off the axis on the foot's own +x
   * (the picture's own place: on the axis every bead would lie inside the machine's solid parts, or hide them), each bead
   * a tenth of that span across. A bead's size is in its own matrix: one form for every bead.
   */
  placeBeads() {
    const { beadCount, bodyShown, partBody, bodyMatrices, footLocal, scratch } = this, { through, sunk } = this.foot;
    let drawn = 0;
    for (let p = 0; p < this.count; p += 1) {
      const count = beadCount[p], many = Math.abs(count);
      if (!many || !bodyShown[partBody[p]]) continue;
      this.beads ??= this.makeBeads();
      const motor = this.motor && this.atMotor(partBody[p]), lap = Math.sign(count) * this.beadClock, out = this.beads.instanceMatrix.array;
      // The frame the path stands in (at the drum, the foot's in the run's unit; at a machine, the machine's in nanometres),
      // the path's middle, its length, how far off the axis it stands and a bead's radius, each in that frame's units.
      let o = 0, middle = through / 2 - sunk, long = this.beadPath, aside = 0, radius = this.beadPath / 20;
      if (motor) {
        o = this.footRow(p);
        const { lo, hi, widest } = this.motor;
        (middle = (lo + hi) / 2), (long = hi - lo), (radius = long / 20), (aside = widest / 2 + radius);
      } else multiplyInto(scratch, 0, bodyMatrices, 16 * partBody[p], footLocal, 16 * p);
      for (let k = 0; k < many; k += 1) {
        const y = middle + long * ((((k / many + lap) % 1) + 1) % 1 - 0.5), at = 16 * drawn;
        for (let n = 0; n < 12; n += 1) out[at + n] = scratch[o + n] * (n % 4 === 3 ? 1 : radius);
        for (let n = 0; n < 3; n += 1) out[at + 12 + n] = scratch[o + 12 + n] + aside * scratch[o + n] + y * scratch[o + 4 + n];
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
   * The beads of every motor: one form of a unit's radius, an instance for each bead (MOST_BEADS at each motor at most),
   * each sized and placed by its own matrix and in its value's colour. At a drum their path is as long as the rod is wide
   * and a bead a tenth of that across: the picture's own sizes, so that they are seen where the body is (placeBeads).
   */
  makeBeads() {
    this.beadPath = (this.forms[0].shape.across_um / 2) * this.perMicron * 2;
    const mesh = new T.InstancedMesh(new T.IcosahedronGeometry(1, 1), new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.45 }), this.count * MOST_BEADS);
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
      // A thread in its forms too fast to be followed stays drawn softly at its angle at that instant, in its shell (section
      // 19.11); a thread lit in the outline's ink, no fainter than SOFT_THREAD.
      shares[p] = this.formsLive && this.threadForm ? Math.max(this.partShare[p], this.litPart[p] ? SOFT_THREAD : this.fast.thread) : this.partShare[p];
    }
    this.tints.needsUpdate = true;
    this.shares.needsUpdate = true;
    this.wearSkin();
  }

  /**
   * How a thread too fast to be followed is drawn (FAST): a strength by its name, or { thread, shell }; the shell's opacity
   * and each thread's least share are written at once (wear, painted), nothing made.
   */
  setFast(strength) {
    const given = typeof strength === "string" ? FAST[strength] : strength;
    if (!given) return;
    this.fast = { thread: given.thread, shell: given.shell };
    if (this.sheathMaterial) this.sheathMaterial.userData.base = this.fast.shell;
    this.wear();
    this.painted();
  }

  /** The threads' materials as the port's share has it, and the tones of their own dress and of no value, from the palette. */
  wear() {
    const port = this.shareOf("turning");
    for (const material of [this.lineMaterial, this.tubeMaterial, this.formLineMaterial, this.formTubeMaterial, this.sheathMaterial]) if (material) material.opacity = material.userData.base * port;
    if (this.palette) this.ghost.set(this.palette.ghost || "#8a94a0");
    this.blank.set(BLANK[this.dark ? "dark" : "light"][0]);
    // The machine's parts: each role's colour in the page's palette, faint as the threads are while the body's place carries a colour.
    for (const mesh of this.motorMeshes) {
      const material = mesh.material, opacity = material.userData.base * port, see = material.userData.mark || opacity < 1;
      if (this.palette) material.color.set(roleColour(material.userData.role, this.palette));
      material.opacity = opacity;
      if (material.transparent !== see) (material.transparent = see), (material.needsUpdate = true);
    }
  }

  /**
   * The envelopes while a quantity of the body colours them: each body's outside as one surface in the illustration's
   * finish (spatial_finish.js), which shows the colour as the legend gives it and, with no value, the look of no value.
   * The cell under it is drawn meanwhile, seen through the skin, which tints it (SEE.tint). Made when first wanted, for each form.
   */
  wearSkin() {
    const shown = this.carrier === "body" && this.skinned;
    // The cell stays drawn under its skin, which tints it (SEE.tint): the colour reads, and what is inside is seen through
    // it (VIEWER_AND_PACKAGER.md, section 19.12; the skin was opaque, and hid the cell, before).
    for (const group of this.inners) group.visible = true;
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
      const mesh = pressable(geometry, finishMaterial("illustrated", { numbers: this.dress.numbers ?? null, dark: this.dark, see: "tint" }), form.bodies.length);
      mesh.renderOrder = 8; // over the cell's own glass (its shells, 6 and 7), as a tint of it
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
    for (const material of this.farTones ?? []) material.color.set(FAR_TONE[this.dark ? "dark" : "light"]); // after the part's own colours
    // Each crowd of small pieces (crowdOf) as its pieces' own material now is.
    for (const form of this.forms) {
      for (const crowd of form.crowds?.values() ?? []) {
        const own = crowd.mesh.material, from = crowd.from;
        own.color.copy(from.color);
        own.emissive?.copy(from.emissive);
        own.opacity = from.opacity;
        own.transparent = from.transparent;
        own.depthWrite = from.depthWrite;
      }
    }
    // Each shell of a form's envelope at the whole level (envelopeOf) as the shell's own material now is.
    for (const form of this.forms) {
      for (const [from, own] of form.envelope ?? []) {
        own.color.copy(from.color);
        own.emissive?.copy(from.emissive);
        own.transparent = from.transparent;
        own.depthWrite = from.depthWrite;
        own.opacity = from.opacity;
        own.visible = from.visible;
      }
    }
    // Each slot's hairs (hairOf) as the form's hairs now are, at their strength on the screen.
    for (const form of this.forms) {
      for (const hair of form.hairSlots ?? []) {
        if (!hair) continue;
        const own = hair.mesh.material, from = hair.from;
        own.color.copy(from.color);
        own.emissive.copy(from.emissive);
        own.transparent = true;
        own.depthWrite = from.depthWrite;
        own.opacity = from.opacity * hair.strength;
      }
    }
    this.wear();
    for (const form of this.forms) if (form.skins) for (const mesh of [form.skins.valued, form.skins.blank]) setTheme(mesh.material, this.dark);
  }

  // ------------------------------------------------------------ what it says

  /**
   * Where the machine's file puts each of its parts that stands in a shell of the envelope, against where the species'
   * file draws that shell, along the machine's axis where it stands square to the envelope: [{ part, at, shell, drawn,
   * apart }], each in nanometres from the middle of the membrane the machine stands in (the file's zero; the cell
   * membrane). Numbers of the two files, compared and never fitted: no part is moved or sized to meet a shell.
   */
  envelopeAgainst(form = this.forms[0]) {
    const motor = this.motor;
    if (!motor) return [];
    const layers = motor.data.layers ?? [], out = [];
    for (const part of motor.parts) {
      const spec = motor.data.parts.find((item) => item.id === part.id), layer = layers.find((item) => item.id === spec?.in), span = motor.spanOf(part.id);
      if (part.turns || !layer || !span) continue;
      const name = layer.role === "wall" ? "wall" : layer === layers.at(-1) && layer !== layers[0] ? "outer" : null, shell = name ? form.shells.find((one) => one.name === name) : null;
      if (!shell) continue;
      const drawn = (shell.gap * form.unit * 1000) / this.perMicron;
      out.push({ part: part.label, at: span.mid, shell: name === "wall" ? "wall" : "outer membrane", drawn, apart: span.mid - drawn });
    }
    return out;
  }

  /** What the model says of the machine at its feet where it is drawn: { size, unrecorded, choices, legend }; null where it is not. */
  motorSays() {
    const motor = this.motor;
    if (!motor || !this.motorOf.some(Boolean)) return null;
    const data = motor.data, file = this.params.species.label, { turning, still } = motor.labels, nm = (value) => `${Number(value.toPrecision(3)).toLocaleString("en-US")} nm`;
    const against = this.envelopeAgainst(), bent = data.parts.find((part) => part.kind === "tube" && part.bend), bentSpan = bent ? motor.spanOf(bent.id) : null;
    const apart = against.map((one) => `${one.part} ${nm(Math.abs(one.apart))} ${one.apart >= 0 ? "outside" : "inside"} the drawn ${one.shell}`);
    const filed = against.map((one) => `${one.part}'s middle ${nm(one.at)}`), drawnAt = against.map((one) => `the ${one.shell} ${nm(one.drawn)}`);
    const lastTurning = motor.parts.filter((part) => part.turns).at(-1);
    const named = `the ${data.label.toLowerCase()} the species' file of ${file} names at a flagellum's foot`;
    const envelope = against.length ? ` Along its axis its file puts ${filed.join(" and ")} outside the middle of the membrane it stands in, and the species' file draws ${drawnAt.join(" and ")} outside the cell membrane: where the ${motor.called} stands square to the envelope, ${apart.join(", and ")}. The two files measure their own cells, and neither is fitted to the other: no part is moved or sized to meet a shell.` : "";
    return {
      size: [`Its ${motor.called}`, `At each thread's foot of a body drawn whole and near: ${named}, drawn from the viewer's own file of it (${motor.entry.file}) at its level of detail “Parts”. Every size is that file's, in nanometres, none the run's: ${nm(motor.widest)} across at its widest and ${nm(motor.hi - motor.lo)} along its axis as drawn. Its parts that turn: ${turning.join(", ")}; its parts that stand: ${still.join(", ")}.${envelope}`],
      unrecorded: `the ${motor.called} at each thread's foot, its parts that turn and those that stand`,
      choices: [
        `At each thread's foot of a body drawn whole and near enough, the ${motor.called} its species' file names is drawn in place of a plain drum, from where its widest part is ${RodBacterium.levels[MOTOR_LEVEL].from.machine} pixels across on the screen. It stands along the axis its part turns about, as the thread does, its zero (the middle of the membrane it stands in) on the cell membrane: where that axis leans from the rod's surface, the ${motor.called} leans in the envelope too. Its own patch of the envelope is not drawn: the model's shells are the envelope.`,
        `Its parts that turn (${turning.join(", ")}) turn as one with the thread, by the part's recorded angle and nothing else; its other parts stand still at the foot. The run records nothing of the ${motor.called}: which of its parts turn is its file's word.`,
        ...(bent && bentSpan ? [`Its ${bent.label.replace(/ \(.*\)$/, "").toLowerCase()} is drawn straight along the axis, over the ${nm(bentSpan.hi - bentSpan.lo)} its file gives it along that axis: its bend, and its ${nm(bent.length_nm?.nm ?? bentSpan.hi - bentSpan.lo)} along its own line, are left out, since the model's thread stands on the axis.`] : []),
        `The start of the filament its file draws is not drawn: the model's thread is the filament, and begins where the file's ${(lastTurning?.label ?? "turning line").toLowerCase()} ends, ${nm(motor.top)} out along the axis.`,
      ],
      legend: `At each thread's foot of a body drawn whole and near: ${named}, from the viewer's own file of it. Every size is that file's, none the run's; its parts that turn (${turning.join(", ")}) turn with the thread by the part's recorded angle, and the rest stand still.${against.length ? ` Square to the envelope, ${apart.join(" and ")}: the two files measure their own cells, and neither is fitted to the other.` : ""}`,
    };
  }

  /**
   * What the model says of its threads' forms and the bundle (section 19): { live, size, choices, unrecorded, legend, why }.
   * `why`, where the threads are the rigid helix, says why (the visitor asked for it, or the species' file gives no forms);
   * `live` whether the forms are drawn now (the motors' turning read).
   */
  formsSays() {
    const file = this.params.species.label, sourced = (keys) => {
      const names = (keys ?? []).map((key) => cite(this.params.sources[key])).filter(Boolean);
      return names.length ? ` (${names.join("; ")})` : "";
    };
    const filament = this.filament;
    if (!filament) {
      const given = Boolean(filamentOf(this.params.flagellum, 1));
      // The legend keeps to a line where the file gives no forms (why the threads are rigid); where the visitor chose them
      // rigid, the card's "Threads" says so and the legend is as it was before the forms.
      return { live: false, why: given ? "the visitor asked for the threads rigid, as the run turns them" : `the species' file of ${file} gives no forms for its flagella`, size: null, choices: null, unrecorded: null, legend: given ? null : `Threads: rigid: the species' file of ${file} gives no forms for its flagella, so each is the one helix of before, turned by its part's recorded angle.` };
    }
    const um = (value) => `${Number((value / this.perMicron).toPrecision(3))} µm`, formWords = (form) => `${form.label}, ${form.hand > 0 ? "right" : "left"}-handed, of helical radius ${um(form.radius)} and pitch ${um(form.pitch)}${sourced(form.sources)}`;
    const swim = filament.forms[filament.swims.form], reversed = filament.reversed.forms.map((k) => filament.forms[k].label), { leave, dwell, join, basis } = filament.changes;
    const sense = filament.swims.sense > 0 ? "counter-clockwise" : "clockwise";
    const times = `a change from the swimming form takes ${leave} s, a reversed form stands ${dwell} s before the next, and the change back takes ${join} s${sourced(filament.changes.sources)}${basis === "assumed" ? ": a model's own assumption in that paper, not a measurement" : ""}`;
    return {
      live: this.formsLive,
      why: null,
      size: ["Its threads' forms", `From the species' file, the picture's own: ${filament.forms.map(formWords).join("; ")}. While its motor turns ${sense} seen from the thread's far end, the way ${file} swims${sourced(filament.swims.sources)}, a thread is ${swim.label}; turning the other way it becomes ${reversed.join(", then ")}${sourced(filament.reversed.sources)}; ${times}. Its hook is ${Number(filament.hook.nm.toPrecision(3))} nm long${sourced(filament.hook.sources)}.`],
      choices: [
        `Each thread's form follows its motor's turning, which the run records by the part's angle and nothing more: ${swim.label} while the motor turns the way ${file} swims (${sense} seen from the thread's far end), ${reversed.join(", then ")} while it turns the other way, and as it stood while it stands still. The forms, their sizes and their hands are the species' file's; the run records none of them.`,
        `A change of form runs from the foot to the tip over the file's time for it, and only while the motor turns; where changes overlap, at most three forms are drawn along a thread, and the thread's axis does not bend where two forms meet (the real filament does). How long a change takes is ${basis === "assumed" ? "a model's own assumption in the file's source" : "the file's"}, not the run's.`,
        `The threads whose motors turn the way ${file} swims are drawn in a bundle behind the body, behind the end of the rod opposite the way the run records the body moving over the last ${join} s (where it does not move, the end its parts lean to); each bends at its hook, runs back along the rod and joins the line of its axis past its end. A thread whose motor reverses leaves the bundle, and when the motors stop the threads relax out of it. The bundle is the picture's own rule: the run records none of it.`,
        "Each thread in the bundle is still turned by its own part's recorded angle, about its own centreline: the threads are not made to turn together, and nothing keeps them apart, so two may pass through one another.",
        `Where a thread turns too fast to be followed (at true speed, most often), it is drawn softly at its angle at that instant, inside a faint shell where its helix turns, as a long exposure would show it, faded in as the turning quickens, so that nothing jumps: the picture's own.`,
      ],
      unrecorded: "each thread's form, the bend at its hook, the bundle and how long a change of form takes",
      // In a sentence, short enough that a phone's opened legend still leaves the model's words in view: the legend's note
      // says already that the run records each part's angle and that each thread is turned by it; the forms, their
      // sizes, sources and times are in a turning part's panel. Until the motors' turning is read the threads are rigid,
      // and the legend says nothing of forms.
      // (No longer: on a phone's opened legend a line more, from as few as seven letters more, stands it over the picture's
      // words at the window's top. That a thread too thin to see is drawn a pixel wide is said in a part's panel, choices.)
      legend: this.formsLive ? "Each thread's form, hook, bundle, blur: the picture's own." : null,
    };
  }

  /**
   * What the model says of itself (body_model.js, says): written once and kept, since a panel followed at the playhead asks
   * for it at each writing, four times a second. What it is written from is fixed when the model is made (the species' file,
   * the bindings, the forms, the sizes), but for two things that come later: the threads in their forms once the motors'
   * turning is read (`goLive`), and what reading the machine's file gave (`takeMachine`). The words kept stand only while
   * each of these is what it was when they were written.
   */
  says() {
    const kept = this.said;
    if (kept && kept.live === this.formsLive && kept.filament === this.filament && kept.read === this.machineRead && kept.motor === this.motor) return kept.words;
    this.said = { live: this.formsLive, filament: this.filament, read: this.machineRead, motor: this.motor, words: this.writeWords() };
    return this.said.words;
  }

  writeWords() {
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
    const cited = [...new Set([...(params.shapeSources ?? []), ...(params.parts.envelope?.sources ?? []), ...(spec.sources ?? []), ...(this.filament?.sources ?? []), ...params.hairs.flatMap((hair) => hair.sources ?? []), ...(params.parts.ribosome?.sources ?? [])])];
    const leaving = declared ? "along the axis its part turns about, the way the run's entry says it leaves the rod" : "along the axis its part turns about, on the side of its mount that faces away from the rod";
    const states = this.turning.some((part) => part.state), motor = this.motorSays(), shaped = this.formsSays();
    // The threads in their forms once the motors' turning is read (section 19); else the rigid helix, said as before.
    const live = shaped.live && shaped.choices;
    const rigid = [
      `Each thread stands straight out ${leaving}, as one rigid helix: it does not bend at a hook, trail behind the cell or join a bundle. The run records none of that.`,
      "A thread whose part is recorded as turning the other way is the same helix turned the other way: the run records no change of its form.",
      "How a thread waves is the Scope view's choice, and so is the hand of its helix: no source of the species' file states one.",
    ];
    return {
      species: file,
      label: `${file}, a ${this.constructor.label}`,
      form: `The viewer's model of ${file}, a ${this.constructor.label}: the cell its Scope view draws, whole and to scale.`,
      moved: B > 1 ? `The run records where each of its ${B} rods is and how it is turned, and the angle${states ? " and the state" : ""} of each of their ${n} turning parts: each thread is turned by its part's angle, by the amount recorded and no more.` : `The run records where the rod is and how it is turned, and the angle${states ? " and the state" : ""} of each of its ${n} turning ${n === 1 ? "part" : "parts"}: each thread is turned by its part's angle, by the amount recorded and no more.`,
      sizes: [...sizes, ...(shaped.size ? [shaped.size] : []), ...(motor ? [motor.size] : [])],
      // What the run did not record, and so is an illustration (answer 4): each said, and marked so by the view.
      unrecorded: ["its envelope's wall and outer membrane", ...(params.parts.ribosomes ? ["its ribosomes"] : []), ...(params.parts.chromosome_kbp ? ["its chromosome"] : []), ...(params.hairs.length ? ["its hairs"] : []), "each thread's form, length and width", ...(shaped.unrecorded ? [shaped.unrecorded] : []), ...(motor ? [motor.unrecorded] : params.flagellum.base ? ["the drum at each thread's foot"] : [])],
      choices: [
        // Rigid (the visitor's choice, or a file with no forms: the legend's line says which), or until the motors' turning is read.
        ...(live ? shaped.choices : [...rigid, ...(shaped.choices ? ["The motors' turning is being read: until it is, each thread is drawn as one rigid helix."] : [])]),
        "Until a thread to scale would be about a pixel and a half wide on the screen, it is drawn as a line one pixel wide, which is wider than it is.",
        ...(placedHere ? [entriesPlace ? `The run's entries say that the feet of ${placedHere === n ? "its turning parts" : `${placedHere} of its ${n} turning parts`} are the model's to place: the run records that each such part turns and by how much, and not where it stands on the rod. The model puts each such thread's foot at the point of the rod's surface nearest the mount the run declares, and the thread stands there as every thread does. A mount the run states is never moved.` : `The run declares ${placedHere === n ? "the mounts of its turning parts" : `the mounts of ${placedHere} of its ${n} turning parts`} as illustrations: it records that each such part turns and by how much, and not where the part stands on the rod. The model puts each such thread's foot at the point of the rod's surface nearest the mount the run declares, and the thread stands there as every thread does. A mount the run records is never moved.`] : []),
        ...(motor ? motor.choices : []),
      ],
      // For the legend, in a line: the machine at each foot, as it is drawn or why it is not (null where no foot is drawn).
      machine: motor ? motor.legend : params.flagellum.base ? `At each thread's foot the machine is drawn as a plain drum: ${this.machineWhy() ?? "the picture's own"}.` : null,
      // For the legend, in a line: the threads' forms and the bundle, whose they are; or why the threads are rigid.
      threads: shaped.legend,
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
    // The machine at a foot: its parts that stand (the picture's own), or its parts that turn (outlined with the turning
    // part they turn with), each as one form; only where the part's body has a machine to show.
    if (what === "motor" || what === "rotor") return this.motorParts(entity) ? { geometry: what === "motor" ? this.motor.hulls.still : this.motor.hulls.turning, most: 1 } : null;
    // A thread in its forms, at every level: its own form, moved onto it on the graphics card as it is drawn (thread_forms.js,
    // the outline's own shader by `vertex`), in place of the room about its part's axis that it has left.
    if (what === "thread" && this.formsLive && this.threadForm) {
      const p = this.turning.findIndex((part) => part.entity === entity);
      return p < 0 ? null : { geometry: (this.hullTube ??= this.threadForm.tubeGeometry(6)), most: 1, vertex: (project) => this.threadForm.hullVertex(project), uniforms: { ...this.threadForm.uniforms, uSpOnePart: { value: p } }, target: this.rooms };
    }
    // And the thread above it, as it is drawn there (a tube to scale), in place of the room a press finds it by.
    if (what === "thread") return this.motorParts(entity) && this.tubes ? { geometry: this.tubes.geometry, most: 1 } : null;
    // A rigid thread's mark of the choice (the outline's, where it is thinner on the screen than the band): its line as a
    // tube to scale, at every level, which the outline pushes out to two pixels at least (VIEWER_AND_PACKAGER.md, 19.12).
    if (what === "mark") return !this.formsLive && this.turning.some((part) => part.entity === entity) ? { geometry: (this.markTube ??= new T.TubeGeometry(new T.CatmullRomCurve3(this.threadLine.points), 2 * this.threadLine.points.length, this.thread.radius, 5, false)), most: 1 } : null;
    return what === "foot" && this.drumGeometry && this.turning.some((part) => part.entity === entity) ? { geometry: this.drumGeometry, most: 1 } : null;
  }

  /** Each form's envelope as a press finds it (buildProxy): what a cloud stops at for every body of the form (spatial_cloud.js). */
  get envelopes() {
    return this.forms.map((form) => form.proxy).filter(Boolean);
  }

  /**
   * While a cloud of a field is drawn (`on`, VIEWER_AND_PACKAGER.md, section 20.3): each body's envelope writes its depth,
   * after the body's own glass and before the cloud (ENVELOPE_ORDER), drawing no colour, so that what is drawn after
   * the cloud (the threads, the hairs) stays behind a body where it lies behind it; put back as it was after.
   */
  cloud(on) {
    const material = this.unseenBody;
    if (!material || material.visible === on) return;
    material.visible = on;
    material.transparent = on;
    material.depthWrite = on;
    material.needsUpdate = true;
    for (const proxy of this.envelopes) proxy.renderOrder = on ? ENVELOPE_ORDER : 0;
  }

  /**
   * How wide a turning part's thread is on the screen at its body, in the page's pixels (its diameter as the species'
   * file gives it, by the body's own size there, `bodyPixels`); null where the model has no such part. The outline asks
   * it: a thread thinner than its band is lit, not banded (spatial_outline.js; VIEWER_AND_PACKAGER.md, section 19.12).
   */
  threadPixels(entity) {
    const p = this.turning.findIndex((part) => part.entity === entity), b = p >= 0 ? this.partBody[p] : -1;
    return b < 0 || !(this.bodyPixels[b] > 0) ? null : 2 * this.thread.radius * this.bodyPixels[b]; // none judged without a screen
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
    const p = this.turning.findIndex((part) => part.entity === entity), b = p >= 0 ? this.partBody[p] : -1;
    // A thread in its forms, at any level: its foot's frame, begun where it begins (above the machine where one is drawn).
    if (what === "thread" && this.formsLive && this.threadForm) {
      if (p < 0 || !this.bodyShown[b] || !this.partShown[p]) return 0;
      multiplyInto(this.scratch, 0, this.bodyMatrices, 16 * b, this.footLocal, 16 * p);
      m.fromArray(this.scratch).multiply(piece.makeTranslation(0, this.atMotor(b) ? this.threadStart(p) : 0, 0)).toArray(out, 0);
      return 1;
    }
    // A rigid thread's mark, at any level: where its line is drawn (begun above the machine where one is drawn).
    if (what === "mark") {
      if (p < 0 || !this.bodyShown[b] || !this.partShown[p] || this.formsLive) return 0;
      this.threadMatrix(p, m).multiply(piece.makeTranslation(0, this.atMotor(b) ? this.threadStart(p) : 0, 0)).toArray(out, 0);
      return 1;
    }
    if (p < 0 || !this.bodyShown[b] || this.bodySlot[b] < 0) return 0;
    // The machine's parts, where it is drawn at that foot: what stands in the foot's frame, what turns in the thread's.
    if (what === "motor" || what === "rotor") {
      if (!this.atMotor(b) || (what === "rotor" && !this.partShown[p])) return 0;
      m.fromArray(this.scratch, what === "motor" ? this.footRow(p) : this.turnRow(p)).toArray(out, 0);
      return 1;
    }
    if (what === "thread") {
      if (!this.atMotor(b) || !this.partShown[p]) return 0;
      this.threadMatrix(p, m).multiply(piece.makeTranslation(0, this.threadStart(p), 0)).toArray(out, 0);
      return 1;
    }
    if (what !== "foot" || !this.drumLocal || this.atMotor(b)) return 0; // no drum where the machine is drawn
    multiplyInto(this.scratch, 0, this.bodyMatrices, 16 * b, this.footLocal, 16 * p);
    m.fromArray(this.scratch).multiply(this.drumLocal).toArray(out, 0);
    return 1;
  }

  /**
   * What a press on a part the model draws that no port binds is answered with: a body's hairs, the drum at a thread's
   * foot, or the parts of the machine at a foot that stand (`motor`), which name the turning part they stand at (`entity`,
   * and `whose`, its label in the run).
   */
  ownSays(what, entity = null, whose = null) {
    const file = this.params.species.label;
    if (what === "motor") {
      const parts = this.motorParts(entity);
      if (!parts) return null;
      const motor = this.motor, named = whose ? `${whose} (“${entity}”)` : `“${entity}”`;
      return {
        label: `The ${motor.called}'s parts that stand`,
        lines: [
          `The picture's own: the viewer's illustration of the ${motor.data.label.toLowerCase()} that the species' file of ${file} names at a flagellum's foot, drawn from the viewer's own file of it (${motor.entry.file}): its parts that stand, ${parts.still.join(", ")}. Every size is that file's, in nanometres, none the run's.`,
          "No port of the run binds them, and the run records nothing of them: they are no part of the run. They stand still at the foot: the angle the run records turns none of them.",
          `They stand at the foot of ${named}, a turning part of the run, whose card is a press away. The ${motor.called}'s parts that turn (${parts.turning.join(", ")}) are drawn with that part's thread and turn with it by its recorded angle: a press on one of them opens that part's card.`,
        ],
      };
    }
    if (what === "hairs") {
      const hair = this.params.hairs[0];
      return { label: hair?.label ?? "Its hairs", lines: [`The picture's own: the viewer's model of ${file} draws ${Math.min(Math.round(middle(hair?.count ?? 0)), MOST.pilus)} hairs on each cell, each at the size the species' file gives, where the picture puts them. No port of the run binds them, and the run records nothing of them: they are no part of the run.`] };
    }
    if (what === "foot") return { label: "The drum at a thread's foot", lines: [`The picture's own: the Scope view's plain drum for the machine the species' file names at a flagellum's foot. No port of the run binds it, and the run records nothing of it: it is no part of the run. The thread above it is its turning part's.`] };
    return null;
  }

  dispose() {
    this.unseen?.dispose();
    this.unseenBody?.dispose();
    this.threadForm?.dispose();
    this.hullTube?.dispose();
    this.markTube?.dispose();
    for (const form of this.forms) for (const kinds of form.lightGeometries?.values() ?? []) for (const kind of kinds ?? []) if (kind.geometry && kind.geometry !== "none" && kind.material !== "envelope") kind.geometry.dispose();
    for (const form of this.forms) for (const own of form.envelope?.values() ?? []) own.dispose();
    for (const form of this.forms) for (const crowd of form.crowds?.values() ?? []) (crowd.mesh.geometry.dispose(), crowd.mesh.material.dispose());
    for (const form of this.forms) for (const hair of form.hairSlots ?? []) hair?.mesh.material.dispose();
    for (const placings of [this.threads, this.tubeRows, this.footings, this.motorTurns, this.motorFeet, this.sheathRows, ...this.forms.flatMap((form) => [form.placings, form.wholePlacings])]) placings?.dispose();
    super.dispose();
    this.motor?.dispose();
  }
}
