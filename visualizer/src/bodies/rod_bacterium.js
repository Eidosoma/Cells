// The first body model: a rod-shaped bacterium with flagella that turn (src/bodies/body_model.js;
// docs/spatial_replay_v2/DECISIONS.md, decision 15).
//
// It is the Scope view's cell of a species, drawn whole and to scale by the Scope view's own builders: the cell's
// frame and its layout (shapes.js, cell_layout.js), the cell membrane's glass shell and the shells outside it at the
// widths the species' file measures (parts/shells.js), its chromosome and its ribosomes (cell_structures.js), its hairs
// and the threads of its flagella (cell_scenery.js), dressed as the Scope view dresses them (cell_dress.js). No size
// here is the model's own: every size is the species' file's or the run's, and a choice of the picture is the Scope
// view's choice, read from where the Scope view keeps it. It names no species: `preset` reads whichever species'
// entry holds a rod with flagella.
//
// What the run gives, through the binding (binding.js):
//   - the rod's length and width: the capsule the run declares for its body, taken as the cell membrane, as the Scope
//     view takes the species' own shape; the wall and the outer membrane stand outside it;
//   - where each flagellum stands and what turns it: the mount and the axis of a turning part, as the package gives
//     them, and at each frame the turning part's frame, which the recorded phase turns. Where the run declares a
//     part's mount an illustration, it has recorded that the part turns and not where it stands: the model then puts
//     that thread's foot at the point of the rod's surface nearest the declared mount (`byRod`), and says so. A mount
//     of any other origin is a stated place: it is held to the rod's surface by `misfit` and never moved.
// What the species' file gives: everything else.
//
// What is the picture's own, each said by `says` and marked as illustration by the view:
//   - a thread stands straight out along the axis its part turns about, on the side of the mount that faces away from
//     the rod, as one rigid helix: it does not bend at a hook, trail behind the cell or join a bundle;
//   - a thread whose part is recorded as turning the other way is the same helix, turned the other way by the
//     recorded phase: its form does not change;
//   - how a thread waves (the Scope view's helix), and which way round it winds, a hand no source of the file states;
//   - far off, a thread is a line one pixel wide, wider than it is.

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
import { BodyModel } from "./body_model.js";
import { CONVENTION } from "./binding.js";

const X = new T.Vector3(1, 0, 0), Y = new T.Vector3(0, 1, 0);
const noRaycast = () => {};

/** How far along a segment's axis from its middle the segment's nearest point to a point lies. */
const alongOf = (point, centre, axis, half) => Math.min(half, Math.max(-half, (point[0] - centre[0]) * axis.x + (point[1] - centre[1]) * axis.y + (point[2] - centre[2]) * axis.z));

/**
 * Where a point stands by a rod, all in the body's frame: the rod is a capsule about `centre` along `axis` (a unit
 * vector), `half` its half length between the centres of its round ends, `radius` its radius. Gives `away`, the
 * vector to the point from the nearest point of the rod's axis segment; `off`, how far the point is from the rod's
 * surface; and `foot`, the point of the surface nearest to it, or null for a point on the axis segment itself, which
 * has no one nearest point. The one rule for both questions asked of a mount: whether it stands on the rod (`misfit`),
 * and where the model puts a foot whose mount is schematic (the constructor).
 */
export const byRod = (point, centre, axis, half, radius) => {
  const s = alongOf(point, centre, axis, half);
  const away = [point[0] - centre[0] - s * axis.x, point[1] - centre[1] - s * axis.y, point[2] - centre[2] - s * axis.z], far = Math.hypot(away[0], away[1], away[2]);
  const foot = far > radius * 1e-9 ? away.map((value, n) => point[n] - value + (value / far) * radius) : null;
  return { away, off: Math.abs(far - radius), foot };
};

/** A length in the run's unit, in words with that unit, to three figures. */
const lengthWords = (value, unit) => `${Number(value.toPrecision(3)).toLocaleString("en-US")} ${unit}`;

export class RodBacterium extends BodyModel {
  static id = "rod-bacterium";
  static label = "rod-shaped bacterium with flagella";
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
  // lines until a thread is about a pixel and a half wide, and are tubes to scale from there. Closer still, at a
  // thread's foot, the Scope view's plain drum stands for the machine there: the Machines side's motor is not drawn
  // yet (docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 9, says what it needs), and when it is, it is one
  // more level here (`from: { machine }`) and one more layer.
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
      species: { id: species.id, label: species.label },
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

  /** Why a binding does not fit: no capsule to say how the rod lies, no turning part, a rod of another size, or a mount off the rod. */
  static misfit(binding, params) {
    if (binding.refused) return binding.refused;
    const { body, turning, perMicron, unit } = binding, capsule = body.capsule;
    if (!capsule) return "it declares no capsule for its body, so nothing says how a rod lies in the body's frame, nor how long and how wide it is";
    if (!turning.length) return "no part of it turns on the body by a recorded angle, and each of the model's flagella is turned by one";
    const long = (capsule.length + 2 * capsule.radius) / perMicron, across = (2 * capsule.radius) / perMicron, own = params.shape;
    const apart = Math.max(long / own.length_um, own.length_um / long, across / own.across_um, own.across_um / across);
    if (apart > CONVENTION.sizeFactor) return `its rod is ${lengthWords(long * perMicron, unit)} long and ${lengthWords(across * perMicron, unit)} across, more than ${CONVENTION.sizeFactor} times away from the ${words(own.length_um, "µm")} by ${words(own.across_um, "µm")} the file of ${params.species.label} draws its cell (the bound is this viewer's own, for want of a declared one)`;
    const axis = new T.Vector3(...capsule.axis).normalize(), centre = capsule.position ?? [0, 0, 0], half = capsule.length / 2;
    for (const part of turning) {
      const by = byRod(part.attachment.mount.position, centre, axis, half, capsule.radius);
      // A mount the run declares an illustration is not held to the rod's surface: the run has not recorded where the
      // part stands, and the model puts its foot at the nearest point of the surface, where there is one.
      if (part.schematic) {
        if (!by.foot) return `the mount of its part “${part.entity}”, which the run declares an illustration, stands on the rod's own long axis, so no one point of the rod's surface is nearest to it for the model to put a flagellum's foot at`;
        continue;
      }
      // A mount of any other origin is a stated place, and is not moved.
      if (by.off > CONVENTION.mountGive * capsule.radius) return `the mount of its part “${part.entity}” stands ${lengthWords(by.off, unit)} off the rod's surface, and a flagellum starts at the cell membrane (the bound, a tenth of the rod's radius, is this viewer's own)`;
    }
    return null;
  }

  constructor(options) {
    super(options);
    const { params, binding } = this, capsule = binding.body.capsule, perMicron = binding.perMicron;
    // The cell as the Scope view lays it out to scale, at the run's own length and width.
    this.shape = { kind: "capsule", length_um: (capsule.length + 2 * capsule.radius) / perMicron, across_um: (2 * capsule.radius) / perMicron };
    this.layout = makeLayout("real", { shape: this.shape, parts: params.parts, has: () => true, neighbours: false, notes: [] });
    const frame = this.layout.frame;
    this.perMicron = perMicron;
    /** The run's length units in one unit of the cell's frame. */
    this.unit = frame.u * perMicron;
    // The cell within the body's frame, in micrometres as the Scope view's zones are: its long way along the capsule's
    // axis, its middle at the capsule's. What the builders draw stands in `inner`, each zone at the cell's frame's
    // own scale; the envelope's outside (what a press chooses, and the skin a quantity colours) in `outside`.
    const axis = new T.Vector3(...capsule.axis).normalize(), centre = capsule.position ?? [0, 0, 0];
    this.cell = new T.Group();
    this.cell.quaternion.setFromUnitVectors(X, axis);
    this.cell.position.set(centre[0], centre[1], centre[2]);
    this.cell.scale.setScalar(perMicron);
    this.body.add(this.cell);
    this.inner = new T.Group();
    this.outside = new T.Group();
    this.outside.scale.setScalar(frame.u);
    this.cell.add(this.inner, this.outside);
    // What the Scope view's builders ask of their host (cell_dress.js): every part is drawn, and none is bound to an entity of a map.
    const everything = { has: () => true, get: () => undefined };
    this.host = { stage: { numbers: this.dress.numbers ?? lookNumbers() }, colourBy: "biology", dustFade: 1, capabilityByPart: everything, absent: new Map(), model: { get: () => null }, zones: this.zones, sceneryLooks: new Map(), bind: (entity, zone, anchor) => new Part(this.host, null, zone, anchor), neutral: neutralOf };
    this.shells = shellsOf(this.layout);
    this.outermost = Math.max(0, ...this.shells.map((shell) => shell.gap));
    // A flagellum's thread and its foot, in the run's length unit: the species' sizes, and the Scope view's helix and drum.
    this.thread = threadSizes(params.flagellum, 1 / perMicron);
    this.foot = footDrum(1 / perMicron, this.outermost * this.unit, this.thread.radius);
    // Which way each thread leaves the rod, in its mount's coordinates: along the part's axis, on the side that faces
    // away from the rod. And where its foot stands: on the mount the run records; or, where the run declares the mount
    // an illustration (it has not recorded where the part stands), at the point of the rod's surface nearest that
    // mount, which lies the same way from the rod.
    const turn = new T.Quaternion();
    this.out = binding.turning.map((part, k) => {
      const { mount, axis_in_mount: about } = part.attachment, by = byRod(mount.position, centre, axis, capsule.length / 2, capsule.radius);
      if (part.schematic && by.foot) this.moveFoot(k, by.foot[0], by.foot[1], by.foot[2]);
      const away = new T.Vector3(by.away[0], by.away[1], by.away[2]);
      const inBody = new T.Vector3(...about).normalize().applyQuaternion(turn.set(...mount.orientation));
      return new T.Vector3(...about).normalize().multiplyScalar(inBody.dot(away) < 0 ? -1 : 1);
    });
    // A turning part's frame is its mount, turned, then its rest: what is built in the mount's coordinates stands in the frame with the rest undone.
    this.inMount = binding.turning.map((part, k) => {
      const group = new T.Group(), { position, orientation } = part.attachment.rest;
      group.quaternion.set(...orientation).invert();
      group.position.set(-position[0], -position[1], -position[2]).applyQuaternion(group.quaternion);
      this.parts[k].add(group);
      return group;
    });
    // A foot stands on its mount, its own +y the thread's way out.
    this.onMount = this.mounts.map((mount, k) => {
      const group = new T.Group();
      group.quaternion.setFromUnitVectors(Y, this.out[k]);
      mount.add(group);
      return group;
    });
    // What each thread is drawn with, how much of it shows, and what colours it (undefined: its own dress).
    this.threads = binding.turning.map(() => ({ line: null, tube: null, proxy: null, share: 1, tint: undefined, kept: new T.Color() }));
    this.skin = null; // the envelope as a quantity's colour shows on it, made when first wanted
    this.skinTint = null; // its colour, or null for the look of no value
    this.skinKept = new T.Color();
    this.pictureScale = 1;
  }

  get span() {
    return this.shape.length_um * this.perMicron;
  }

  get reach() {
    const far = Math.max(0, ...this.binding.turning.map((part, k) => Math.hypot(this.feet[3 * k], this.feet[3 * k + 1], this.feet[3 * k + 2])));
    return far + this.thread.length + this.thread.wave.reach;
  }

  /** How far the model put turning part k's foot from the mount the run declares, in the run's length unit: zero for a mount the run records. */
  footMoved(k) {
    return Math.hypot(this.shift[3 * k], this.shift[3 * k + 1], this.shift[3 * k + 2]);
  }

  // ------------------------------------------------------------ the layers

  buildLayer(name) {
    if (name === "silhouette") this.buildSilhouette();
    else if (name === "whole") this.buildWhole();
    else if (name === "lines") this.buildLines();
    else if (name === "tubes") this.buildTubes();
    // Nothing of the model stops a press but what a part of the run is chosen by.
    this.root.traverse((object) => {
      if ((object.isMesh || object.isLine || object.isPoints) && !object.userData.pick) object.raycast = noRaycast;
    });
  }

  /** A zone of the body for what is built in the cell's frame, in a layer, and the builders' context for it. */
  cellZone(name, layer) {
    const zone = this.zone(name, "body", this.layout.frame.u);
    this.layer(layer, this.inner).add(zone.root);
    return cellContext(this.host, zone);
  }

  /** A zone of the turning parts, for what is built in the run's length unit: it holds their materials for the palette. */
  threadZone(name) {
    return cellContext(this.host, this.zone(name, "turning", 1 / this.perMicron));
  }

  /** A thread's middle line in its mount's coordinates, as the Scope view winds a flagellum's, started at no angle of its own. */
  threadOf(k) {
    return threadPoints(new T.Vector3(), this.out[k], this.thread, 0);
  }

  /** Far off: the envelope's outside as one solid form in the membrane's tone. */
  buildSilhouette() {
    const ctx = this.cellZone("silhouette", "silhouette");
    const membrane = ctx.part("membrane");
    membrane.add(new T.Mesh(shellSolid(this.layout, this.outermost), membrane.material({ hue: "bioMembrane", roughness: 0.35, rim: 0.5 })));
    this.buildProxy();
  }

  /** Each thread as a line, one pixel wide whatever its distance: for while a thread to scale would be thinner than that. */
  buildLines() {
    const lines = this.threadZone("thread-lines");
    this.binding.turning.forEach((part, k) => {
      const line = new T.Line(new T.BufferGeometry().setFromPoints(this.threadOf(k).points), lines.neutralLine({ opacity: 0.85 }));
      this.threads[k].line = line;
      this.layer("lines", this.inMount[k]).add(line);
    });
  }

  /** Each thread as a tube to scale, in its turning part's frame: a press on one chooses its part. */
  buildTubes() {
    const threads = this.threadZone("threads");
    this.binding.turning.forEach((part, k) => {
      const { points, steps } = this.threadOf(k);
      const tube = new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(points), steps * 2, this.thread.radius, 6), threads.neutral({ ...THREAD_GLASS }));
      tube.userData.pick = () => this.pick?.(part.entity) ?? null;
      this.threads[k].tube = tube;
      this.layer("tubes", this.inMount[k]).add(tube);
    });
  }

  /**
   * What a press chooses, at every level of detail, by forms that draw nothing themselves: on the rod the run's own
   * body, by the outside of its envelope; on a thread its turning part, by the room the thread turns in (a cylinder
   * about its axis as wide as its helix), since a thread drawn as a line a pixel wide is too thin to press.
   */
  buildProxy() {
    if (this.proxy) return;
    const unseen = (this.unseen = new T.MeshBasicMaterial({ colorWrite: false, depthWrite: false }));
    this.proxy = new T.Mesh(shellSolid(this.layout, this.outermost), unseen);
    this.proxy.userData.pick = () => this.pick?.(this.binding.body.entity) ?? null;
    this.outside.add(this.proxy);
    const { length: long, radius, wave } = this.thread, room = new T.CylinderGeometry(wave.reach + radius, wave.reach + radius, long, 8, 1, true);
    this.binding.turning.forEach((part, k) => {
      const proxy = new T.Mesh(room, unseen);
      proxy.quaternion.setFromUnitVectors(Y, this.out[k]);
      proxy.position.copy(this.out[k]).multiplyScalar(long / 2);
      proxy.userData.pick = () => this.pick?.(part.entity) ?? null;
      this.threads[k].proxy = proxy;
      this.inMount[k].add(proxy);
    });
  }

  /** Nearer: the whole cell as the Scope view draws it to scale, uncut, with a foot on the mount of each turning part of the run. */
  buildWhole() {
    const { layout, params } = this, { frame, parts } = layout;
    const ctx = this.cellZone("cell", "whole");
    // The envelope: the cell membrane's glass shell, and the wall and the outer membrane as clear shells outside it.
    const membrane = ctx.part("membrane");
    membrane.add(membraneShell(layout, membrane, { clip: false }));
    for (const shell of this.shells) ctx.illustrate(outerShell(layout, ctx, shell.gap, { clip: false }));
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
    // Its hairs, all over it.
    const gap = (name) => this.shells.find((shell) => shell.name === name)?.gap ?? 0;
    const env = { frame, u: frame.u, real: true, cut: above, parts, random: seeded(4203), skinAt: layout.skinAt, instanced, shells: { wallGap: gap("wall"), outerGap: gap("outer") }, thinnest: 0, clear: [], clearBy: 0, glass: (options) => ctx.neutral(options), line: (options) => ctx.neutralLine(options), fan, add: (object) => ctx.illustrate(object) };
    for (const spec of params.hairs) APPENDAGES.pilus(env, spec, null);
    // The foot of each thread on its mount, where the species' file names a machine there: the Scope view's plain drum.
    if (params.flagellum.base) {
      const feet = this.threadZone("feet");
      this.binding.turning.forEach((part, k) => {
        const drum = new T.Mesh(new T.CylinderGeometry(this.foot.across, this.foot.across, this.foot.through, 14), feet.neutral({ ...FOOT_GLASS }));
        drum.position.set(0, this.foot.through / 2 - this.foot.sunk, 0);
        this.layer("whole", this.onMount[k]).add(drum);
      });
    }
    this.buildProxy();
  }

  // ------------------------------------------------------------ what turns, and what colours

  /**
   * What a thread sweeps as its part turns: the ring between its helix's inside and its outside at each height along
   * the axis, from the mount to its tip, in the run's length unit. Heights are along the package's axis, whichever way
   * the thread leaves the rod.
   */
  sweptOf(k) {
    const { length: long, radius, wave } = this.thread, about = this.binding.turning[k].attachment.axis_in_mount;
    const way = this.out[k].x * about[0] + this.out[k].y * about[1] + this.out[k].z * about[2] < 0 ? -1 : 1;
    // The helix opens over its first half turn (cell_scenery.js, threadPoints), and keeps its width from there on.
    const open = wave.pitch * 0.5, heights = [...Array.from({ length: 9 }, (_, n) => (open * n) / 8).filter((s) => s < long), long];
    const far = heights.map((s) => [wave.reach * Math.min(1, s / open) + radius, way * s]), near = heights.map((s) => [Math.max(0, wave.reach * Math.min(1, s / open) - radius), way * s]);
    // Up the far side and down the near side, as the outline of a body of revolution runs (spatial_forms.js).
    return { loops: [way > 0 ? [...far, ...near.reverse()] : [...far.reverse(), ...near]], thick: radius };
  }

  showPart(k, share) {
    const thread = this.threads[k];
    if (thread.share === share) return;
    thread.share = share;
    this.wear(k);
  }

  paint(place, k, colour) {
    if (place === "filament") {
      const thread = this.threads[k];
      // A colour is kept as the thread's own copy: the caller's is its scratch.
      thread.tint = colour ? thread.kept.copy(colour) : colour;
      this.wear(k);
    } else if (place === "envelope") {
      this.skinTint = colour ? this.skinKept.copy(colour) : null;
      this.wearSkin();
    }
  }

  /** A thread's line and tube as its share, its port's and its tint now have them. */
  wear(k) {
    const thread = this.threads[k], port = this.shareOf("turning");
    for (const object of [thread.line, thread.tube]) {
      if (!object) continue;
      const material = object.material, data = material.userData;
      object.visible = thread.share > 0.001;
      material.opacity = data.base * thread.share * port;
      if (thread.tint === null) material.color.set(BLANK[this.dark ? "dark" : "light"][0]);
      else if (thread.tint) material.color.copy(thread.tint);
      else if (this.palette) material.color.set(this.palette[data.colour] || this.palette.ghost);
    }
  }

  /**
   * The envelope while a quantity of the body colours it: its outside as one surface in the illustration's finish
   * (spatial_finish.js), which shows the colour as the legend gives it and, with no value, the look of no value. The
   * cell under it is not drawn meanwhile: the skin is opaque.
   */
  wearSkin() {
    const shown = this.carrier === "body";
    if (shown && !this.skin) {
      const geometry = shellSolid(this.layout, this.outermost);
      geometry.setAttribute("aSpLook", new T.BufferAttribute(new Float32Array(geometry.attributes.position.count * 4), 4).setUsage(T.DynamicDrawUsage));
      this.skin = new T.Mesh(geometry, finishMaterial("illustrated", { numbers: this.dress.numbers ?? null, dark: this.dark }));
      this.skin.raycast = noRaycast;
      this.skin.castShadow = this.skin.receiveShadow = true;
      this.skinBlank = -1;
      this.outside.add(this.skin);
      this.ringSkin();
    }
    this.inner.visible = !shown;
    if (!this.skin) return;
    this.skin.visible = shown;
    if (!shown) return;
    const blank = this.skinTint === null ? 1 : 0, look = this.skin.geometry.attributes.aSpLook;
    if (this.skinBlank !== blank) {
      for (let v = 0; v < look.count; v += 1) look.array[v * 4 + 2] = blank;
      look.needsUpdate = true;
      this.skinBlank = blank;
    }
    if (this.skinTint) this.skin.material.color.copy(this.skinTint);
  }

  /** The skin's rings: across the rod's long way, spaced as the finish spaces them on a shape this thick in the picture. */
  ringSkin() {
    if (!this.skin) return;
    const look = this.skin.geometry.attributes.aSpLook, position = this.skin.geometry.attributes.position;
    const inPicture = this.unit * this.pictureScale, spacing = ringSpacing((this.shape.across_um / 2) * this.perMicron * this.pictureScale);
    for (let v = 0; v < look.count; v += 1) {
      look.array[v * 4] = position.getX(v) * inPicture;
      look.array[v * 4 + 3] = spacing;
    }
    look.needsUpdate = true;
  }

  /** The picture's units for one of the run's length units, where it changed: the skin's rings keep the finish's own size in the picture. */
  setScale(scale) {
    if (scale === this.pictureScale) return;
    this.pictureScale = scale;
    this.ringSkin();
  }

  dressed() {
    super.dressed();
    for (let k = 0; k < this.count; k += 1) this.wear(k);
    this.wearSkin();
    if (this.skin) setTheme(this.skin.material, this.dark);
  }

  // ------------------------------------------------------------ what it says

  says() {
    const { params, binding, shape, thread, layout } = this, unit = binding.unit, per = this.perMicron, file = params.species.label;
    const sourced = (keys) => {
      const names = (keys ?? []).map((key) => cite(params.sources[key])).filter(Boolean);
      return names.length ? ` (${names.join("; ")})` : "";
    };
    const spec = params.flagellum, envelope = layout.envelope, n = this.count, schematic = binding.turning.filter((part) => part.schematic).length;
    const shellWords = (shell) => `the ${shell.name === "wall" ? "wall" : "outer membrane"} ${envelope?.[shell.name] ? `${Number(envelope[shell.name].at.toPrecision(3))} nm` : lengthWords(shell.gap * this.unit, unit)} outside the cell membrane`;
    const sizes = [
      ["The rod", `${lengthWords(shape.length_um * per, unit)} long and ${lengthWords(shape.across_um * per, unit)} across: the run's own capsule, taken as the cell membrane. The file of ${file} draws its cell ${words(params.shape.length_um, "µm")} long and ${words(params.shape.across_um, "µm")} across${sourced(params.shapeSources)}.`],
      ...(this.shells.length ? [["Its envelope", `${this.shells.map(shellWords).join(" and ")}${envelope ? `, each where the file measures it${sourced(params.parts.envelope?.sources)}` : ": the picture's choice, as in the Scope view"}.`.replace(/^t/, "T")]] : []),
      ["Its flagella", `${n} ${n === 1 ? "thread" : "threads"}, one for each turning part of the run (the file gives ${words(spec.count)} on a cell), each ${lengthWords(thread.length, unit)} long and ${lengthWords(thread.radius * 2, unit)} wide: the middle of the ${words(spec.length_um, "µm")} and ${words(spec.width_nm, "nm")} the file gives${sourced(spec.sources)}.`],
      ...params.hairs.map((hair) => [hair.label ?? "Its hairs", `${words(hair.count)} on a cell by the file, each ${words(hair.length_um, "µm")} long and ${words(hair.width_nm, "nm")} wide${sourced(hair.sources)}; ${Math.min(Math.round(middle(hair.count)), MOST.pilus)} of them are drawn, as in the Scope view, and where they stand is the picture's choice.`]),
      ...(params.parts.ribosomes ? [["Its ribosomes", `${params.parts.ribosomes.toLocaleString("en-US")}, the file's count${params.parts.ribosome ? `, each as the two subunits the viewer measured from the Protein Data Bank's entry ${params.parts.ribosome.entry}` : ""}; where each lies is the picture's choice.`]] : []),
      ...(params.parts.chromosome_kbp ? [["Its chromosome", `One closed thread through the cell's middle, for the ${params.parts.chromosome_kbp.toLocaleString("en-US")} kbp the file gives: its width, its length and how it winds are the picture's choice.`]] : []),
    ];
    const cited = [...new Set([...(params.shapeSources ?? []), ...(params.parts.envelope?.sources ?? []), ...(spec.sources ?? []), ...params.hairs.flatMap((hair) => hair.sources ?? []), ...(params.parts.ribosome?.sources ?? [])])];
    return {
      species: file,
      label: `${file}, a ${this.constructor.label}`,
      form: `The viewer's model of ${file}, a ${this.constructor.label}: the cell its Scope view draws, whole and to scale.`,
      moved: `The run records where the rod is and how it is turned, and the angle${binding.turning.some((part) => part.state) ? " and the state" : ""} of each of its ${n} turning ${n === 1 ? "part" : "parts"}: each thread is turned by its part's angle, by the amount recorded and no more.`,
      sizes,
      choices: [
        "Each thread stands straight out along the axis its part turns about, on the side of its mount that faces away from the rod, as one rigid helix: it does not bend at a hook, trail behind the cell or join a bundle. The run records none of that.",
        "A thread whose part is recorded as turning the other way is the same helix turned the other way: the run records no change of its form.",
        "How a thread waves is the Scope view's choice, and so is the hand of its helix: no source of the species' file states one.",
        "Until a thread to scale would be about a pixel and a half wide on the screen, it is drawn as a line one pixel wide, which is wider than it is.",
        ...(schematic ? [`The run declares ${schematic === n ? "the mounts of its turning parts" : `the mounts of ${schematic} of its ${n} turning parts`} as illustrations: it records that each such part turns and by how much, and not where the part stands on the rod. The model puts each such thread's foot at the point of the rod's surface nearest the mount the run declares, and the thread stands there as every thread does. A mount the run records is never moved.`] : []),
      ],
      // For the legend, in a line: that the run's mounts are schematic and where the model put the feet; null where every mount is recorded.
      mounts: schematic ? `The run's mounts are schematic${schematic === n ? "" : ` for ${schematic} of its ${n} turning parts`}: the model puts each such thread's foot on the rod's surface, at the point nearest its mount.` : null,
      sources: cited.map((key) => ({ id: key, short: cite(params.sources[key]), ...params.sources[key] })).filter((source) => source.text),
    };
  }

  /**
   * What a turning part's panel says of where its thread's foot stands, where the model placed it: null for a part
   * whose mount the run records, which stands on that mount.
   */
  footSays(k) {
    if (!this.binding.turning[k]?.schematic) return null;
    return `The run declares this part's mount an illustration: it does not record where the part stands on the rod. The model puts its thread's foot at the point of the rod's surface nearest that mount, ${lengthWords(this.footMoved(k), this.binding.unit)} from it. Kept in the middle, the picture still centres on the mount the run declares; and nothing is measured to this part, since the run records no place for it.`;
  }

  dispose() {
    this.unseen?.dispose();
    this.skin?.material.dispose();
    super.dispose();
  }
}
