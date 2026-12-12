// The machine at a turning part's foot, drawn from the viewer's own machine file (schema/MACHINES.md) as the Machines side
// builds it (`buildMachine`, src/lenses/machine_parts.js), for a body model to draw at each foot near the camera
// (rod_bacterium.js; BODY_MODELS.md, the place `motor`; VIEWER_AND_PACKAGER.md, section 17.6).
//
// What is drawn: the parts the file draws at a level of detail (2, "Parts", as the Machines side opens), in the file's
// sizes in nanometres, unscaled, about the machine's own axis (+y, out of the cell; zero at the middle of the membrane it
// stands in). What is not:
//   - the file's envelope layers: the body model's own shells are the envelope, one envelope and not two;
//   - the swept forms of its marks and the arrow of the Machines side's motion: what turns here is turned by the run's
//     recorded angle and nothing else, and the arrow's way is a paper's, not the run's;
//   - the start of the file's filament: the model's thread is the filament, and begins where the file's junction (or its
//     bent part) ends.
// The file's bent part is drawn straight along the axis over its span in the file (its `z_nm`): its bend, and its length
// along its own line, are left out, since the model's thread stands on the turning axis. That is the picture's own, and
// the model says so. Every other number is the file's, through the Machines side's own builder, which is not changed.
//
// The parts are merged once, as they are built, by how they are drawn: the parts that turn (the file's rotor), the marks
// that show a turn (a ridge, a stripe, a row of dots), and the parts that stand, by their role (stator, bearing, export):
// one geometry for each, however many motors are drawn, each motor an instance of each. The parts' own forms are kept, not
// drawn, for what a press meets (`raycast`), and the parts that turn and those that stand are each merged once more into
// one form, for the outline.

import * as T from "../three.js";
import { buildMachine, problemsOf, spans } from "../lenses/machine_parts.js";

/** The level of detail of the Machines side the motor is drawn at: "Parts" (machine_parts.js, buildMachine). */
export const MOTOR_DETAIL = 2;

/** Whether a machine file holds, by its own rules (machine_parts.js, problemsOf): the problems, in words; none where it holds. */
export const machineProblems = (data) => {
  try {
    return problemsOf(data);
  } catch (error) {
    return [`it cannot be read as a machine's file: ${error.message}`];
  }
};

/**
 * One geometry of many drawn objects, each in the frame its matrix gives (an instanced object, each of its pieces): their
 * places and their normals, indexed, nothing else. Made once.
 */
function merged(objects) {
  const places = [], normals = [], index = [], m = new T.Matrix4(), piece = new T.Matrix4();
  let base = 0;
  for (const object of objects) {
    const pieces = object.isInstancedMesh ? object.count : 1;
    for (let k = 0; k < pieces; k += 1) {
      if (object.isInstancedMesh) object.getMatrixAt(k, piece);
      else piece.identity();
      m.multiplyMatrices(object.matrixWorld, piece);
      const made = object.geometry.clone().applyMatrix4(m), position = made.attributes.position, normal = made.attributes.normal;
      for (let v = 0; v < position.count; v += 1) {
        places.push(position.getX(v), position.getY(v), position.getZ(v));
        normals.push(normal.getX(v), normal.getY(v), normal.getZ(v));
      }
      if (made.index) for (let n = 0; n < made.index.count; n += 1) index.push(base + made.index.getX(n));
      else for (let n = 0; n < position.count; n += 1) index.push(base + n);
      base += position.count;
      made.dispose();
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(places, 3));
  geometry.setAttribute("normal", new T.Float32BufferAttribute(normals, 3));
  geometry.setIndex(base > 65535 ? new T.Uint32BufferAttribute(index, 1) : new T.Uint16BufferAttribute(index, 1));
  geometry.computeBoundingSphere();
  return geometry;
}

export class FootMachine {
  /**
   * `entry` is the species' entry for the machine ({ id, label, called, at, file }); `data` its file, read and holding
   * (machineProblems empty). Builds the machine's parts once, in nanometres, with the Machines side's builder.
   */
  constructor(entry, data, { level = MOTOR_DETAIL } = {}) {
    this.entry = entry;
    this.data = data;
    this.level = level;
    const at = spans(data), bent = data.parts.find((part) => part.kind === "tube" && part.bend);
    // The rotor's parts by the file's own list of them (its motion), and what the model's thread stands for: the part the
    // file starts its filament with, the one after the junction (or the bent part), which is not drawn.
    const rotor = new Set(data.motion?.rotor?.parts ?? data.parts.filter((part) => part.turns).map((part) => part.id));
    const thread = data.parts.find((part) => part.kind === "tube" && part.from && part !== bent && rotor.has(part.id) && (data.parts.find((one) => one.id === part.from)?.between?.includes(bent?.id) || part.from === bent?.id)) ?? null;
    // A copy for the builder: no envelope, no start of the filament, no arrow, and the bent part drawn straight over its span.
    const straight = bent && at.get(bent.id) ? { ...bent, length_nm: { ...bent.length_nm, nm: at.get(bent.id).hi - at.get(bent.id).lo } } : null;
    const copy = {
      ...data,
      layers: [],
      parts: data.parts.filter((part) => part !== thread).map((part) => (part === bent && straight ? straight : part)),
      motion: data.motion ? { ...data.motion, rotor: data.motion.rotor ? { ...data.motion.rotor, way: undefined } : undefined } : undefined,
    };
    // What the builder asks of its host: a stand-in material for each role (the drawing's own are the model's), and the
    // objects it puts in the picture, by the part they draw.
    const roles = new Map(), byPart = new Map(), unused = [];
    const ctx = {
      material: (role) => {
        if (!roles.has(role)) roles.set(role, Object.assign(new T.MeshBasicMaterial({ side: T.DoubleSide }), { userData: { role } }));
        return roles.get(role);
      },
      add: (object, id) => {
        const part = typeof id === "string" ? id.split(":").at(-1) : null;
        if (part && byPart.has(part)) byPart.get(part).push(object);
        else if (part) byPart.set(part, [object]);
        else unused.push(object); // a swept form, the arrow: not drawn here
      },
    };
    const built = buildMachine(ctx, copy, { level });
    built.root.scale.setScalar(1); // in nanometres, about the machine's own axis
    built.root.updateMatrixWorld(true);
    this.materials = [...roles.values()];
    // Each part drawn: its id, its label, its role, whether it turns (the file's rotor), and its objects.
    this.parts = built.items.filter((item) => !item.layer && byPart.has(item.part)).map((item) => ({ id: item.part, label: item.label, role: item.role, turns: rotor.has(item.part), objects: byPart.get(item.part).filter((object) => object.isMesh) }));
    for (const part of this.parts) for (const object of part.objects) object.geometry.computeBoundingSphere();
    this.thread = thread ? { id: thread.id, label: thread.label } : null;
    // The swept forms and the arrow the builder made are let go: nothing of them is drawn.
    for (const object of unused) object.traverse?.((node) => node.geometry?.dispose());
    // Merged by how each is drawn: the parts that turn, their marks, and the parts that stand by role.
    const sets = new Map();
    for (const part of this.parts) {
      for (const object of part.objects) {
        const mark = object.material?.userData?.role === "mark", key = part.turns ? (mark ? "turning-marks" : "turning") : mark ? "still-marks" : part.role;
        if (!sets.has(key)) sets.set(key, { key, role: mark ? "mark" : part.turns ? "rotor" : part.role, turns: part.turns, mark, objects: [] });
        sets.get(key).objects.push(object);
      }
    }
    this.groups = [...sets.values()].map((set) => ({ key: set.key, role: set.role, turns: set.turns, mark: set.mark, geometry: merged(set.objects) }));
    // The forms the outline draws: every part that turns, marks and all, as one; and every part that stands, as one.
    this.hulls = { turning: merged(this.parts.filter((part) => part.turns).flatMap((part) => part.objects)), still: merged(this.parts.filter((part) => !part.turns).flatMap((part) => part.objects)) };
    // Its extent as drawn, along its axis and across it, in nanometres.
    let lo = Infinity, hi = -Infinity, round = 0;
    for (const group of this.groups) {
      const position = group.geometry.attributes.position;
      for (let v = 0; v < position.count; v += 1) {
        lo = Math.min(lo, position.getY(v));
        hi = Math.max(hi, position.getY(v));
        round = Math.max(round, Math.hypot(position.getX(v), position.getZ(v)));
      }
    }
    Object.assign(this, { lo, hi, widest: 2 * round });
    // Where the model's thread begins along the axis: where the last part drawn of the turning line ends (the junction, or
    // the bent part), from the file's spans.
    this.top = Math.max(...this.parts.filter((part) => part.turns && at.get(part.id)).map((part) => at.get(part.id).hi));
    this.spans = at;
    this.caster = new T.Raycaster();
    this.hits = [];
  }

  /** The labels of the parts drawn, as the file gives them: { turning, still }. */
  get labels() {
    return { turning: this.parts.filter((part) => part.turns).map((part) => part.label), still: this.parts.filter((part) => !part.turns).map((part) => part.label) };
  }

  /** The machine's name for itself, lower case: its file's `called`, or its label. */
  get called() {
    return this.data.called || this.data.label.toLowerCase();
  }

  /** A part's middle along the axis and its radius, in nanometres, from the file (machine_parts.js, spans), or null. */
  spanOf(id) {
    return this.spans.get(id) ?? null;
  }

  /**
   * Where a ray (a three.js Ray in the machine's own nanometres) first meets a part drawn that turns (`turns` true) or
   * that stands (false): { t, part } with `t` along the ray, or null. Each part's own form is met, by the bounds first;
   * nothing is made but the hits.
   */
  raycast(ray, turns) {
    const caster = this.caster, hits = this.hits;
    this.bounds ??= new T.Sphere(new T.Vector3(0, (this.lo + this.hi) / 2, 0), Math.hypot(this.widest / 2, (this.hi - this.lo) / 2));
    if (!ray.intersectsSphere(this.bounds)) return null;
    caster.ray.copy(ray);
    caster.near = 0;
    caster.far = Infinity;
    let best = null;
    for (const part of this.parts) {
      if (part.turns !== turns) continue;
      for (const object of part.objects) {
        hits.length = 0;
        object.raycast(caster, hits);
        for (const hit of hits) if (!best || hit.distance < best.t) best = { t: hit.distance, part };
      }
    }
    hits.length = 0;
    return best;
  }

  dispose() {
    for (const group of this.groups) group.geometry.dispose();
    this.hulls.turning.dispose();
    this.hulls.still.dispose();
    for (const part of this.parts) for (const object of part.objects) object.geometry.dispose();
    for (const material of this.materials) material.dispose();
  }
}
