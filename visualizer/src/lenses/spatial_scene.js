// What one run of a spatial replay looks like at a time: its shapes, each placed by the frame it sits in
// (docs/spatial_replay_v2/SPECIFICATION.md, sections 7, 8.1, 8.2, 13.3 and 13.4).
//
// It draws what the package declares and nothing else, but for what the lens lends it (`lent`): where the visitor has
// chosen a body model for the run (src/lenses/spatial_body.js; decision 15), the declared shapes of the entities that
// model draws are of the kind that stands for nothing drawn (spatial_kinds.js, StoodFor), and the model is placed here
// with the rest, at the same time and about the same origin; and so is the path of a part, where one is drawn
// (src/lenses/spatial_path.js). Each kind of shape is a class of its own (src/lenses/
// spatial_kinds.js, ShapeKind and KINDS), found once for each shape: how far it reaches, how thick it is, its parts,
// how it is placed, what it sweeps out when turned fast and what colours it are asked of it, and the scene holds only
// what every kind shares. Every shape but a curve is drawn with instances of a few shared unit forms (src/lenses/
// spatial_forms.js), one instanced mesh for each form and finish, so that a scene of many entities is still a handful of
// draw calls:
//   - a sphere is a sphere; a capsule a cylinder with a hemisphere at each end, their rims meeting vertex on vertex, so
//     that it is one smooth form; a marker a bead of one size on the screen, since a point has no size in the run;
//   - a heading an arrow of revolution (a rounded tail, a rod, a cone for its head), the same all the way round its
//     own line: a run that records where a thing points and not how it is turned about that line gets no mark that
//     could seem to show a turn (section 7.3);
//   - frame axes three thin arrows;
//   - each of the six declared forms (an ellipsoid, a cylinder, a ring, a cone, a box, a helix) one instance of its unit
//     form, turned and sized once from its declaration; a ring's and a helix's unit form is made once for each set of
//     their proportions, and shared.
// A curve is one continuous swept tube through its recorded points (section 8.2), rebuilt at each time into buffers
// made once: straight between neighbouring points, round at each point and at each end of a run of points that are
// there. Nothing is drawn to a point that is missing, the points of one topology epoch are never joined to those of
// another (the reader gives one epoch's at a time), and no spline is laid through them. Where a curve's material
// frames are recorded, a tick at each point shows how its material is turned there.
//
// A frame's place comes from the reader (src/spatial/package.js) in 64-bit numbers; the scene is drawn about a local
// origin, so that a small part on a body far from the run's origin keeps its precision on the graphics card. Where the
// scene places a frame a recorded phase turns (a body model's turning parts, or a shape on or below such a frame), every
// frame of the run is read at once, typed, the first time a placing asks for one (RunView.framesAt: each pose track and
// each phase track read once for all its frames, each frame composed once along its parents, the same 64 bits as
// `frame()`), into the scene's own buffers, each frame's slot made once and holding views of them; elsewhere each frame
// it places is read alone, once a placing (`frameOf`). How sharply a turning frame is drawn is the lens's to read, and it
// reads it only for a frame something the scene draws stands on (`wantsSharpness`). A shape whose frame,
// place or heading has no state at the time is not drawn, and neither is the shape of an entity outside its life.
// Placing the scene at a time makes no object of its own: its matrices, vectors and buffers are made once.
//
// Each form is drawn at a tessellation that fits its size on the screen (`setView`), and its finish says what it is
// (src/lenses/spatial_finish.js): glazed for a shape the run records, unglazed and engraved for an illustration, a
// bright bead for a mark. It names no species: a package's own words are all the words it shows of the run.
//
// A shape a package says is see-through (`see_through`) is drawn in its finish as glass (spatial_finish.js), so that
// what lies inside it can be seen: its far side and then its near side, after everything opaque, each writing no depth.
// The order of see-through shapes among themselves is kept so that one inside another is right from every direction:
//   - each form's see-through instances are two instanced meshes, its far sides and its near sides, by their size on a
//     scale of quarter octaves (`bin`); every far side is drawn before every near side, the larger sizes' far sides
//     first and their near sides last (renderOrder); a faint glass of colour by value goes between the two;
//   - within each mesh the instances are drawn far to near from the camera (`order`): the far sides by the distance to
//     their furthest point, the near sides by the distance to their nearest, which puts a shape's far side before that
//     of one inside it, and its near side after;
//   - a tube's or a surface's glass is drawn as the outermost.
// Two see-through shapes side by side, one partly in front of the other, are drawn the far one's far side and the near
// one's far side, then the far one's near side and the near one's: the glass of the near one's far side is then under
// the far one's near side where the two overlap on the screen, which no draw order of whole passes avoids.
//
// A press on a see-through shape takes what lies inside it, between where the press's ray enters it and where it leaves
// it, where the ray meets anything there that can be chosen, and the shape itself otherwise (`takesShell`); it never
// reaches through the shape to what lies behind it.

import * as T from "../three.js";
import { focalOf } from "../core/focal.js";
import { apply } from "../spatial/math.js";
import { memberParts } from "../spatial/contract.js";
import { memberAliveIn, memberRow } from "../spatial/package.js";
import { levelFor, toPicture, unitForm } from "./spatial_forms.js";
import { BLANK, SEE_ORDER, finishMaterial, ghostMaterial, ringSpacing, setTheme } from "./spatial_finish.js";
import { entityId, pointId } from "./spatial_ids.js";
import { colourRead } from "./spatial_colour.js";
import { CurveSweep, MARKER_SIZE, StoodFor, kindOf, markPixels } from "./spatial_kinds.js";
import { wayOf } from "./spatial_junctions.js";
import { SweptBatch, SweptBody, SweptMark } from "./spatial_swept.js";

/** An entity's place in the reader's life spans (ArmScene.lifeIndex): not found yet; asked of the reader; not held. */
export const LIFE_UNKNOWN = -3, LIFE_ASK = -2, LIFE_NONE = -1;

export { MARKER_PIXELS, MARK_FLOOR, markPixels } from "./spatial_kinds.js";
const ORIGIN = Object.freeze([0, 0, 0]);
/** The world's own frame, as the reader gives it: always there, at the origin, not turned. */
const WORLD = Object.freeze({ available: true, position: Object.freeze([0, 0, 0]), orientation: Object.freeze([0, 0, 0, 1]) });
/** The slot of a frame the run's typed read does not list: never placed (the reader's `frame()` says why). */
const UNLISTED = Object.freeze({ available: false, k: -1 });
/** A shape's slot of the colour's row where it is a followed member of the colour's population: its value is read alone, by its id. */
const MEMBER = -2;

/** Put the first `count` rows of `width` numbers of an array into the order `perm` gives (row k takes row perm[k]), through `scratch`. */
function gather(array, perm, count, width, scratch) {
  for (let k = 0, to = 0; k < count; k += 1) for (let n = 0, from = perm[k] * width; n < width; n += 1) scratch[to++] = array[from + n];
  for (let i = 0, size = count * width; i < size; i += 1) array[i] = scratch[i];
}

/** Which finish a shape is drawn in: a mark, an illustration, or a shape the run records (section 10.2). */
export const finishOf = (shape) => (kindOf(shape).mark ? "mark" : shape.origin?.kind === "illustrative" ? "illustrated" : "recorded");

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
    const frame = run.frame(shape.frame_id, time);
    if (shape.population_id !== undefined) {
      // A population's shape: as far as the farthest corner of the box of its members (spatial_kinds.js, CrowdKind.spots).
      const spots = [];
      if (frame.available) kindOf(shape).spots(run, frame, null, time, spots);
      for (let k = 0; k < spots.length; k += 4) extent = Math.max(extent, Math.hypot(spots[k], spots[k + 1], spots[k + 2]) + spots[k + 3]);
      continue;
    }
    const anchor = anchorOf(run, shape, time, "at");
    if (frame.available && anchor) extent = Math.max(extent, Math.hypot(...apply(frame, anchor)) + kindOf(shape).reach());
  }
  return extent;
}

/**
 * The middle of a run's shapes at one time and how far they reach from it, in the run's length unit: { centre, radius }.
 * The middle is that of the box that holds every shape; shapes with no state there are left out. Null where nothing
 * can be placed. Each shape reaches as far as its kind says (`spots`): a curve as far as each of its points, any other
 * shape as far as it reaches from its own place.
 */
export function boundsOf(run, time) {
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity], spots = [];
  for (const shape of run.shapes.values()) {
    if (shape.population_id !== undefined) {
      // A population's shape reaches as far as the box of its members given then (spatial_kinds.js, CrowdKind.spots).
      const frame = run.frame(shape.frame_id, time);
      if (frame.available) kindOf(shape).spots(run, frame, null, time, spots);
      continue;
    }
    if (run.alive && !run.alive(shape.entity_id, time)) continue;
    const frame = run.frame(shape.frame_id, time), anchor = anchorOf(run, shape, time, "at");
    if (!frame.available || !anchor) continue;
    kindOf(shape).spots(run, frame, anchor, time, spots);
  }
  if (!spots.length) return null;
  for (let k = 0; k < spots.length; k += 4) {
    for (let n = 0; n < 3; n += 1) {
      low[n] = Math.min(low[n], spots[k + n] - spots[k + 3]);
      high[n] = Math.max(high[n], spots[k + n] + spots[k + 3]);
    }
  }
  const centre = low.map((value, n) => (value + high[n]) / 2);
  let radius = -Infinity;
  for (let k = 0; k < spots.length; k += 4) radius = Math.max(radius, Math.hypot(spots[k] - centre[0], spots[k + 1] - centre[1], spots[k + 2] - centre[2]) + spots[k + 3]);
  return { centre, radius };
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
  constructor(run, { scale, colours, numbers = null, dark = false, colouring = null, body = null, lineage = false }) {
    this.run = run;
    this.scale = scale;
    this.numbers = numbers;
    this.dark = dark;
    this.lineage = Boolean(lineage); // whether a population's lineage is drawn: the picture's own lines (spatial_population.js)
    this.group = new T.Group();
    this.shapes = [...run.shapes.values()];
    this.shapeIndex = new Map(this.shapes.map((shape, i) => [shape.representation_id, i]));
    // What the lens lends the scene, kept by the lens across the scenes it makes: a body model for the run (`body`,
    // src/lenses/spatial_body.js) and the path of one of its parts (`path`, `setPath`; src/lenses/spatial_path.js).
    // Each is fitted to the screen and placed with the shapes (`lent`), and let go of, not disposed, with the scene.
    this.body = body;
    this.path = null;
    this.field = null; // and a field given by a rule (`setField`; src/lenses/spatial_field.js), lent the same way
    this.guests = new Map(); // and the lens's other guests by name (`setGuest`): an exchange's marks, every body's trails
    this.lent = body ? [body] : [];
    this.zoom = 1; // how much larger than its scale the lens draws the arm's group just now (an eased change of scale): a size on the screen counts it
    // Each shape's kind (spatial_kinds.js), found once: everything the scene asks of a shape, it asks of its kind. A
    // shape of an entity the body model draws is of the kind that stands for nothing drawn: its place is still read.
    this.kinds = this.shapes.map((shape) => (body?.draws(shape.entity_id, shape) ? new StoodFor(shape) : kindOf(shape)));
    this.modelled = Uint8Array.from(this.kinds, (kind) => (kind instanceof StoodFor ? 1 : 0));
    // Which shapes the quantity that colours the picture covers: a shape of an entity its track records, or a curve
    // its values lie on (its kind says). A mark keeps its finish, a mark's look, whether it is coloured or not.
    const track = colouring ? run.tracks.get(colouring.trackId) : null;
    // For a quantity that lists members, the place of the member chosen (`member`, { member_id, label }) among each
    // element's numbers, as this run's quantity lists them; 0 for a quantity of one number; -1 where this run's quantity
    // does not list it, and it then colours nothing here.
    // (spatial_colour.js, colourRead: the one rule, which a body model and a path lent to the scene keep too.)
    const asked = colourRead(track, colouring?.member), memberAt = asked.at;
    this.colouring = colouring ? { ...colouring, track, along: Boolean(track?.onPoints), memberAt, ask: asked.ask } : null;
    this.covered = new Uint8Array(this.shapes.length);
    this.kinds.forEach((kind, i) => (this.covered[i] = track && memberAt >= 0 && kind.covers(track, run) ? 1 : 0));
    // Each shape's entity's place in the list of the quantity that colours the picture, found once, for reading every
    // entity's value at once (paint); and what the reader is asked of a shape's own value where it is read alone. A
    // quantity of a population lists no entities: a followed member's own shape takes its value alone, by its id
    // (MEMBER, read one by one: they are few), and the population's own shape every member's at once (its drawing).
    const places = track?.entities ? new Map(track.entities.map((id, k) => [id, k])) : null;
    this.colourSlots = Int32Array.from(this.shapes, (shape, i) => (track?.population && this.covered[i] && !this.kinds[i].crowd ? MEMBER : (places?.get(shape.entity_id) ?? -1)));
    this.colourAsked = this.shapes.map((shape) => asked.ask(shape.entity_id));
    // A mark on a part that is coloured keeps its own tone, so that it can still be followed on that part; a point that is
    // all an entity has to show takes the colour.
    const colouredBodies = new Set(this.shapes.filter((shape, i) => this.covered[i] && !this.kinds[i].mark).map((shape) => shape.entity_id));
    this.shapes.forEach((shape, i) => this.kinds[i].mark && colouredBodies.has(shape.entity_id) && (this.covered[i] = 0));
    // Which shapes are drawn see-through: those a package says are, and that have an inside (a mark never has).
    this.seeing = Uint8Array.from(this.shapes, (shape, i) => (shape.see_through === true && this.kinds[i].encloses ? 1 : 0));
    // Each instance: which shape it draws, as which part, in which form and finish; a see-through shape's in two forms,
    // its far sides and its near sides, by its size's quarter octave.
    this.forms = new Map(); // "<unit form>:<finish>[:<side>:<bin>]" -> { unit, finish, side, bin, parts, mesh, look, reach, level, geometries }
    const put = (key, unit, finish, side, bin, item, reachInPicture) => {
      if (!this.forms.has(key)) this.forms.set(key, { key, unit, finish, side, bin, parts: [], reach: 0 });
      const form = this.forms.get(key);
      form.parts.push(item);
      form.reach = Math.max(form.reach, reachInPicture);
      return form;
    };
    // A see-through part is ordered by its whole shape's reach (a capsule's, not its shaft's), and a press that enters
    // one of a shape's parts may leave by another: each shape's far sides are listed, every part of it.
    this.farSides = this.shapes.map(() => []);
    // A see-through shape drawn as faint glass while the picture is coloured by a quantity it does not record is one form
    // with its other shapes, not two sides: a press that meets it is let through to what lies inside it all the same
    // (fadedExit), its parts listed here. Before 13 December 2026 it took every press it met, and a box about the whole
    // medium, faded under a colour, swallowed every press and hover on the bodies inside it.
    this.fadedSides = this.shapes.map(() => []);
    const add = (unit, finish, item, reachInPicture) => {
      item.si = this.shapeIndex.get(item.shape.representation_id);
      if (!this.seeHere(item.si, finish)) {
        const form = put(`${unit}:${finish}`, unit, finish, null, null, item, reachInPicture);
        if (finish === "faded" && this.seeing[item.si] === 1) this.fadedSides[item.si].push({ form, item });
        return;
      }
      item.reach = this.kinds[item.si].reach() * scale;
      const bin = Math.floor(4 * Math.log2(Math.max(item.reach, 1e-9)));
      const back = put(`${unit}:${finish}:back:${bin}`, unit, finish, "back", bin, item, reachInPicture), front = put(`${unit}:${finish}:front:${bin}`, unit, finish, "front", bin, item, reachInPicture);
      this.farSides[item.si].push({ form: back, item });
    };
    // What is drawn as a drawing of its own, made anew at each time (a curve's tube), and each shape's, or null.
    this.drawings = [];
    this.drawingOf = new Array(this.shapes.length).fill(null);
    this.sweeps = []; // the curves' tubes among them (spatial_kinds.js, CurveSweep)
    this.surfaces = []; // and the surfaces' faces (spatial_surface.js, SurfaceDrawing)
    this.crowds = []; // and the populations' shapes (spatial_population.js, CrowdDrawing)
    // The radius in the picture of the thinnest shape of each part that is not a mark and has an inside: no mark of the
    // part is drawn wider.
    const thinnest = new Map();
    this.kinds.forEach((kind, i) => !kind.mark && kind.inside && thinnest.set(this.shapes[i].entity_id, Math.min(thinnest.get(this.shapes[i].entity_id) ?? Infinity, kind.thickness(scale))));
    // `own` is a shape's own finish, faint glass or not; `way` the sign of the arrow a quantity that is directed and
    // colours it puts on it (spatial_junctions.js, wayOf), 0 where none.
    this.shapes.forEach((shape, i) => {
      const kind = this.kinds[i], finish = this.finishHere(i), context = { finish, own: finishOf(shape), scale, run, thinnest, see: this.seeHere(i, finish), way: this.covered[i] ? wayOf(track) : 0 };
      kind.parts(add, context);
      const drawing = kind.drawing(i, context);
      if (!drawing) return;
      this.drawings.push(drawing);
      this.drawingOf[i] = drawing;
      if (drawing instanceof CurveSweep) this.sweeps.push(drawing);
      else if (drawing.crowd) this.crowds.push(drawing);
      else this.surfaces.push(drawing);
    });
    // The materials of the finishes, one for the instanced forms and one for the tubes, which carry their colour in their vertices.
    this.materials = new Map();
    this.units = new Map(); // "<unit form>:<level>" -> its geometry, made when first wanted
    for (const form of this.forms.values()) {
      const count = Math.max(1, form.parts.length);
      // Each instance's look: where its piece stands along its shape's axis and which way, whether it has no value, and its rings' spacing.
      form.look = new T.InstancedBufferAttribute(new Float32Array(count * 4), 4).setUsage(T.DynamicDrawUsage);
      form.parts.forEach((item, k) => form.look.setXYZW(k, item.axial, item.way, 0, ringSpacing(this.kinds[item.si].thickness(scale))));
      form.geometries = [];
      form.level = 1;
      form.mesh = new T.InstancedMesh(this.formGeometry(form, form.level), this.material(form.finish, false, true, form.side), count);
      form.mesh.count = form.parts.length;
      form.mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      form.mesh.frustumCulled = false; // instances move every frame; the bounds of the first frame would cull them wrongly
      // Shapes cast shadows on one another; a mark is a point or a tick of the run's own frames, and casts none, nor does
      // the flat mark of a junction's way; glass casts none, and a see-through shape's glass takes the shadows of what is
      // inside it and round it.
      form.mesh.castShadow = form.finish !== "mark" && form.finish !== "ink" && form.finish !== "faded" && !form.side;
      form.mesh.receiveShadow = form.finish !== "mark" && form.finish !== "faded";
      // A press chooses the shape's entity; a press on a material frame's tick, the point it stands on.
      form.mesh.userData.pick = (hit) => {
        const item = hit.instanceId == null ? null : form.parts[hit.instanceId];
        return item ? ((item.part === "tick" ? this.pointAt(item.si, item.k, item.shape) : null) ?? this.idOf(item.shape)) : null;
      };
      if (form.side === "back") form.mesh.userData.unpickable = true; // a press meets a see-through shape where it enters it
      if (form.side === "front") this.shell(form.mesh, (hit, caster, out) => this.exitOf(form, hit, caster, out));
      // Faint glass that draws a see-through shape: that shape's instances let a press through as its near side would.
      else if (form.finish === "faded" && form.parts.some((item) => this.seeing[item.si] === 1)) this.shell(form.mesh, (hit, caster, out) => this.fadedExit(form, hit, caster, out), (hit) => this.seeing[form.parts[hit.instanceId]?.si] === 1);
      this.group.add(form.mesh);
    }
    // The order see-through glass is drawn in: every far side before every near side, the larger sizes' far sides first
    // and their near sides last; faint glass between the two. Each form's instances are put in order at each placing.
    this.seeForms = [...this.forms.values()].filter((form) => form.side);
    const bins = [...new Set(this.seeForms.map((form) => form.bin))].sort((a, b) => b - a);
    for (const form of this.seeForms) {
      const rank = bins.indexOf(form.bin);
      form.mesh.renderOrder = form.side === "back" ? SEE_ORDER.back + rank / 1000 : SEE_ORDER.front + (bins.length - 1 - rank) / 1000;
      // The scratch its order is found and gathered in (order): each instance's key and place, and room for one array.
      form.keys = new Float64Array(Math.max(1, form.parts.length));
      form.perm = new Uint32Array(Math.max(1, form.parts.length));
      form.scratch = new Float32Array(Math.max(1, form.parts.length) * 16);
      form.held = new Array(form.parts.length).fill(null);
    }
    this.glassy = this.seeing.some(Boolean);
    // What is lent is drawn among the glass as the scene's own faint glass is: whatever of it is see-through after
    // every far side and before every near side, each mesh keeping its own order among the others (its `renderOrder`
    // as it was made, kept in `userData.order`); what is solid keeps its order. Seen to at each placing, since what is
    // lent makes its meshes as it needs them and a colour by value changes which of them are see-through.
    this.among = (node) => {
      const material = node.material;
      if (!material) return;
      const own = (node.userData.order ??= node.renderOrder), see = Array.isArray(material) ? material.some((one) => one.transparent) : material.transparent;
      node.renderOrder = see ? SEE_ORDER.faded + Math.min(own, 99) / 1000 : own;
    };
    if (this.glassy) for (const form of this.forms.values()) if (form.finish === "faded") form.mesh.renderOrder = SEE_ORDER.faded;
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
    // Each drawing's mesh, in the material of its finish for a form whose colour is in its vertices.
    for (const drawing of this.drawings) {
      const mesh = drawing.make(this);
      if (this.glassy && drawing.finish === "faded") mesh.renderOrder = SEE_ORDER.faded;
      this.group.add(mesh);
    }
    // The swept forms of the parts on a frame a recorded phase turns, shown in their place when the frame turns too far
    // in one drawn frame for them to be followed (section 13.4; src/lenses/spatial_swept.js): a mark's ring about the
    // axis, and a shape's body of revolution, in the shape's own finish, each as its kind says. A part on the axis, or one
    // that is the same all the way round it, has none: nothing of it could seem to turn.
    this.rings = [];
    this.bodies = [];
    this.bodyOf = new Array(this.shapes.length).fill(null);
    this.shapes.forEach((shape, i) => {
      const attachment = run.frames.get(shape.frame_id)?.frame.phase_attachment;
      if (!attachment) return;
      const form = this.kinds[i].swept(this, i, attachment);
      if (!form) return;
      form.mesh.userData.pick = () => this.idOf(shape);
      if (form instanceof SweptMark) this.rings.push(form);
      else {
        this.bodies.push(form);
        this.bodyOf[i] = form;
      }
      this.group.add(form.mesh);
    });
    // Drawn in a few draws: the rings of one size and the bodies of one outline each instanced (spatial_swept.js).
    this.swept = new SweptBatch(this.rings, this.bodies, this.group, (form) => this.idOf(form.shape));
    this.sharp = new Map(); // frame id -> how sharply its marks are drawn, 0 to 1
    // The frames something the scene draws stands on, by each frame's own id (a shape's sharpness is its own frame's):
    // each shape's but those a body model stands in place of, and each turning part's that a body model draws. The lens
    // reads how sharply a turning frame is drawn only for these (wantsSharpness): a run's own shapes on its bodies alone
    // stand on no turning frame, and at 256 bodies the lens read 1,280 to 2,560 angles a frame for none of them.
    this.shapeFrames = new Set(this.shapes.flatMap((shape, i) => (this.kinds[i] instanceof StoodFor ? [] : [shape.frame_id])));
    this.sharpSkipped = new Map(); // a frame's id -> the placing for which the lens left its sharpness unread (skipSharpness)
    this.readSharp = null; // the lens's reading of a frame's sharpness over the stretch of the placing to come, for one it left unread and is asked after all (sharpnessOf)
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
    // The frames the scene places, read at once at each placing (RunView.framesAt with `frames`: VIEWER_AND_PACKAGER.md,
    // section 18.16) into these buffers, made here; a frame's slot (frameOf) is made once and holds views of them. The list
    // of frames wanted is made here, once: each shape's frame, each body's frame and each turning part's frame of the body
    // model, and each field's frame; the reader adds every frame they hang from, and reads only the pose and phase tracks
    // that place them (a run's own shapes on its bodies alone: the pose track, and no phase track). A frame asked for that
    // is not on the list (a guest's own) is read alone (`frame()`), once a placing; so is every frame where the reader has
    // no typed read (a stand-in).
    this.frameSlots = new Map(); // a frame's id -> its slot: { stamp, k, available, loading, position, orientation } (or { stamp, frame } alone)
    this.typedFrames = typeof run.framesAt === "function";
    this.framesOnce = typeof run.framesAtOnce === "function";
    // Each shape's entity's place in the reader's life spans (RunView.lifeSpans), found the first time it is placed
    // (lifeIndex): LIFE_UNKNOWN until then.
    this.lifeOf = new Int32Array(n).fill(LIFE_UNKNOWN);
    const frames = this.typedFrames ? run.frames.size : 0;
    this.frameRead = { positions: new Float64Array(3 * frames), orientations: new Float64Array(4 * frames), valid: new Uint8Array(frames) }; // what framesAt writes into
    const wanted = new Set(this.shapes.map((shape) => shape.frame_id));
    for (const binding of body?.model?.bindings ?? []) wanted.add(binding.body.frame);
    for (const part of body?.model?.turning ?? []) wanted.add(part.frame);
    for (const field of run.fields?.values() ?? []) wanted.add(field.frame_id);
    this.frameWant = [...wanted].filter((id) => run.frames?.has(id)); // the frames the scene places, by id (given to framesAt)
    // And every frame they hang from (the reader composes them too, and the scene may ask for one: a swept form's parent).
    this.frameWanted = new Set();
    for (const id of this.frameWant) for (let at = id, n = 0; at && at !== "world" && n < 64 && !this.frameWanted.has(at); n += 1) (this.frameWanted.add(at), (at = run.frames.get(at)?.frame.parent_frame_id));
    this.frameAsk = { ...this.frameRead, frames: this.frameWant }; // made once: the reader works out what the list needs once
    this.frameIndex = null; // a frame's id -> its place in the reader's list (framesAt's `ids`), from its first answer
    this.framesStamp = -1; // the placing the buffers were last read at
    this.framesFound = null; // the reader's last answer (its status)
    this.places = new Map(); // a position track's id -> { stamp, found, slots }: every entity's place, read once at each time
    this.anchors = this.shapes.map(() => new Float64Array(3)); // each shape's place in its frame, where a track gives it
    this.slotOf = new Array(n).fill(undefined); // each shape's entity's place in its position track's list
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
    this.eye = new T.Vector3(); // the camera in the arm's own coordinates, for the order of see-through glass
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

  /**
   * The finish shape `i` is drawn in here: its own (finishOf), or, while colour carries a quantity that does not cover it,
   * faint glass; a mark keeps its own.
   */
  finishHere(i) {
    return this.colouring && !this.covered[i] && !this.kinds[i].mark ? "faded" : finishOf(this.shapes[i]);
  }

  /** A unit form at a level (spatial_forms.js), made the first time it is wanted and held for the scene (a sheet's seams take the scene's own). */
  unit(name, level) {
    const key = `${name}:${level}`;
    if (!this.units.has(key)) this.units.set(key, unitForm(name, level));
    return this.units.get(key);
  }

  /** The geometry of a form at a level: the unit form's, with the form's own look of each instance beside it. */
  formGeometry(form, level) {
    if (form.geometries[level]) return form.geometries[level];
    const unit = this.unit(form.unit, level), geometry = new T.BufferGeometry();
    if (unit.index) geometry.setIndex(unit.index);
    for (const [name, attribute] of Object.entries(unit.attributes)) geometry.setAttribute(name, attribute);
    geometry.setAttribute("aSpLook", form.look);
    geometry.boundingSphere = unit.boundingSphere;
    form.geometries[level] = geometry;
    return geometry;
  }

  /**
   * The material of a finish: for instanced forms, or for a form whose colour is in its vertices (a tube, a swept form, a
   * surface). A form with no inside (a surface) is drawn on both sides and shaded flat, each face in its own plane's
   * light, and lies a little behind lines drawn on it (a sheet's seams). `see` is a see-through shape's pass ("back",
   * "front", or "both" for a swept form), or null (spatial_finish.js, SEE).
   */
  material(finish, vertexColours, inside = true, see = null) {
    const key = `${finish}${vertexColours ? ":tube" : ""}${inside ? "" : ":open"}${see ? `:see-${see}` : ""}`;
    if (!this.materials.has(key)) {
      const material = finishMaterial(finish, { numbers: this.numbers, vertexColours, dark: this.dark, see });
      if (!inside) Object.assign(material, { side: material.userData.see ? material.side : T.DoubleSide, flatShading: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
      this.materials.set(key, material);
    }
    return this.materials.get(key);
  }

  /**
   * Draw a drawing's mesh (a tube's, a surface's) as a see-through shape's glass: the mesh its near side, and a child of
   * it with the same geometry its far side, both outermost in the glass's order, neither casting a shadow. A drawing that
   * gives its mesh a new geometry gives it to the child too (`mesh.userData.back`).
   */
  glaze(mesh, finish, inside = true) {
    mesh.material = this.material(finish, true, inside, "front");
    const back = new T.Mesh(mesh.geometry, this.material(finish, true, inside, "back"));
    back.renderOrder = SEE_ORDER.outerBack;
    mesh.renderOrder = SEE_ORDER.outerFront;
    back.frustumCulled = false;
    back.userData.unpickable = true; // a press meets the shape where it enters it
    back.receiveShadow = mesh.receiveShadow;
    mesh.castShadow = back.castShadow = false;
    mesh.userData.back = back;
    mesh.add(back);
    this.shell(mesh, (hit, caster, out) => back.raycast(caster, out));
    return back;
  }

  /** Whether shape `i` is drawn see-through in a finish: where it says so, and is neither faint glass already nor a mark. */
  seeHere(i, finish = this.finishHere(i)) {
    return this.seeing[i] === 1 && finish !== "faded" && finish !== "mark";
  }

  /**
   * Make `mesh` the near side of a see-through shape's glass: a press that meets it is let through to what lies inside the
   * shape (takesShell), and `exit(hit, caster, out)` puts into `out` where a ray leaves the same shape (its far side).
   */
  shell(mesh, exit, only = null) {
    mesh.userData.shellExit = exit;
    mesh.userData.pickFilter = (hit) => (only && !only(hit)) || this.takesShell(hit);
  }

  /**
   * Where a ray leaves a see-through shape drawn as faint glass (one form, its sides not apart) whose instance it met:
   * every part of that shape, seen from inside (its far side), as exitOf finds a near side's.
   */
  fadedExit(form, hit, caster, out) {
    const item = form.parts[hit.instanceId];
    if (!item) return;
    const probe = (this.probe ??= new T.Mesh()), back = (this.backSide ??= new T.MeshBasicMaterial({ side: T.BackSide }));
    for (const part of this.fadedSides[item.si]) {
      const k = part.form.parts.indexOf(part.item);
      if (k < 0) continue;
      probe.geometry = part.form.mesh.geometry;
      probe.material = back;
      part.form.mesh.getMatrixAt(k, this.matrix);
      probe.matrixWorld.multiplyMatrices(part.form.mesh.matrixWorld, this.matrix);
      probe.raycast(caster, out);
    }
  }

  /**
   * Where a ray leaves the shape of an instance of a see-through form whose near side it met: every far side of that
   * shape, each of its parts (a ray that enters a capsule's shaft may leave by a cap).
   */
  exitOf(form, hit, caster, out) {
    const item = form.parts[hit.instanceId];
    if (!item) return;
    const probe = (this.probe ??= new T.Mesh());
    for (const far of this.farSides[item.si]) {
      const k = far.form.parts.indexOf(far.item);
      if (k < 0) continue;
      probe.geometry = far.form.mesh.geometry;
      probe.material = far.form.mesh.material;
      far.form.mesh.getMatrixAt(k, this.matrix);
      probe.matrixWorld.multiplyMatrices(far.form.mesh.matrixWorld, this.matrix);
      probe.raycast(caster, out);
    }
  }

  /**
   * Whether a press whose ray meets a see-through shape where it enters it (`hit`, on its near side) takes the shape
   * itself: only where the ray meets nothing that can be chosen inside it, from there to where it leaves the shape. The
   * ray is the camera's through the point met. Something inside that is itself see-through counts: the press then goes
   * on to it, and it says in turn whether it is taken. What lies behind the shape is never reached through it.
   */
  takesShell(hit) {
    const camera = this.view?.camera, exit = hit.object.userData.shellExit;
    if (!camera || !exit) return true;
    const caster = (this.caster ??= new T.Raycaster()), found = (this.found ??= []);
    caster.ray.origin.copy(camera.position);
    caster.ray.direction.copy(hit.point).sub(camera.position).normalize();
    caster.near = 0;
    caster.far = Infinity;
    found.length = 0;
    exit(hit, caster, found);
    let leaves = Infinity;
    for (const item of found) if (item.distance > hit.distance && item.distance < leaves) leaves = item.distance;
    if (leaves === Infinity) return true;
    // Strictly between the two: what touches the shape where the ray enters or leaves it is not inside it.
    const touch = 1e-7 * (1 + leaves);
    caster.near = hit.distance + touch;
    caster.far = leaves - touch;
    found.length = 0;
    caster.intersectObject(this.group, true, found);
    for (const item of found) {
      if (item.object === hit.object && item.instanceId === hit.instanceId) continue;
      let shown = true, through = false, chosen = false;
      for (let node = item.object; node; node = node.parent) {
        if (!node.visible) shown = false;
        if (node.userData.unpickable) through = true;
        if (node.userData.pick) chosen = true;
      }
      if (shown && !through && chosen) return false;
    }
    return true;
  }

  /**
   * Each see-through form's instances in the order they are drawn, far to near from the camera: its far sides by the
   * distance to their furthest point, its near sides by the distance to their nearest. The order is an insertion sort of
   * the instances' places (`perm`) from the order they stood in at the last placing, which is nearly in order from one
   * frame to the next; where it changed, each instance's matrix, colour and look are gathered into it once, through
   * scratch made once. Nothing is allocated.
   */
  order() {
    if (!this.view || !this.seeForms.length) return;
    const eye = this.eye.copy(this.view.camera.position).sub(this.group.position);
    for (const form of this.seeForms) {
      const { parts, keys, perm } = form, count = parts.length, way = form.side === "back" ? 1 : -1;
      let moved = false;
      for (let k = 0; k < count; k += 1) {
        keys[k] = this.at[parts[k].si].distanceTo(eye) + way * parts[k].reach;
        perm[k] = k;
      }
      for (let k = 1; k < count; k += 1) {
        const p = perm[k], key = keys[p];
        let j = k;
        for (; j > 0 && keys[perm[j - 1]] < key; j -= 1) perm[j] = perm[j - 1];
        if (j !== k) moved = true;
        perm[j] = p;
      }
      if (!moved) continue;
      gather(form.mesh.instanceMatrix.array, perm, count, 16, form.scratch);
      if (form.mesh.instanceColor) gather(form.mesh.instanceColor.array, perm, count, 3, form.scratch);
      gather(form.look.array, perm, count, 4, form.scratch);
      const held = form.held;
      for (let k = 0; k < count; k += 1) held[k] = parts[perm[k]];
      for (let k = 0; k < count; k += 1) parts[k] = held[k];
      form.mesh.instanceMatrix.needsUpdate = true;
      if (form.mesh.instanceColor) form.mesh.instanceColor.needsUpdate = true;
      form.look.needsUpdate = true;
    }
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

  /** The tone of a shape's finish: the colour it is drawn in where nothing colours it by value; an arrow's, its own. */
  toneOf(shape, part = null) {
    if (part === "way") return this.colours.way ?? this.colours.mark;
    const finish = part === "tick" ? "mark" : finishOf(shape); // a faded part keeps the tone of its own finish
    return finish === "mark" ? this.colours.mark : finish === "illustrated" ? this.colours.context : this.colours.simulated;
  }

  setColours(colours) {
    this.colours = colours;
    this.paintedAt?.fill(-1); // every tone written again here: the value's colours with it at the next placing
    for (const form of this.forms.values()) {
      form.parts.forEach((item, k) => form.mesh.setColorAt(k, this.toneOf(item.shape, item.part)));
      if (form.mesh.instanceColor) form.mesh.instanceColor.needsUpdate = true;
    }
    for (const mark of this.rings) mark.tint(colours.mark);
    for (const body of this.bodies) body.tint(this.toneOf(body.shape));
    if (this.ghost) this.ghost.instanceColor = this.forms.get("sphere:mark").mesh.instanceColor;
    for (const drawing of this.drawings) drawing.tint(this.toneOf(drawing.shape), colours);
  }

  /** The page's theme: how the finishes draw their edges, and the look of no value. */
  setTheme(dark) {
    this.dark = dark;
    this.blankColour.set(BLANK[dark ? "dark" : "light"][0]);
    this.paintedAt?.fill(-1); // every shape painted again at the next placing: the look of no value is another grey
    for (const material of this.materials.values()) setTheme(material, dark);
    for (const body of this.bodies) setTheme(body.clear, dark);
    for (const drawing of this.drawings) drawing.setTheme(dark);
  }

  /** The scale that colours the picture, made again for the page's theme (src/lenses/spatial_colour.js). */
  setScale(scale) {
    if (this.colouring) this.colouring.scale = scale;
    this.paintedAt?.fill(-1); // every shape painted again on the new scale
  }

  /**
   * Colour each shape the quantity covers by its value at the time, read through the reader as the card reads it: the
   * same time, the same side, the same masks. A shape whose entity has no value then (missing, masked, outside what was
   * recorded) is drawn in the look of no value; along a tube, each point's value colours the half of each link beside it.
   * Every entity's value is read at once, typed (RunView.entitiesAt), and each shape takes its own from its entity's place
   * (`colourSlots`) and, for a quantity of members, the member's (`memberAt`): nothing is read for a member not shown.
   */
  paint(time, side) {
    const { run, rgb } = this, { trackId, scale, memberAt } = this.colouring, n = this.shapes.length;
    // What each shape was painted with last (its colour, or the look of no value: -1 where it was never painted), and
    // which shapes take another now: only those are written, and a form's colours are sent to the card only where one of
    // its parts changed (section 18.23). Between two saved rows of a quantity held as it was, nothing is written.
    // In 64 bits, as the scale gives them: a colour held in 32 would never be found the same again.
    const painted = (this.paintedRGB ??= new Float64Array(3 * n)), at = (this.paintedAt ??= new Int8Array(n).fill(-1)), changed = (this.paintChanged ??= new Uint8Array(n));
    changed.fill(0);
    for (let i = 0; i < this.shapes.length; i += 1) {
      if (!this.covered[i] || !this.shown[i] || this.drawingOf[i]) continue; // a drawing of its own colours itself
      const all = this.colourRow(time, side), values = all?.values ?? null;
      let ok;
      if (this.colourSlots[i] === MEMBER) {
        // A followed member's own shape, by its id: its value on its population's quantity, read alone.
        const found = run.sample(trackId, time, side, this.colourAsked[i]);
        ok = found.value !== undefined && scale.at(found.value, rgb) !== null;
      } else if (all) {
        const k = this.colourSlots[i];
        ok = values !== null && k >= 0 && all.valid[k] !== 0 && scale.at(values[k * all.width + memberAt], rgb) !== null;
      } else {
        const found = run.sample(trackId, time, side, this.colourAsked[i]); // a reader with no typed read (a stand-in)
        ok = found.value !== undefined && scale.at(found.value, rgb) !== null;
      }
      this.blankAt[i] = ok ? 0 : 1;
      const same = ok ? at[i] === 0 && painted[3 * i] === rgb[0] && painted[3 * i + 1] === rgb[1] && painted[3 * i + 2] === rgb[2] : at[i] === 1;
      if (same) continue;
      changed[i] = 1;
      at[i] = ok ? 0 : 1;
      if (ok) {
        painted.set(rgb, 3 * i);
        this.valueColour[i].setRGB(rgb[0], rgb[1], rgb[2], T.SRGBColorSpace);
      }
    }
    for (const form of this.forms.values()) {
      if (form.finish === "faded") continue;
      let painted = false, looked = false;
      for (let k = 0; k < form.parts.length; k += 1) {
        const item = form.parts[k], i = item.si;
        if (!changed[i] || !this.covered[i] || item.part === "tick" || item.own || !this.shown[i]) continue; // a part of its own tone keeps it
        const blank = this.blankAt[i];
        if (form.look.getZ(k) !== blank) {
          form.look.setZ(k, blank);
          looked = true;
        }
        // With no value, the colour a mark seen through a part shows is the look of no value's darker grey.
        form.mesh.setColorAt(k, blank ? this.blankColour : this.valueColour[i]);
        painted = true;
      }
      if (painted) (form.mesh.instanceColor.needsUpdate = true), (this.colourUploads = (this.colourUploads ?? 0) + 1);
      if (looked) form.look.needsUpdate = true;
    }
    for (let k = 0; k < this.rings.length; k += 1) {
      const i = this.rings[k].index;
      if (this.covered[i] && !changed[i]) continue;
      this.rings[k].tint(!this.covered[i] ? this.colours.mark : this.blankAt[i] ? this.blankColour : this.valueColour[i]);
    }
    // A shape's swept form takes its colour, or the look of no value; one the quantity does not cover keeps its tone.
    for (let k = 0; k < this.bodies.length; k += 1) {
      const body = this.bodies[k], i = body.index;
      if (changed[i] && this.covered[i] && this.shown[i]) body.tint(this.blankAt[i] ? null : this.valueColour[i]);
    }
    for (let k = 0; k < this.drawings.length; k += 1) {
      const drawing = this.drawings[k];
      // A sheet's drawing is painted for the junctions on its edges too, where the quantity is theirs (alsoPainted).
      if ((this.covered[drawing.index] || drawing.alsoPainted) && this.shown[drawing.index]) drawing.paint(this, time, side);
    }
  }

  /**
   * The row of the quantity that colours the picture at the time placed, every entity's at once, typed (RunView.entitiesAt):
   * read once for each placing, the first time a shape or a drawing asks for it, and given to each; null where the
   * quantity is not one of entities, or the reader has no typed read (a stand-in).
   */
  colourRow(time, side) {
    const { run, colouring } = this;
    if (!run.entitiesAt || colouring?.track?.axis !== "entity") return null;
    if (this.rowStamp !== this.stamp) {
      this.row = run.entitiesAt(colouring.trackId, time, side);
      this.rowStamp = this.stamp;
    }
    return this.row;
  }

  /** The number of the quantity that colours the picture of shape `i`'s entity at the time placed (its member's), or undefined. */
  colourValue(i, time, side) {
    const all = this.colourRow(time, side), k = this.colourSlots[i];
    if (!all || k === MEMBER) return this.run.sample(this.colouring.trackId, time, side, this.colourAsked[i]).value;
    return all.values && k >= 0 && all.valid[k] !== 0 ? all.values[k * all.width + this.colouring.memberAt] : undefined;
  }

  /** How sharply the marks of a frame are drawn (1: followed; 0: only their swept form). */
  setSharpness(frameId, sharp) {
    this.sharp.set(frameId, sharp);
  }

  /**
   * Whether the lens is to read how sharply a turning frame is drawn at the placing to come (SpatialLens.sharpen): where a
   * shape the scene draws stands on it; and where a body model's turning part does, unless the model's scene says that no
   * turn of that part can be seen (BodyScene.turnUnseen: its body a few pixels on the screen, or wholly off it, as judged
   * at the placing before, and nothing of it held by the visitor). Every other turning frame is left unread.
   */
  wantsSharpness(frameId) {
    if (this.shapeFrames.has(frameId)) return true;
    return Boolean(this.body?.drawsTurn(frameId)) && !this.body.turnUnseen(frameId);
  }

  /**
   * A turning frame the lens leaves unread for the placing to come: drawn sharp (1), never as it was last read, and marked
   * so that a part drawn after all at that placing (a body grown past the bound since the placing before) reads it then
   * (sharpnessOf).
   */
  skipSharpness(frameId) {
    this.sharp.set(frameId, 1);
    this.sharpSkipped.set(frameId, this.stamp + 1);
  }

  /**
   * How sharply a frame is drawn at this placing. A frame the lens left unread for it (skipSharpness) and asked for after
   * all is read now, once, from the lens's own stretch (`readSharp`); with no stretch given (a pause, a jump) it is sharp.
   */
  sharpnessOf(frameId) {
    if (this.sharpSkipped.get(frameId) === this.stamp) {
      this.sharpSkipped.delete(frameId);
      if (this.readSharp) this.sharp.set(frameId, this.readSharp(frameId));
    }
    return this.sharp.get(frameId) ?? 1;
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
    for (const drawing of this.drawings) if (drawing.setView(pixels, this)) changed = true;
    this.resizeMarks();
    // What the lens lends: a body model shows the level of detail its size on the screen asks for, a path keeps its width.
    for (const guest of this.lent) if (guest.fit(this)) changed = true;
    this.order();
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
    this.lent = [this.body, this.path, this.field, ...this.guests.values()].filter(Boolean);
    if (!this.path) return;
    this.group.add(this.path.group);
    if (this.view) this.path.fit(this);
  }

  /**
   * Draw a field in this arm (a FieldGuest, src/lenses/spatial_field.js), or none (null): the lens's, kept across scenes
   * as a path is, placed with the shapes at each time and let go of, not disposed, with the scene.
   */
  setField(field) {
    if (this.field === (field ?? null)) return;
    if (this.field) this.group.remove(this.field.group);
    this.field = field ?? null;
    this.lent = [this.body, this.path, this.field, ...this.guests.values()].filter(Boolean);
    if (this.field) this.group.add(this.field.group);
  }

  /**
   * Lend the scene a guest of the lens's under a name (an exchange's marks, every body's trails), or none (null): placed
   * with the shapes at each time as a path is, and let go of, not disposed, with the scene.
   */
  setGuest(name, guest) {
    const now = this.guests.get(name) ?? null;
    if (now === (guest ?? null)) return;
    if (now) this.group.remove(now.group);
    if (guest) this.guests.set(name, guest);
    else this.guests.delete(name);
    this.lent = [this.body, this.path, this.field, ...this.guests.values()].filter(Boolean);
    if (!guest) return;
    this.group.add(guest.group);
    if (this.view) guest.fit(this);
  }

  /** How many pixels of the screen one of the picture's units covers at a place of the arm (a Vector3 in its group; its middle where none). */
  pixelsPerUnit(place = null) {
    const { camera, height } = this.view;
    this.tip.copy(this.group.position);
    if (place) this.tip.add(place);
    const distance = Math.max(1e-6, camera.position.distanceTo(this.tip));
    return (this.zoom * focalOf(camera, height)) / distance; // the projection's own: a picture drawn smaller into the room is measured as drawn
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
      if (!this.kinds[item.si].mark || !this.shown[item.si] || item.fade <= 0.001) continue;
      this.size.setScalar(this.markerSize(item.at, item.thick) * (0.6 + 0.4 * item.fade));
      form.mesh.setMatrixAt(k, this.matrix.compose(item.at, this.turn.identity(), this.size));
      moved = true;
    }
    if (moved) form.mesh.instanceMatrix.needsUpdate = true;
  }

  /**
   * A frame's place in the world at the time placed, as the reader's `frame()` gives it: { available, position,
   * orientation }. Where the reader has a typed read (`typedFrames`), the frames the scene places are read at once the first
   * time a placing asks for one (RunView.framesAt with the scene's list, into its own buffers: `readFrames`); a frame's
   * slot is made the first time it is asked for, and its place and turn are views of those buffers, so that nothing is
   * made at a frame. A slot is written anew at each placing: it is read while it is placed, and never kept from one
   * placing to the next. The world's frame is always there; a frame the reader does not list is never placed. A frame not
   * on the scene's list (nor one a listed frame hangs from), and every frame where the reader has no typed read (a
   * stand-in), is asked for alone, once a placing.
   */
  frameOf(id, time, side) {
    if (id === "world") return WORLD;
    if (!this.typedFrames) {
      let slot = this.frameSlots.get(id);
      if (!slot) this.frameSlots.set(id, (slot = { stamp: -1, frame: null }));
      if (slot.stamp !== this.stamp) {
        slot.frame = this.run.frame(id, time, side);
        slot.stamp = this.stamp;
      }
      return slot.frame;
    }
    const found = this.readFrames(time, side);
    let slot = this.frameSlots.get(id);
    if (!slot) {
      const k = this.frameIndex.get(id) ?? -1, { positions, orientations } = this.frameRead;
      // A frame not on the list (nor one a listed frame hangs from) is read alone, once a placing: the read at once leaves it unwritten.
      slot = k < 0 ? UNLISTED : !this.frameWanted.has(id) ? { stamp: -1, frame: null, alone: true } : { stamp: -1, k, available: false, loading: false, position: positions.subarray(3 * k, 3 * k + 3), orientation: orientations.subarray(4 * k, 4 * k + 4) };
      this.frameSlots.set(id, slot);
    }
    if (slot.alone) {
      if (slot.stamp !== this.stamp) (slot.frame = this.run.frame(id, time, side)), (slot.stamp = this.stamp);
      return slot.frame;
    }
    if (slot.k >= 0 && slot.stamp !== this.stamp) {
      slot.available = this.frameRead.valid[slot.k] === 1;
      slot.loading = !slot.available && found.status === "loading";
      slot.stamp = this.stamp;
    }
    return slot;
  }

  /**
   * An entity's place in the reader's life spans, made once a run (RunView.lifeSpans; the view's third speed round): its
   * index there; LIFE_ASK for a member of a population, whose life is its row of the table in force (memberLives), and
   * where the reader gives no spans; LIFE_NONE for an entity the run does not hold.
   */
  lifeIndex(entityId) {
    const run = this.run;
    if (this.spans === undefined) this.spans = typeof run.lifeSpans === "function" ? run.lifeSpans() : null;
    const spans = this.spans;
    if (!spans) return LIFE_ASK;
    const parts = memberParts(entityId);
    if (parts && spans.populations.has(parts[0])) return LIFE_ASK;
    return spans.index.get(entityId) ?? LIFE_NONE;
  }

  /**
   * Whether an entity whose place in the spans is `k` (lifeIndex) is alive at a time, on a side: the comparison the reader's
   * aliveIn makes (within the run's stretch; on the side `before`, the limit from the left), made here with no call; a
   * place LIFE_ASK is a member's (memberLives), or asks run.alive (a reader with neither says alive).
   */
  livesWith(k, entityId, time, side) {
    if (k === LIFE_ASK) return this.memberLives(entityId, time, side);
    if (k < 0) return false;
    const spans = this.spans;
    if (side === "before") return spans.start < time && time <= spans.end && spans.birth[k] < time && time <= spans.death[k];
    return spans.start <= time && time <= spans.end && spans.birth[k] <= time && time < spans.death[k];
  }

  /**
   * Whether a member of a population lives at a time, on a side (the view's third speed round, the reader's further round):
   * its population's spans asked once a population a placing (RunView.memberSpans: the table in force then, one object for
   * as long as it is in force), the member's row of them worked out again only where the spans are another object
   * (memberRow), and the comparison made here (memberAliveIn): what run.alive says, with no call of the run a member a
   * frame. Spans not read yet (undefined) are asked again at the next call, never kept: the member is not drawn meanwhile,
   * as run.alive says. Where the reader has no memberSpans, or the id is no member of a population of the run, run.alive
   * is asked as before (a reader with neither says alive).
   */
  memberLives(entityId, time, side) {
    const run = this.run, parts = typeof run.memberSpans === "function" ? memberParts(entityId) : null;
    if (!parts || !run.populations?.has(parts[0])) return !run.alive || run.alive(entityId, time, side);
    const held = (this.memberSpansOf ??= new Map()), rows = (this.memberRowOf ??= new Map());
    if (this.memberStamp !== this.stamp || this.memberTime !== time || this.memberSide !== side) {
      (this.memberStamp = this.stamp), (this.memberTime = time), (this.memberSide = side);
      held.clear();
    }
    let spans = held.get(parts[0]);
    if (spans === undefined) {
      spans = run.memberSpans(parts[0], time, side);
      if (spans !== undefined) held.set(parts[0], spans);
    }
    let row = rows.get(entityId);
    if (!row || row.spans !== spans) rows.set(entityId, (row = { spans, row: memberRow(spans, entityId) }));
    return memberAliveIn(spans, row.row, time, side);
  }

  /**
   * The frames the scene places at the time placed (and every frame they hang from), read once a placing (RunView.framesAtOnce,
   * framesAt in one pass, where the reader has it, else framesAt; with the list made once: `frameAsk`) into the scene's own buffers, and the reader's answer. Its list of frames is the
   * reader's own (`ids`, the same at every call), read once.
   */
  readFrames(time, side) {
    if (this.framesStamp !== this.stamp) {
      // In one pass where the reader gives it (RunView.framesAtOnce: the same arrays and answer as framesAt, each phase
      // track's stream found once and no entitiesAt; the view's third speed round), else framesAt.
      this.framesFound = this.framesOnce ? this.run.framesAtOnce(time, side, this.frameAsk) : this.run.framesAt(time, side, this.frameAsk);
      this.framesStamp = this.stamp;
      this.frameIndex ??= new Map(this.framesFound.ids.map((id, k) => [id, k]));
    }
    return this.framesFound;
  }

  /**
   * Place every shape at a time, about `origin` (a point of the world, in the run's length unit). Returns the number of
   * shapes that have no state at the time and are not drawn.
   */
  place(time, side = "at", origin = [0, 0, 0]) {
    const run = this.run;
    this.stamp += 1;
    this.ticks.clear();
    let missing = 0, gone = 0;
    // What each shape needs, read once for all its parts: whether it is alive, its frame, its place, and what its kind
    // reads beyond them (a heading, a curve).
    for (let i = 0; i < this.shapes.length; i += 1) {
      const shape = this.shapes[i], kind = this.kinds[i];
      this.shown[i] = 0;
      // A population's shape is no entity's: each of its members is drawn only while it is alive (its drawing reads them).
      // An entity's life is compared here with its span, its place found once; a member's is asked of the reader.
      if (!kind.crowd && this.lifeOf[i] === LIFE_UNKNOWN) this.lifeOf[i] = this.lifeIndex(shape.entity_id);
      this.alive[i] = kind.crowd || this.livesWith(this.lifeOf[i], shape.entity_id, time, side) ? 1 : 0;
      if (!this.alive[i]) {
        gone += 1; // an entity outside its life is not there to draw, whatever its arrays hold
        continue;
      }
      const frame = (this.frameAt[i] = this.frameOf(shape.frame_id, time, side));
      this.anchorAt[i] = kind.crowd ? ORIGIN : shape.position_track_id ? this.placeAt(i, shape, time, side) : (shape.position ?? ORIGIN);
      const ready = kind.read(this, i, time, side);
      if (!(frame.available && this.anchorAt[i] && ready)) {
        missing += 1;
        continue;
      }
      // Where it stands in the picture (for an axial shape, its turn and its axis there too), as its kind says.
      this.shown[i] = kind.locate(this, i, frame, origin) ? 1 : 0;
    }
    if (this.colouring) this.paint(time, side);
    for (const form of this.forms.values()) {
      const { parts, mesh } = form;
      for (let k = 0; k < parts.length; k += 1) mesh.setMatrixAt(k, this.placePart(parts[k], time, side, origin) ? this.matrix : this.hidden);
      mesh.instanceMatrix.needsUpdate = true;
      mesh.boundingSphere = null; // its instances moved: a press is tested against where they are now
    }
    for (let k = 0; k < this.drawings.length; k += 1) this.drawings[k].place(this, origin);
    this.placeSwept(time, side, origin);
    for (const guest of this.lent) guest.place(time, side, origin, this);
    if (this.glassy) for (const guest of this.lent) guest.group.traverse(this.among);
    this.order();
    this.unplaced = missing;
    this.absent = gone; // shapes of entities not alive at the time
    return this.unplaced;
  }

  /**
   * Where shape `i` stands in its frame at the time, by its position track: every entity of the track read at once,
   * typed (RunView.entitiesAt), once for each track at each time, and the shape's own three numbers copied into a
   * buffer of its own; null where its entity has no place then. A reader without that read (a stand-in) is asked for
   * the entity alone.
   */
  placeAt(i, shape, time, side) {
    const run = this.run, id = shape.position_track_id;
    if (!run.entitiesAt) return run.vector(id, time, side, this.asked[i]).value ?? null;
    let held = this.places.get(id);
    if (!held) {
      const track = run.tracks.get(id), slots = new Map((track?.entities ?? []).map((entity, k) => [entity, k]));
      this.places.set(id, (held = { stamp: -1, found: null, slots }));
    }
    if (held.stamp !== this.stamp) {
      held.found = run.entitiesAt(id, time, side);
      held.stamp = this.stamp;
    }
    const { found } = held, k = (this.slotOf[i] ??= held.slots.get(shape.entity_id) ?? -1), out = this.anchors[i];
    if (!found.values || k < 0 || found.valid[k] === 0) return null;
    const at = k * found.width;
    out[0] = found.values[at];
    out[1] = found.values[at + 1];
    out[2] = found.values[at + 2];
    return out;
  }

  /** One instance of a part at the time, written into this.matrix, as its shape's kind places it; false where it is not drawn. */
  placePart(item, time, side, origin) {
    const i = item.si;
    if (!this.shown[i]) return false;
    // A shape whose frame turns too far to be followed is drawn as its swept form, which stands solid in its place.
    if (this.bodyOf[i] && !SweptBody.drawn(this.sharp.get(item.shape.frame_id) ?? 1)) return false;
    return this.kinds[i].placePart(this, item, time, side, origin, this.frameAt[i].orientation);
  }

  /**
   * The swept forms of the parts of turning frames, where a frame turns too far in one drawn frame to be followed: each
   * in the mount's own coordinates, which do not turn, about the axis. A part that is not drawn has none.
   */
  placeSwept(time, side, origin) {
    for (let k = 0; k < this.rings.length; k += 1) this.placeForm(this.rings[k], time, side, origin);
    for (let k = 0; k < this.bodies.length; k += 1) this.placeForm(this.bodies[k], time, side, origin);
    this.swept.update();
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
    if (this.field) this.group.remove(this.field.group); // and a field's
    for (const guest of this.guests.values()) this.group.remove(guest.group); // and the other guests'
    for (const form of this.forms.values()) {
      for (const geometry of form.geometries) geometry?.dispose();
      form.mesh.dispose();
    }
    for (const geometry of this.units.values()) geometry.dispose();
    this.ghost?.material.dispose();
    this.ghost?.dispose();
    for (const material of this.materials.values()) material.dispose();
    for (const drawing of this.drawings) drawing.dispose();
    this.swept?.dispose();
    for (const form of [...this.rings, ...this.bodies]) form.dispose();
  }
}
