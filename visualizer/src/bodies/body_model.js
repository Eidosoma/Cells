// A body model: the viewer's own picture of one kind of body, drawn in a replay in place of the plain shapes its
// package declares, and moved by what the run recorded (docs/spatial_replay_v2/DECISIONS.md, decision 15;
// docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 8).
//
// One parent class, one level of inheritance, and a table of the models there are (registry.js): the next model is a
// class and an entry in that table, and no new branch anywhere else.
//
//   ports     what of a run can drive a model, declared by its class (`static ports`):
//               pose     the body's place and its turn;
//               turning  a number of turning parts, each with a phase and, where it is recorded, a categorical state;
//               places   named places where a recorded quantity can be shown, each of the body or of the turning
//                        parts, each with the display it is shown by (PLACE_DISPLAYS).
//   binding   which entity and which track of a run feed which port (binding.js). A model says in words why a
//             binding does not fit it (`misfit`).
//   building  in the body's own frame, one unit one of the run's length units, to scale; a turning part in its own
//             frame, which the run's recorded phase turns, and its foot on its mount on the body. In layers, shown by
//             the body's size on the screen (`static levels`): far, a silhouette; near, the whole body; closer, where
//             a model has one, a machine at a turning part's foot. A layer is built when it is first shown, never before.
//   drawing   at each frame whoever drives the model writes the ports' state into arrays that are made once (`bodyAt`,
//             `bodyTurn`, `partAt`, `partTurn`, `partShown`) and calls `apply(scale)`: one matrix for the body and one
//             for each turning part, composed in place. Nothing is made at a frame, and the cost is that of the
//             turning parts' number, whatever the layers hold.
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
 *
 * Not built, each an entry to come (docs/spatial_replay_v2/BODY_MODELS.md, "Further displays"): `beads`, a flow drawn
 * as beads that cross at a machine, as the Scope view draws a flux; `level`, a level drawn as how full a compartment is.
 */
export const PLACE_DISPLAYS = Object.freeze({
  tint: Object.freeze({ id: "tint", takes: Object.freeze(["scalar", "category"]), built: true, says: "takes the colour of the value at the time shown" }),
  beads: Object.freeze({ id: "beads", takes: Object.freeze(["rate"]), built: false, says: "a flow drawn as beads that cross there" }),
  level: Object.freeze({ id: "level", takes: Object.freeze(["scalar"]), built: false, says: "a level drawn as how full the compartment is" }),
});

/** A level's size on the screen is judged with this much give, so that a body at the edge of one does not flicker between two. */
const GIVE = 0.1;
/** How much of itself a part shows while another port's place carries a quantity's colour: faint glass, as the view draws a shape the quantity is not recorded for. */
export const FAINT = 0.25;

export class BodyModel {
  /** The id the registry, the page's address and, at the contract's next revision, a package name the model by. */
  static id = null;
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

  /** Why a binding (binding.js) does not fit the model with a preset's sizes, in words that follow "This run cannot be drawn with the model:"; null where it fits. */
  static misfit(binding) {
    return binding?.refused ?? null;
  }

  /** The places of a port ("body" or "turning") whose display is built: where the view may show a quantity of that port. */
  static placesOf(port) {
    return this.ports.places.filter((place) => place.of === port && PLACE_DISPLAYS[place.display]?.built);
  }

  /**
   * `params` are the sizes a preset gave; `binding` what of the run feeds the ports; `dress` what the materials need of
   * the page: { numbers, dark } (the look's shared numbers, core/materials.js, and the theme). The palette comes by `setPalette`.
   */
  constructor({ params, binding, dress = {} }) {
    this.params = params;
    this.binding = binding;
    this.dress = dress;
    this.count = binding.turning.length;
    const n = this.count;
    // The ports' state at the frame to draw, in the picture's coordinates: written by whoever drives the model.
    this.bodyAt = new Float64Array(3);
    this.bodyTurn = new Float64Array([0, 0, 0, 1]);
    this.bodyShown = 0;
    this.partAt = new Float64Array(3 * n);
    this.partTurn = new Float64Array(4 * n);
    this.partShown = new Uint8Array(n);
    // What is drawn: the body in its own frame, each turning part in its own, each part's foot on its mount on the body.
    this.root = new T.Group();
    this.root.visible = false;
    this.body = this.framed(this.root);
    this.parts = Array.from({ length: n }, () => this.framed(this.root));
    this.mounts = binding.turning.map((part) => {
      const mount = new T.Group(), { position, orientation } = part.attachment.mount;
      mount.position.set(position[0], position[1], position[2]);
      mount.quaternion.set(orientation[0], orientation[1], orientation[2], orientation[3]);
      this.body.add(mount);
      return mount;
    });
    // Where each turning part's foot stands in the body's frame, in the run's length unit: the mount the run declares,
    // unless the model moved it (`moveFoot`), which it may only where the run declares that mount an illustration.
    // `shift` is how far it was moved, in the body's frame: exactly zero for every mount the run records.
    this.feet = new Float64Array(3 * n);
    this.shift = new Float64Array(3 * n);
    this.moved = new Uint8Array(n);
    binding.turning.forEach((part, k) => this.feet.set(part.attachment.mount.position, 3 * k));
    this.zones = []; // what its parts wear (src/lenses/cell_dress.js), each coloured by the page's palette
    this.layers = new Map(); // a layer's name -> { built, groups }: the groups it is drawn in
    this.level = null;
    this.palette = null;
    this.dark = Boolean(dress.dark);
    this.carrier = null; // the port whose place carries a quantity's colour now: "body", "turning" or null
    /** What a press on a drawn part of the model chooses: given the bound entity's id, the page's id of it. Set by the view. */
    this.pick = null;
    // The scratch `apply` writes through: made here, once.
    this.at = new T.Vector3();
    this.turn = new T.Quaternion();
    this.size = new T.Vector3();
    this.bodyQ = new T.Quaternion();
    this.move = new T.Vector3();
  }

  /**
   * Put turning part k's foot at a point of the body's frame other than the mount the run declares. Only for a part
   * whose mount the run declares an illustration (`schematic` in its binding): a recorded place is never moved, and
   * this throws for one. The part keeps the turn the reader gives it; only where it stands on the body changes, by a
   * vector that is fixed in the body's frame and turned with the body at each frame (`apply`).
   */
  moveFoot(k, x, y, z) {
    const part = this.binding.turning[k], declared = part.attachment.mount.position;
    if (!part.schematic) throw new Error(`the mount of “${part.entity}” is recorded: its foot is not moved`);
    this.feet[3 * k] = x;
    this.feet[3 * k + 1] = y;
    this.feet[3 * k + 2] = z;
    for (let n = 0; n < 3; n += 1) this.shift[3 * k + n] = this.feet[3 * k + n] - declared[n];
    this.moved[k] = this.shift[3 * k] !== 0 || this.shift[3 * k + 1] !== 0 || this.shift[3 * k + 2] !== 0 ? 1 : 0;
    this.mounts[k].position.set(x, y, z);
  }

  /** A group that is placed by a matrix written at each frame, not by three.js from a position and a turn. */
  framed(parent) {
    const group = new T.Group();
    group.matrixAutoUpdate = false;
    parent.add(group);
    return group;
  }

  // ------------------------------------------------------------ what a kind of body gives (each model's own)

  /** The body's length, in the run's length unit: what its size on the screen is judged by. */
  get span() {
    return 0;
  }

  /** A machine's width at a turning part's foot, in the run's length unit, or null where the model has none to show closer. */
  get machineSpan() {
    return null;
  }

  /** How far the model reaches from the body's origin, in the run's length unit: what the picture is fitted to. */
  get reach() {
    return this.span / 2;
  }

  /** Draw a layer, by the name the model's levels give it. Called once for each, when it is first shown. */
  buildLayer() {}

  /**
   * What turning part k sweeps as its frame turns about the package's axis: { loops, thick }, each loop a closed
   * outline of [distance from the axis, height along it] in the run's length unit, heights measured from the mount
   * along the axis (src/lenses/spatial_forms.js, revolvedForm), and `thick` the part's own radius. Null where the part
   * is the same all the way round its axis.
   */
  sweptOf() {
    return null;
  }

  /** How much of turning part k's own drawing shows: 1 as it is, 0 not drawn (the view then draws what it sweeps in its place). */
  showPart() {}

  /**
   * Colour a place by a value: `colour` a three.js colour (linear); null for a place with no value at the time (the
   * look of no value); undefined for the place's own dress again. `k` is the turning part, for a place of theirs.
   */
  paint() {}

  /**
   * What the model says of itself, for the picture, the legend and the panel: { species, label, form, moved, sizes:
   * [[name, words]], choices: [words], sources: [{ id, short, text, url, doi }], mounts }: whose cell it is, what it
   * is, what of it the run records, each size with where it comes from, each choice of the picture that no source
   * settles, the sources of its sizes, and, in a line, that the run's mounts are schematic and where the model put
   * the feet (null where every mount is recorded).
   */
  says() {
    return { species: "", label: this.constructor.label, form: "", moved: "", sizes: [], choices: [], sources: [], mounts: null };
  }

  /**
   * What turning part k's panel says of where its foot stands, where the model placed it itself (`moveFoot`: the run
   * declares the part's mount an illustration); null for a part that stands on the mount the run records.
   */
  footSays() {
    return null;
  }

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

  /** The group a layer draws in under `parent` (the body, a turning part, a mount): made once, shown with its layer. */
  layer(name, parent) {
    const group = new T.Group();
    parent.add(group);
    if (!this.layers.has(name)) this.layers.set(name, { built: false, groups: [] });
    const layer = this.layers.get(name);
    layer.groups.push(group);
    group.visible = this.level !== null && this.constructor.levels[this.level].layers.includes(name);
    return group;
  }

  /** The level that fits the screen: `pixels` is how many pixels one of the run's length units covers at the body. */
  levelFor(pixels) {
    const levels = this.constructor.levels;
    let found = 0;
    for (let k = 1; k < levels.length; k += 1) {
      const from = levels[k].from ?? {}, span = from.machine !== undefined ? this.machineSpan : this.span, least = from.machine ?? from.body;
      if (span === null || least === undefined) continue;
      // The level shown keeps its place until the size is clearly another's.
      const held = this.level !== null && this.level >= k;
      if (span * pixels >= least * (held ? 1 - GIVE : 1 + GIVE)) found = k;
    }
    return found;
  }

  /** Whether every layer of a level (its number among `levels`) is built. */
  has(level) {
    return this.constructor.levels[level].layers.every((name) => this.layers.get(name)?.built);
  }

  /** Build the layers of a level that are not built yet, without showing it: for whoever builds a level ahead of the frame that shows it. */
  build(level) {
    for (const name of this.constructor.levels[level].layers) {
      if (!this.layers.has(name)) this.layers.set(name, { built: false, groups: [] });
      const layer = this.layers.get(name);
      if (layer.built) continue;
      layer.built = true;
      this.buildLayer(name);
    }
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
   * Place the body and every turning part from the ports' state: `scale` is the picture's units for one of the run's
   * length units. A part whose state is not there (`partShown`) is not drawn. A part whose foot the model moved
   * (`moveFoot`) stands that much from where the reader puts its frame, the move turned with the body; its own turn is
   * the reader's. Nothing is made here.
   */
  apply(scale) {
    const { at, turn, size, bodyAt, bodyTurn, partAt, partTurn, partShown, moved, shift, move, bodyQ } = this;
    this.root.visible = this.bodyShown === 1;
    if (!this.root.visible) return;
    size.setScalar(scale);
    bodyQ.set(bodyTurn[0], bodyTurn[1], bodyTurn[2], bodyTurn[3]);
    this.body.matrix.compose(at.set(bodyAt[0], bodyAt[1], bodyAt[2]), bodyQ, size);
    this.body.matrixWorldNeedsUpdate = true;
    for (let k = 0; k < this.count; k += 1) {
      const part = this.parts[k];
      part.visible = partShown[k] === 1;
      if (!part.visible) continue;
      at.set(partAt[3 * k], partAt[3 * k + 1], partAt[3 * k + 2]);
      if (moved[k]) at.add(move.set(shift[3 * k], shift[3 * k + 1], shift[3 * k + 2]).applyQuaternion(bodyQ).multiplyScalar(scale));
      part.matrix.compose(at, turn.set(partTurn[4 * k], partTurn[4 * k + 1], partTurn[4 * k + 2], partTurn[4 * k + 3]), size);
      part.matrixWorldNeedsUpdate = true;
    }
  }

  dispose() {
    this.root.removeFromParent();
    const materials = new Set();
    this.root.traverse((object) => {
      object.geometry?.dispose();
      for (const material of [].concat(object.material ?? [])) materials.add(material);
    });
    for (const zone of this.zones) {
      for (const part of zone.parts) for (const material of part.materials) materials.add(material);
      for (const material of zone.neutrals) materials.add(material);
    }
    for (const material of materials) material.dispose();
  }
}
