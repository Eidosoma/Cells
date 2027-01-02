// The Cell view above Standard (src/core/quality.js; docs/FLUX_AND_LOOK.md, "Quality levels"): the picture's finer
// pixels and contact shade, which every view with a table gets, and the cell in another dress. At High that is light from
// one side with soft shadows inside the cell, wet surfaces and a deeper ground; at Film the cell's inside is a clear gel
// as well (cell_gel.js). `CellFinery` puts it on and takes it off whole.
//
// It is laid over the cell as it is built: the same parts at the same places and sizes, in the colours the legend names
// them by, with other surfaces and other light. Nothing here takes a number from the streams of chance that place things,
// and at Standard none of it runs. The light, the shadows and the gel are the picture's and stand for nothing; the words
// beside the look's switch say so (`lookChrome`, cell.js).
//
// It is worn only while every colour in the picture says the kind of part and nothing else (`quiet`): not with "Colour:
// Status", not while any flux shows, nor while a saved run plays on the strip, nor in a machine's closer view. There the
// level keeps its pixels and its contact shade, on the pale ground of a liquid.

import * as THREE from "../three.js";
import { WATER } from "../core/liquid.js";
import { keepSun } from "../core/shadow.js";
import { CURVES } from "../core/stage.js";
import { KeyShade, KEY_SHADE_HEAD, lightsWithKeyShade } from "../core/key_shade.js";
import { asIf, shadersOf, together } from "../core/making.js";
import { evenNoise } from "../core/materials.js";
import { wornOver, readThrough, FADING } from "../core/worn.js";
import { finer, finerTimes, rounder } from "../core/finer.js";
import { makeWetStudio } from "../core/environment.js";
import { Gel, mattInside } from "./cell_gel.js";
import { CUT } from "./cell_layout.js";

/**
 * What the view has at each level above Standard, over its look (LOOK, cell.js):
 *   look     what the cell wears while its colours say the kind of part (`CellFinery`):
 *            light     per theme, how much falls from the sky, from the key light (`sun`), from the weak light behind (`back`), and
 *                      from the studio the surfaces mirror (`studio`);
 *            shadow    the key light's shadows (core/key_shade.js): how much of it one takes, how wide its edge is as a share of the cell,
 *                      of how many lamps the light is made and how far each stands from their middle, and the side of each one's picture;
 *            shade, reach  how dark contact shade is, and how much farther it reaches than at Standard;
 *            exposure  how much light filmic light lets in;
 *            ground    the ground behind the picture (page.css, --ground-deep): it gives way as the cell does, on the way out to its tissue;
 *            finer     the most triangles one mesh may be drawn with when its round shapes are made smoother (core/finer.js), and `beads`
 *                      one that draws the heads of the membrane's lipids, among which the close-up stands; `round`, the
 *                      most segments round one that is a unit of the cell's frame in radius (a smaller one has fewer, by the square root of its
 *                      size: as far from round on the screen); and `joined`, the most triangles of a part that is several shapes joined into one;
 *            gel       the clear gel of the cell's inside: how much a unit of the cell's frame hides (`thick`), how fast light dies with depth
 *                      under the cut (`fall`), how much of its own hue a part keeps in it (`hold`);
 *            heads, wall   how far a membrane shows the heads of its lipids, and how much of itself its outer face keeps, seen straight on:
 *                      the less, the better the colour of what lies behind it is told;
 *            through, soak   how much light comes through what is thin, and soaks a little way past the edge of its lit side;
 *   ground, back   where the look is off: the ground behind the picture, and what is left of the light from behind and below.
 * The address's `liquid=off` takes the feeling of a liquid from both: the gel and the grounds. The light stays.
 */
const LIT = {
  light: { light: { sky: 0.42, sun: 3.4, back: 0.55, studio: 0.5 }, dark: { sky: 0.24, sun: 3.2, back: 0.8, studio: 0.42 } },
  shadow: { strength: 0.85, soft: 0.004, lamps: 7, apart: 0.09, map: 1024 },
  shade: 0.85, reach: 1.5, exposure: 1.12, ground: "deep", finer: 120_000, beads: 380_000, round: 56, joined: 60_000,
};
const GEL = {
  ...LIT,
  light: { light: { sky: 0.4, sun: 3.9, back: 0.6, studio: 0.5 }, dark: { sky: 0.22, sun: 3.6, back: 0.9, studio: 0.42 } },
  shade: 0.6, gel: { thick: 0.075, fall: 0.2, hold: 0.8 }, heads: 0.12, wall: 0.4, through: 1.1, soak: 0.12,
};
export const CELL_LEVELS = { high: { look: LIT, ground: WATER.ground, back: 0.8 }, film: { look: GEL, ground: WATER.ground, back: 0.8 } };

/** The key light: from the left, above, and a little behind the cell as its stop sees it, so that shadows fall toward the eye. */
export const KEY = new THREE.Vector3(-0.95, 1.0, 0.02).normalize(), KEY_COLOUR = 0xfff6ea;
/** The weak light from behind and the right, which sets off the edges the key light leaves dark. */
const BEHIND = [80, 18, -60];
const COPY = new THREE.Matrix4();
/** three.js's last step without its rule that a surface solid when its shader was made is solid for good. */
const ANY_OPACITY = THREE.ShaderChunk.opaque_fragment.replace("#ifdef OPAQUE", "#if 0");

/** What each kind of surface is like. The picture's choice, for the eye alone: no source is read for a gloss, and none is claimed. A wet coat costs a second look at the lamps and the studio, so only what is large and shines has one. */
export const WEAR = {
  wall: { roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.12 },
  bead: { roughness: 0.38, clearcoat: 0.9, clearcoatRoughness: 0.12 },
  membrane: { roughness: 0.42, clearcoat: 0.8, clearcoatRoughness: 0.14 },
  inside: { roughness: 0.62 },
  thread: { roughness: 0.5, clearcoat: 0.45, clearcoatRoughness: 0.25 },
  protein: { roughness: 0.52 },
};

/** Which of WEAR a part's mesh wears: by the hue the legend gives it, and within a hue by what its builder made of it (many small bodies, or a darker inside). */
function wearOf(object, material) {
  const { hue, shade = 0, look } = material.userData;
  if (look?.shimmer) return "wall";
  if (hue === "bioMembrane") return "bead";
  if (["bioProtein", "bioPump", "bioMachine"].includes(hue)) return "protein";
  if (hue === "bioNucleus" && shade === 0 && !object.isInstancedMesh && material.side === THREE.FrontSide) return "thread";
  if (shade <= -0.4 || object.isInstancedMesh) return "inside";
  return hue ? "membrane" : "protein";
}

/** The zones of the cell itself (cell.js, build): the look dresses these alone. */
const DRESSED = ["cell", "studs", "molecules"];

/** Whether every colour in the picture says the kind of part and nothing else; `by`: what the colours are about to show, where that is not what they show now. */
export const quiet = (lens, by = lens.colourBy) => by === "biology" && !lens.flux.flowing && !lens.machine?.open && !lens.stagePlayer?.playing;

const NONE = new Map();
/** What two looks must have alike to share their smoother shapes, and to share the key light's pictures. */
const SHAPES = ["finer", "beads", "round", "joined"], SHADOWS = ["shadow"];

/**
 * The cell's dress above Standard: put on, kept on what is built anew, and taken off whole. Nothing of it runs at Standard, but for what is made
 * there beforehand for the level about to be taken (`making`).
 */
export class CellFinery {
  constructor(lens) {
    this.lens = lens;
    this.kit = null; // what is worn (`kitFor`), or null
    this.kits = new Map(); // a level's look, and all that was made for it: kept for as long as the view is drawn above Standard, or is about to be
    this.had = new Map(); // a mesh, and what it is without the look: its surface and its geometry
    this.spent = []; // what is let go once the next picture stands: its shaders are then shared by what was built in its place
    this.place = () => this.follow();
  }

  /** The look worn (a level's `look`), or null; and what of it others ask for: a plain surface and the one over it, the gel, the light's shadows, what casts them, the cell's zone and its wall. */
  get row() {
    return this.kit?.row ?? null;
  }
  get worn() {
    return this.kit?.worn ?? NONE;
  }
  get gel() {
    return this.kit?.gel ?? null;
  }
  get shade() {
    return this.kit?.shade ?? null;
  }
  get casting() {
    return this.kit?.shade.casting ?? null;
  }
  get zone() {
    return this.kit?.zone ?? null;
  }
  get wall() {
    return this.kit?.wall ?? null;
  }

  /** What the level the view is drawn at has over its look, or null. */
  get level() {
    return CELL_LEVELS[this.lens.stage.level] ?? null;
  }

  /** Whether the address leaves the feeling of a liquid out. */
  get dry() {
    return this.lens.stage.liquidAsked === "off";
  }

  /** The look the level has, where the colours let it be worn, else null. */
  get wanted() {
    return this.lens.active && quiet(this.lens) ? (this.level?.look ?? null) : null;
  }

  /** Whether the look is not as the level and the colours now ask. */
  get due() {
    return this.lens.active && this.wanted !== this.row;
  }

  /** What is made for a look: its surfaces and its gel, and what it shares with another look of the same numbers. */
  kitFor(row) {
    if (!this.kits.has(row)) {
      const { stage } = this.lens, kin = (names) => [...this.kits.values()].find((kit) => names.every((name) => kit.row[name] === row[name]));
      this.kits.set(row, {
        row,
        worn: new Map(), // a plain surface and the one over it
        smooth: kin(SHAPES)?.smooth ?? new Map(), // a geometry and the smoother one of it (null where none can be)
        shade: kin(SHADOWS)?.shade ?? new KeyShade(stage.renderer, row.shadow),
        gel: row.gel && !this.dry && Gel.possible(stage.renderer) ? new Gel(stage) : null,
        wet: makeWetStudio(stage.renderer), // what its surfaces mirror
        mode: null, zone: null, wall: null, // the size mode it is fitted to, with the cell's zone and wall there
      });
    }
    return this.kits.get(row);
  }

  /** Put on or taken off as the level and the colours have it, and put on what was built since. */
  dress() {
    const { lens } = this, { stage } = lens, row = this.wanted;
    if (row !== this.row) this.off();
    if (![stage.level, stage.waiting].some((level) => CELL_LEVELS[level])) this.letGo(); // at Standard, with no other level on its way
    if (row && !this.kit) {
      this.kit = this.kitFor(row);
      this.giveBack = keepSun(stage.sun);
      this.behind = lens.fill.position.clone();
      stage.beforeDraw.add(this.place);
    }
    if (row) {
      this.wear();
      this.stand();
      this.casts();
    }
    this.ground();
  }

  /** Taken off: the plain surfaces, the shapes and the light as they were. What was made is kept, so that putting it on again asks for nothing anew. */
  off() {
    if (!this.kit) return;
    const { lens } = this, { stage } = lens;
    this.undress();
    this.gel?.show(false);
    this.kit = null;
    stage.beforeDraw.delete(this.place);
    this.giveBack();
    stage.sun.color.set(0xffffff);
    lens.fill.position.copy(this.behind);
  }

  /** All that was made, let go. */
  letGo() {
    for (const { worn, smooth, shade, gel } of this.kits.values()) {
      for (const made of [...worn.values(), ...smooth.values()]) made?.dispose();
      gel?.empty();
      shade.dispose();
    }
    this.kits.clear();
  }

  /**
   * The view is left: taken off, and kept for the way back, which then asks for nothing anew. Only the pictures go that are as large as the window or the
   * light's own, and are drawn again in a moment. The lens lets go of the rest once the page is not to be drawn above Standard any more (`undress`, cell.js).
   */
  leave() {
    this.off();
    for (const { shade, gel } of this.kits.values()) shade.drop(), gel?.drop();
    this.sweep();
    this.lens.stage.setGround?.(null);
  }

  /** The view is closed. */
  strip() {
    this.leave();
    this.letGo();
  }

  /** All that the lens drew is about to be taken down (a species, a cell type or a stage changed): what was made of it goes once the next picture stands. */
  clear() {
    this.undress();
    for (const kit of this.kits.values()) {
      const { worn, smooth, shade, gel } = kit;
      this.spent.push(...[...worn.values(), ...smooth.values()].filter(Boolean));
      worn.clear();
      smooth.clear();
      gel?.empty();
      shade.cast([]);
      Object.assign(shade, { mode: null, casting: null });
      Object.assign(kit, { mode: null, zone: null, wall: null });
    }
    if (!this.kit) this.sweep();
  }

  sweep() {
    for (const made of this.spent) made.dispose();
    this.spent = [];
  }

  /** The cell's own zones, in both size modes: of a size still being drawn, none (cell_sizes.js). */
  get zones() {
    const { zones, unmade } = this.lens;
    return zones.filter((zone) => DRESSED.includes(zone.name) && !unmade?.zones.includes(zone));
  }

  /**
   * How much more ink the lines of the cell's sheet take. A line is one of the picture's
   * own pixels wide, and above Standard those are finer: with as much more ink as it is thinner, it reads as it does there. (An outline's lines are as broad at every level: outline_parts.js.)
   */
  inkOf(zone) {
    return zone.name !== "tissue" ? 1 : (this.lens.stage.finerBy ?? 1);
  }

  /** The surface an object has without the look, whatever it wears now, where the colours show `by`: a planned part has another for its status (cell_dress.js). */
  plainOf(object, by = "biology") {
    const plain = this.had.get(object)?.material ?? object.material, { twin, twinOf } = plain?.userData ?? {};
    return by === "status" ? (twin ?? plain) : (twinOf ?? plain);
  }

  /** What of the cell a look dresses, each with its plain surface and shape: its lit parts, and in a gel its dots, lines and plain surfaces too. */
  *things({ gel = null } = {}, zones = this.zones) {
    const { lens } = this, bodies = new Set([...this.kits.values()].map((kit) => kit.gel?.body).filter(Boolean));
    for (const zone of zones) {
      const own = new Set(zone.parts.flatMap((part) => part.materials)), stops = lens.stops?.[zone.mode] ?? [], tall = (id) => stops.find((stop) => stop.id === id)?.size[1] ?? 1, found = [];
      // The close-up is looked at from so much nearer than the cell, and its shapes are as much larger on the screen.
      const near = zone.name === "molecules" ? tall("cell") / tall("molecule") : 1;
      zone.root.traverse((object) => {
        const plain = this.plainOf(object);
        if (!plain || Array.isArray(plain) || object.isSprite || bodies.has(object.parent) || plain.isShaderMaterial || (plain.visible === false && !plain.isPointsMaterial) || plain.wireframe) return;
        const lit = object.isMesh && plain.isMeshStandardMaterial;
        if (lit || gel) found.push({ object, plain, geometry: this.had.get(object)?.geometry ?? object.geometry, zone, near, lit, own: own.has(plain) });
      });
      yield* found;
    }
  }

  /** The richer surface of one of the things, made where it is not there yet. */
  surfaceOf(kit, { object, plain, lit, own }) {
    if (!kit.worn.has(plain)) kit.worn.set(plain, lit ? this.surface(kit, plain, own ? wearOf(object, plain) : "protein") : this.seen(kit, plain));
    return kit.worn.get(plain);
  }

  /** And its smoother shape: its own, where none smoother is to be had. */
  shapeOf({ row, smooth }, { object, plain, geometry, near, lit }) {
    if (!lit) return geometry;
    if (!smooth.has(geometry)) smooth.set(geometry, this.smoother(object, geometry, wearOf(object, plain) === "bead" ? { ...row, finer: row.beads } : row, near));
    return smooth.get(geometry) ?? geometry;
  }

  /** Every surface of the cell in a richer one over it, and its round shapes smoother. */
  wear() {
    for (const thing of this.things(this.kit)) {
      const { object, plain, geometry } = thing;
      if (this.had.has(object)) continue;
      this.had.set(object, { material: plain, geometry });
      object.material = this.surfaceOf(this.kit, thing);
      object.geometry = this.shapeOf(this.kit, thing);
    }
  }

  /** The surfaces and shapes that `zones`, drawn since the look was put on, are to wear, made in pieces: `wear` then has nothing more to make. */
  *prepare(zones = this.zones) {
    const { kit } = this;
    for (const thing of kit ? this.things(kit, zones) : []) {
      this.surfaceOf(kit, thing);
      yield;
      this.shapeOf(kit, thing);
      yield;
      if (kit !== this.kit) return yield* this.prepare(zones); // another look has been put on meanwhile
    }
  }

  /** The plain surfaces and shapes back on all that wears another. */
  undress() {
    for (const [object, { material, geometry }] of this.had) {
      if (object.material === this.worn.get(material)) object.material = material;
      object.geometry = geometry;
    }
    this.had.clear();
  }

  /**
   * What the picture at `level` needs, in the colours asked for last, made beforehand in small pieces (core/making.js; core/stage.js calls for
   * them): the look's surfaces and shapes, its light's pictures and its gel, and the shaders of all that shows now. What is there already is not made
   * again, so that a list left in the middle is begun anew for next to nothing. Nothing of it is shown: that is `dress`.
   */
  *making(level) {
    const { lens } = this, { stage } = lens, { renderer, scene, camera } = stage, by = lens.colourAsked ?? lens.colourBy;
    const row = lens.active && quiet(lens, by) ? (CELL_LEVELS[level]?.look ?? null) : null, how = { scene, camera, toneMapping: CURVES[stage.look.on("filmic") && by === "biology" ? "filmic" : "plain"] };
    const bodies = new Set([...this.kits.values()].map((kit) => kit.gel?.body).filter(Boolean)), shown = [];
    lens.root.traverseVisible((object) => object.material && !Array.isArray(object.material) && !bodies.has(object.parent) && shown.push(object));
    const things = new Map(), dressed = new Map();
    if (row) yield void makeWetStudio(renderer);
    const kit = row && this.kitFor(row);
    if (kit) {
      for (const thing of this.things(kit)) {
        things.set(thing.object, thing);
        dressed.set(thing.object, this.surfaceOf(kit, thing));
        yield;
      }
    }
    const shaders = shadersOf(renderer, shown.map((object) => asIf(object, dressed.get(object) ?? this.plainOf(object, by))), how);
    if (!kit) return yield* shaders;
    yield* together(this.shapes(kit, things.values()), shaders);
    this.fit(kit);
    if (!kit.wall) return;
    this.cast(kit);
    yield;
    yield* kit.shade.making();
    if (kit.gel) yield* kit.gel.making();
  }

  *shapes(kit, things) {
    for (const thing of things) {
      if (!thing.lit || kit.smooth.has(thing.geometry)) continue;
      this.shapeOf(kit, thing);
      yield;
    }
  }

  /** A round shape drawn with more faces, as many as its size (seen from `near` times nearer) asks for and the level lets one mesh have; and one that is several joined, rounder. */
  smoother(object, geometry, { finer: most, round, joined }, near = 1) {
    if (geometry.userData.finer) return geometry.userData.finer(); // its builder's own finer shape (parts/proteins.js)
    if (object.matrixAutoUpdate) object.updateMatrix(); // not drawn yet, it has the size of its shape
    const { isInstancedMesh: many } = object, own = object.matrix.getMaxScaleOnAxis() * (many && object.count ? (object.getMatrixAt(0, COPY), COPY.getMaxScaleOnAxis()) : 1);
    if (!geometry.boundingSphere) geometry.computeBoundingSphere();
    const times = finerTimes(geometry, many ? object.count : 1, most, round * Math.sqrt(geometry.boundingSphere.radius * own * near));
    // One that its builder turned or squeezed is not made again but rounded as it is; of many copies, only where they are few and large enough to be seen.
    return (times ? finer(geometry, times) : null) ?? (many && !times ? null : rounder(geometry, many ? most / object.count : joined));
  }

  /** A lit part's richer surface: its fade, its colour and its shader's own additions are the plain one's. */
  surface({ shade, gel, wet }, plain, kind) {
    const wall = kind === "wall", rich = readThrough(wornOver(plain, WEAR[kind]), plain);
    rich.emissive = plain.emissive;
    rich.envMap = wet;
    // A solid part that steps back while another is chosen is drawn by the shader it has: none is made anew for it, for which the picture would stand still.
    if (plain.userData.base > 0.9) rich.forceSinglePass = true;
    Object.assign(rich.defines, shade.defines);
    // A thin thread takes no contact shade: at a few pixels wide it is only scratched by it.
    if (kind === "thread") rich.userData = Object.assign(Object.create(plain.userData), { noContact: true });
    return this.shaded(rich, plain, `${gel ? "gel" : "lit"}-${wall ? "wall" : "part"}`, (shader) => {
      Object.assign(shader.uniforms, shade.uniforms);
      if (wall) mattInside(shader);
      gel?.part(shader, wall);
      shader.fragmentShader = shader.fragmentShader
        .replace("#include <common>", `#include <common>\n${KEY_SHADE_HEAD}`)
        .replace("#include <opaque_fragment>", ANY_OPACITY)
        .replace("#include <lights_fragment_begin>", `float keyShade = dot(normal, directionalLights[0].direction) > 0.0 ? keyLit(-vViewPosition, nonPerturbedNormal) : 1.0;\n${lightsWithKeyShade()}`);
    });
  }

  /** Dots, lines and plain surfaces, which take no light: the same again, seen through the gel. */
  seen({ gel }, plain) {
    const made = readThrough(new plain.constructor().copy(Object.assign(Object.create(plain), { userData: {} })), plain, [...FADING, "size", "alphaTest"]);
    made.color = plain.color;
    made.userData = plain.userData;
    return this.shaded(made, plain, "gel", (shader) => gel.through(shader));
  }

  /** `made` with the plain surface's own additions to its shader, and `more` after them. */
  shaded(made, plain, key, more) {
    made.onBeforeCompile = (shader, renderer) => {
      plain.onBeforeCompile.call(plain, shader, renderer);
      evenNoise(shader);
      more(shader);
    };
    const own = plain.customProgramCacheKey.call(plain);
    made.customProgramCacheKey = () => `${own}|${key}`;
    return made;
  }

  /** The cell as its size mode has it: the gel in it, and the light's shadows fitted to it. */
  stand() {
    this.fit(this.kit);
    this.gel?.show();
  }

  /** Fits what was made for a look to the cell of the size mode shown: the gel to its wall, the room of the light's pictures to the whole. */
  fit(kit) {
    const { lens } = this, { u, sizeMode } = lens, { row, gel, shade } = kit;
    if (kit.mode !== sizeMode) {
      const zone = lens.zones.find((one) => one.name === "cell" && lens.shows(one)), wall = [...this.things()].find((thing) => thing.zone === zone && thing.plain.userData.look?.shimmer);
      Object.assign(kit, { mode: wall ? sizeMode : null, zone, wall: wall ? asIf(wall.object, wall.plain, this.shapeOf(kit, wall)) : null });
      if (wall) gel?.fill(kit.wall, { zone, frame: lens.cells[sizeMode].frame, unit: u, row });
      else gel?.empty();
    }
    if (!kit.wall || shade.mode === sizeMode) return;
    const { geometry } = kit.wall;
    geometry.boundingBox ?? geometry.computeBoundingBox();
    const room = geometry.boundingBox.clone();
    room.max.y = CUT + 3.4; // what stands on the cut
    room.min.multiplyScalar(u), room.max.multiplyScalar(u);
    shade.fit(room, KEY);
    Object.assign(shade, { mode: sizeMode, casting: null });
  }

  /**
   * What throws a shadow in the cell: its solid parts, as they stand. Not a crowd that jostles (it is drawn off its place), nor
   * what the picture moves, nor scenery, nor what is seen through; a part that steps back while another is chosen throws
   * none either. The shadows are drawn again only when that list has changed.
   */
  casts() {
    if (this.zone) this.cast(this.kit);
  }

  cast({ zone, shade, smooth }) {
    const { lens } = this, cell = lens.cells[lens.sizeMode], moving = new Set([...cell.streams.flatMap((stream) => stream.drops), ...cell.signals]);
    const solid = new Set(zone.parts.filter((part) => !part.dim).flatMap((part) => part.materials.filter((plain) => plain.isMeshStandardMaterial && plain.userData.solidDepth && plain.userData.base > 0.9 && !plain.userData.jostle)));
    const list = [];
    zone.root.traverse((object) => object.isMesh && object.visible && !moving.has(object) && solid.has(this.plainOf(object)) && !lens.living?.walks(this.plainOf(object)) && list.push(object));
    if (shade.casting?.length === list.length && shade.casting.every((object, index) => object === list[index])) return;
    shade.casting = list;
    zone.root.updateMatrixWorld(true);
    shade.cast(list.map((object) => {
      const geometry = this.had.get(object)?.geometry ?? object.geometry;
      return asIf(object, this.plainOf(object), smooth.get(geometry) ?? geometry);
    }));
  }

  /** The look's own light, over the one the view set (`light`, cell.js); and with the look off, what the level leaves of the light from behind. */
  light() {
    const { lens, row } = this, { stage } = lens;
    if (!row) {
      if (this.level && !this.dry) lens.fill.intensity *= this.level.back;
      return;
    }
    const { palette, sun } = stage, own = row.light[palette.dark ? "dark" : "light"];
    stage.sky.intensity = own.sky;
    stage.scene.environmentIntensity = own.studio;
    lens.fill.position.set(...BEHIND);
    lens.fill.intensity = own.back;
    sun.intensity = own.sun;
    sun.color.set(KEY_COLOUR);
    sun.position.copy(KEY).multiplyScalar(100);
    sun.target.position.set(0, 0, 0);
    for (const made of this.worn.values()) if (made.isMeshPhysicalMaterial) made.envMapIntensity = own.studio;
    if (this.gel?.sides) this.gel.tint(palette, row);
  }

  /**
   * The ground behind the picture. The look's own is deep under the cell and its sheet, and all the way out under the figures of its organ and its body
   * (body_stops.js); under their outlines it is the pale one of a liquid, on which thin lines are read, as it is where the look is off. At Standard a
   * figure has a ground a little darker than the page's, so that what is thin and clear of it stands out.
   */
  ground() {
    const { row, lens, level } = this, { rig } = lens.stage, out = lens.bodies?.depth() ?? 0, name = (!this.dry && (row ?? level)?.ground) || null;
    // One stage giving way to another is one journey: its ground is that of the place it goes to, whatever lies on the way.
    const distance = lens.change && rig.flight ? rig.flight.to.distance : rig.distance, near = [this.zone, lens.zones.find((zone) => zone.name === "tissue")];
    // At the best level a figure stands in a pool of light, and the ground round it is darker still (body_finish.js).
    const darker = name && out > 0 && lens.bodies.finish?.ground;
    if (darker) lens.stage.setGround?.(darker, out);
    else if (name) lens.stage.setGround?.(name, row && this.zone ? Math.min(1, near.reduce((sum, zone) => sum + (zone ? lens.reachOf(zone, distance) : 0), out)) : 1);
    else lens.stage.setGround?.(out > 0 ? "figure" : null, out || 1);
  }

  /** Before each picture. */
  follow() {
    const { camera } = this.lens.stage;
    if (!this.wall) return;
    this.shade.follow(camera);
    this.gel?.follow();
    if (this.spent.length) this.lens.stage.afterRender.add((this.swept ??= () => (this.lens.stage.afterRender.delete(this.swept), this.sweep())));
  }
}
