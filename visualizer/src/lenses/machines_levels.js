// The Machines view above Standard (src/core/quality.js; docs/FLUX_AND_LOOK.md, "Quality levels"): light from one side,
// soft shadows, contact shade that follows the camera, and richer surfaces for the shelf's organelles.
//
// It is laid over the bench and the shelf as they are built: the same things at the same places and sizes in the same
// colours, with other surfaces and other light, and taken off again whole. Nothing here takes a number from the streams
// of chance that place things, and at Standard none of it runs.
//
// The light, the shadows and the gloss are the picture's and stand for nothing; the legend says so while they show.

import * as THREE from "../three.js";
import { GRADES } from "../core/quality.js";
import { fitShadow, keepSun } from "../core/shadow.js";
import { finer, finerTimes, recoloured, rounder } from "../core/finer.js";
import { uneven, letGo } from "../core/uneven.js";
import { Liquid, WATER, liquidOf } from "../core/liquid.js";

/**
 * What the view has at each level above Standard, over its look (MACHINES_LOOK, machines.js):
 *   reachOnScreen  how far contact shade reaches, as a share of how much farther the camera stands than at the bench's
 *                  stop: at the bench it reaches what it does at Standard, so that a tray's colour is as it was; at the
 *                  shelf's stop, where 5 nm is a quarter of a pixel, it reaches as far as the foot of a thing is seen to stand;
 *   shade          how dark contact shade is where it reaches that far (at the bench's stop it is as dark as at Standard);
 *   light          per theme, what is left of the light from the sky, how much of the sun falls from the left (`side`), and a
 *                  weak level light from behind (`back`), which meets no surface that faces up or faces the visitor;
 *   shadow         how much of the sun a shadow takes away (never more than half: a shadow falls on the trays, whose colours
 *                  are the legend's), how wide its edge is on each side, as a share of the picture held, and of how many lamps
 *                  the sun is made (`lamps`), `apart` from its middle: more than one, and a shadow is sharp at the foot of a thing
 *                  and wider the farther it falls, as under a large lamp;
 *   room           per theme, the colour of the planks and the bench's floor, and how much of the studio's light they take: they
 *                  stand for nothing, and are a tone darker than at Standard so that things and their shadows stand out on them;
 *   reflect        how strongly an organelle's surface mirrors its studio (`makeWetStudio`, core/environment.js), against the trays theirs;
 *   surfaces       what each kind of surface is like (SURFACES, or what the level adds to it);
 *   uneven         how far from even an organelle's surface is: waves, each a length and a slope (core/uneven.js);
 *   finer          the most triangles one mesh may be drawn with when its round shapes are made smoother (core/finer.js), and
 *                  `round`, the most segments round it; `joined`, the most triangles of an organelle that is several parts joined into one;
 *   fineShapes     whether a machine drawn at Shape takes its finer copy, where the page has one (machine_shape.js, fineShape);
 *   whole          whether the shelf's models keep every face their builders made (Standard thins some species' shelves);
 *   ground         the ground behind the picture where the address names none (page.css, --ground-*);
 *   liquid         the feeling of being in a liquid (core/liquid.js), off unless the address puts it on (`liquid=on`): how far
 *                  toward its tint the farthest organelle goes, and where the haze begins, as a share of the way to what the
 *                  camera looks at. The organelles alone take it: a tray's colour is the legend's, and a machine's is its parts';
 *   ceiling        the most a frame may draw, as `cost` counts it (tests/quality.test.mjs holds it to the level's budget).
 */
const ROOM = { light: "#9fabb7", dark: "#33475a", studio: 0.2 };
export const MACHINES_LEVELS = {
  high: {
    reachOnScreen: 0.025,
    shade: 0.8,
    light: { light: { sky: 0.3, side: 2.2, back: 0.5 }, dark: { sky: 0.2, side: 2.2, back: 0.7 } },
    shadow: { strength: 0.5, soft: 0.003, lamps: 1, apart: 0 },
    room: ROOM,
    reflect: 0.95,
    uneven: { membrane: [[0.5, 0.05], [0.22, 0.05]], inside: [[0.45, 0.05]] },
    finer: 160_000,
    round: 128,
    joined: 20_000,
    fineShapes: true,
    whole: true,
    ground: "slate",
    liquid: { on: false, most: 0.2, from: 0.95, ...WATER },
    ceiling: { draws: 96, triangles: 500_000 },
  },
  // What today's three.js can do with a strong card and no pass of our own: a sun of several lamps, more pixels and more
  // contact samples (core/quality.js, GRADES), the smoothest shapes, and a finer unevenness that only they can hold.
  film: {
    reachOnScreen: 0.025,
    shade: 0.85,
    light: { light: { sky: 0.25, side: 2.4, back: 1.1 }, dark: { sky: 0.15, side: 2.4, back: 1.5 } },
    shadow: { strength: 0.5, soft: 0.005, lamps: 8, apart: 0.075 },
    room: ROOM,
    reflect: 1.3,
    uneven: { membrane: [[0.5, 0.06], [0.22, 0.07], [0.09, 0.07]], inside: [[0.45, 0.07], [0.18, 0.05]], thread: [[0.3, 0.08], [0.1, 0.08]] },
    finer: 600_000,
    round: 256,
    joined: 100_000,
    fineShapes: true,
    whole: true,
    ground: "slate",
    liquid: { on: false, most: 0.2, from: 0.95, ...WATER },
    ceiling: { draws: 200, triangles: 1_500_000 },
  },
};

/**
 * What a surface is like, by what it is: a membrane is wet (a thin clear coat over it that mirrors the studio sharply), the
 * face of a cut is matt and moist, what lies packed inside duller still, a thread soft at its rim, a droplet of fat smooth and
 * round, with no unevenness. The picture's choice, for the eye alone: no source is read for a gloss, and none is claimed.
 */
export const SURFACES = {
  membrane: { roughness: 0.4, clearcoat: 1, clearcoatRoughness: 0.07, sheen: 0.25, sheenRoughness: 0.4 },
  cut: { roughness: 0.75, clearcoat: 0.12, clearcoatRoughness: 0.4, sheen: 0.2, sheenRoughness: 0.6 },
  inside: { roughness: 0.68, clearcoat: 0.2, clearcoatRoughness: 0.35, sheen: 0.3, sheenRoughness: 0.55 },
  grain: { roughness: 0.48, clearcoat: 0.35, clearcoatRoughness: 0.25, sheen: 0.2, sheenRoughness: 0.5 },
  thread: { roughness: 0.62, clearcoat: 0.1, clearcoatRoughness: 0.5, sheen: 0.5, sheenRoughness: 0.5 },
  protein: { roughness: 0.55, clearcoat: 0.2, clearcoatRoughness: 0.4, sheen: 0.3, sheenRoughness: 0.5 },
  droplet: { roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.05, sheen: 0, sheenRoughness: 1 },
};
/** The rim's soft light: a pale one, the same for all, so that no surface takes another's hue from it. */
const SHEEN = 0xdfe9f2;
/** The organelles that are no membrane: threads, and bodies of protein. */
const OF = { "lipid-droplet": "droplet", nucleoid: "thread", centriole: "protein", filament: "protein", flagellum: "protein", pilus: "protein", rhabdite: "protein" };

/**
 * Which of SURFACES a mesh of an organelle wears: by its kind; within a membrane's, by what its builder made of it: many (small
 * bodies), darker (what lies inside), much lighter (the face of a cut).
 */
export function surfaceOf(kind, object) {
  if (OF[kind]) return OF[kind];
  if (object.isInstancedMesh) return "grain";
  const shade = object.material.userData?.look?.shade ?? 0;
  return shade <= -0.4 ? "inside" : shade >= 0.4 ? "cut" : "membrane";
}

/** What a richer surface takes over from the plain one as it is: how it is cut, seen through and coloured never changes. */
const KEPT = ["side", "transparent", "opacity", "depthWrite", "depthTest", "vertexColors", "flatShading", "clippingPlanes", "clipIntersection", "toneMapped", "alphaTest", "blending", "polygonOffset", "polygonOffsetFactor", "polygonOffsetUnits", "visible", "name"];

/**
 * A richer surface over a plain one: its colour is the plain one's own (the same object, so that a change of theme paints
 * both), and so are its marks (`userData`), its opacity and its cuts. A shadow is cut where the part is (`clipShadows`).
 */
export function richer(plain, surface) {
  const rich = new THREE.MeshPhysicalMaterial({ metalness: 0, sheenColor: SHEEN, clipShadows: true, ...SURFACES[surface] });
  for (const key of KEPT) rich[key] = plain[key];
  rich.color = plain.color;
  // The clear face of a cut takes contact shade too, which it is kept out of at Standard (core/passes.js, solid): the corner the nucleus is
  // opened at is then darker where its faces meet and at the foot of what stands in it.
  rich.userData = surface === "cut" ? { ...plain.userData, solidDepth: true } : plain.userData;
  return rich;
}

/**
 * The sun and the sky for a light from one side, worked out from the view's own light so that what faces up (a tray's
 * floor, a plank) and what faces the visitor (a tray's back rim, which wears its group's colour) take from the two
 * together what they take at Standard: a tray's colour outside a shadow stays the legend's. All that is added falls from
 * the left, where the studio's large lamp hangs. `from` points from the scene to the sun as Standard has it; `ground` is
 * how bright the sky light is from below, against above.
 */
export function oneSided({ sun, sky, from, ground = 0.4 }, { sky: left, side }) {
  const way = from.clone().normalize(), given = sky - left;
  const direction = new THREE.Vector3(-side, sun * way.y + given, sun * way.z + given * (0.5 + 0.5 * ground));
  return { direction, sun: direction.length(), sky: left };
}

/**
 * The sun as several lamps round its middle, as one large lamp is: their light together falls exactly as the one's does on every
 * surface that faces them all (the vectors add up to it), and so on the trays. `apart` is how far each stands from the middle, as a
 * share of the way to it. Returns the vector of each, its length how bright it is.
 */
export function lampsOf(direction, count, apart) {
  if (!(count > 1)) return [direction.clone()];
  // A disc of them, as a sunflower's seeds lie, moved so that their middle is the sun's own.
  const places = Array.from({ length: count }, (_, index) => [Math.sqrt((index + 0.5) / count), index * Math.PI * (3 - Math.sqrt(5))]).map(([out, turn]) => [out * Math.cos(turn), out * Math.sin(turn)]);
  const [x, y] = [0, 1].map((axis) => places.reduce((sum, place) => sum + place[axis] / count, 0));
  const across = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), direction).normalize(), up = new THREE.Vector3().crossVectors(direction, across).normalize(), far = apart * direction.length();
  return places.map((place) => direction.clone().addScaledVector(across, far * (place[0] - x)).addScaledVector(up, far * (place[1] - y)).divideScalar(count));
}

/** A share of the way each millisecond: a shadow comes and goes in a quarter of a second. */
const EASE = 1 / 250;

/** The view's dress above Standard: put on, kept on what is built anew, and taken off. Every call does nothing at Standard. */
export class Finery {
  constructor(lens) {
    this.lens = lens;
    this.row = null; // the level's row of the table, or null at Standard
    this.had = new WeakMap(); // what each thing was before: whether it cast and took shadows, its own surface and its own geometry
    this.worn = new Map(); // a plain surface and the richer one over it
    this.liquid = new Liquid(lens.stage, () => this.depths());
    this.smooth = new Map(); // a geometry and the smoother ones made of it, by how many times smoother (null where none can be)
    this.wavy = new Map(); // a geometry and the uneven one made of it (null where its mesh is too coarse)
    this.lamps = []; // the sun's lamps beyond its first, and the light from behind, while they are worn
    this.back = null;
    this.room = null; // the planks' and the bench floor's own surface above Standard
  }

  /** Put on for a level (its row), or taken off (null). */
  wear(row) {
    if (row === this.row) return;
    if (this.row) this.off();
    this.row = row || null;
    const { stage } = this.lens;
    if (this.row) {
      const { sun, renderer } = stage;
      if (sun?.shadow) {
        this.from = sun.position.clone().sub(sun.target.position);
        this.giveBack = keepSun(sun);
        sun.shadow.autoUpdate = false; // the shelf stands still: its shadows are drawn when something changes
        sun.shadow.intensity = this.strength = 0;
        sun.castShadow = true;
        this.hang(stage);
      }
      // The kind of shadow whose edge can be set (three.js 0.170: the softer-named one has a fixed edge).
      if (renderer?.shadowMap) [this.type, renderer.shadowMap.type] = [renderer.shadowMap.type, THREE.PCFShadowMap];
      this.held = null;
      this.dress();
    }
    stage.setGround?.((this.liquid.row || this.row)?.ground ?? null);
  }

  /** The sun's other lamps, and the weak one behind, hung in the scene. */
  hang({ scene, sun }) {
    if (!scene) return;
    this.lamps = Array.from({ length: this.row.shadow.lamps - 1 }, () => {
      const lamp = new THREE.DirectionalLight(sun.color, 0);
      Object.assign(lamp, { castShadow: true });
      Object.assign(lamp.shadow, { autoUpdate: false, intensity: 0 });
      return lamp;
    });
    this.back = new THREE.DirectionalLight(0xffffff, 0);
    for (const lamp of [...this.lamps, this.back]) scene.add(lamp, lamp.target);
  }

  /** The suns whose shadows are laid, renewed and faded together. */
  get suns() {
    return [this.lens.stage.sun, ...this.lamps];
  }

  off() {
    const { stage, root } = this.lens;
    this.liquid.off();
    this.undress(root);
    for (const made of this.wavy.values()) letGo(made);
    for (const made of [...this.worn.values(), ...[...this.smooth.values()].flatMap((list) => [...list.values()]), this.room]) made?.dispose();
    this.worn.clear();
    this.smooth.clear();
    this.wavy.clear();
    for (const lamp of [...this.lamps, this.back].filter(Boolean)) {
      lamp.removeFromParent();
      lamp.target.removeFromParent();
      lamp.dispose();
    }
    this.lamps = [];
    this.back = this.room = null;
    this.giveBack?.();
    if (stage.renderer?.shadowMap && this.type !== undefined) stage.renderer.shadowMap.type = this.type;
    this.giveBack = this.held = this.directions = null;
  }

  /** What `root` holds is about to be let go: its own surfaces and geometries back on it, and what was made over them freed. */
  strip(root) {
    if (!this.row) return;
    for (const had of this.undress(root)) {
      if (had.rich) {
        had.rich.dispose();
        this.worn.delete(had.plain);
      }
      if (had.wavy) {
        letGo(had.wavy);
        this.wavy.delete(had.smoother || had.geometry);
      }
      if (had.smoother) {
        for (const made of this.smooth.get(had.geometry)?.values() || []) made?.dispose();
        this.smooth.delete(had.geometry);
      }
    }
  }

  /** The plain surfaces, geometries and flags back on all that `root` holds; returns what was put back. */
  undress(root) {
    const back = [];
    root?.traverse((object) => {
      const had = this.had.get(object);
      if (!had) return;
      object.castShadow = had.cast;
      object.receiveShadow = had.receive;
      if (had.rich && object.material === had.rich) object.material = had.plain;
      if (had.room && object.material === this.room) object.material = had.room;
      if (had.geometry && [had.smoother, had.wavy].includes(object.geometry)) object.geometry = had.geometry;
      this.had.delete(object);
      back.push(had);
    });
    return back;
  }

  /** Whether a thing casts a shadow and takes one. The room (bench, planks, trays) takes shadows; a card, the scale's line, words and the blue of a choice take none. */
  shades(object) {
    const { materials } = this.lens, material = [object.material].flat()[0];
    if ([materials.bench, materials.tray, materials.rim, this.room].includes(material)) return [false, true];
    if (!material.isMeshStandardMaterial || material.visible === false || [materials.card, materials.tab, materials.loupeGlass].includes(material) || this.lens.shelfCards?.has(material)) return [false, false];
    // What is seen through more than it is seen throws no shadow (three.js would throw a whole one).
    if (material.transparent && material.opacity < 0.5) return [false, false];
    return [true, material !== materials.lit];
  }

  /** The dress on all that is drawn now: called again whenever something was built, painted or chosen. */
  dress() {
    if (!this.row) return;
    const { root, shelf } = this.lens;
    const kept = (object) => {
      if (!this.had.has(object)) this.had.set(object, { cast: object.castShadow, receive: object.receiveShadow });
      return this.had.get(object);
    };
    const { bench } = this.lens.materials;
    if (bench && !this.room) this.room = bench.clone();
    root.traverse((object) => {
      if (!object.isMesh) return;
      const own = kept(object);
      if (bench && object.material === bench) Object.assign(own, { room: bench }), (object.material = this.room);
      [object.castShadow, object.receiveShadow] = this.shades(object);
      if (!own.smoother && !own.wavy && object.material.visible !== false) this.smoothen(object, own);
    });
    let seed = 0;
    for (const [id, { holder, model }] of shelf?.holders || []) {
      seed += 1;
      if (!model) continue;
      holder.traverse((object) => {
        const plain = object.material;
        if (!object.isMesh || !plain.isMeshStandardMaterial || plain.isMeshPhysicalMaterial) return;
        const surface = surfaceOf(id.replace(/^organelle:/, ""), object), own = kept(object);
        if (!this.worn.has(plain)) this.worn.set(plain, richer(plain, surface));
        Object.assign(own, { plain, rich: this.worn.get(plain) });
        object.material = this.worn.get(plain);
        if (object.isInstancedMesh) return;
        if (!own.smoother && !own.wavy) this.round(object, own);
        if (!own.wavy) this.waver(object, own, surface, seed);
        const colours = own.smoother && this.smooth.get(own.geometry)?.has("round");
        if (colours) recoloured(own.geometry, own.smoother); // the theme painted the ones it was made of
      });
    }
    // A part chosen within a machine is lit the blue of a choice: the mesh that holds it takes no shadow either.
    if (this.lens.selectedPart) this.lens.built?.get(this.lens.selected)?.group?.traverse((object) => (object.receiveShadow = false));
    this.liquid.wear(liquidOf(this.row, this.lens.stage.liquidAsked), root, new Set(this.worn.values()));
    this.mirror();
    this.renew();
  }

  /** Where the shelf's haze begins and is most (core/liquid.js), while the shelf is drawn: behind what is looked at, and at the farthest corner of all that stands there. */
  depths() {
    const { rig, camera } = this.lens.stage, scene = this.scene();
    if (!this.lens.shelf?.root.visible || scene.isEmpty()) return { strength: 0 };
    const forward = camera.getWorldDirection(new THREE.Vector3()), corner = new THREE.Vector3();
    let to = 0;
    for (const x of [scene.min.x, scene.max.x]) for (const y of [scene.min.y, scene.max.y]) for (const z of [scene.min.z, scene.max.z]) to = Math.max(to, corner.set(x, y, z).sub(camera.position).dot(forward));
    return { from: this.liquid.row.from * rig.distance, to, strength: 1 };
  }

  /** An organelle joined of several parts, which `smoothen` cannot make again: rounder, where its row lets one mesh have so many faces. */
  round(object, own) {
    const { geometry } = object;
    if (geometry.type !== "BufferGeometry") return; // one of three.js's own, and round enough
    if (!this.smooth.has(geometry)) this.smooth.set(geometry, new Map());
    const made = this.smooth.get(geometry);
    if (!made.has("round")) made.set("round", rounder(geometry, this.row.joined));
    if (!made.get("round")) return;
    Object.assign(own, { geometry, smoother: made.get("round") });
    object.geometry = own.smoother;
  }

  /** An organelle's surface made a little uneven, as its level says for its kind (core/uneven.js): the waves its mesh is fine enough for. */
  waver(object, own, surface, seed) {
    const waves = this.row.uneven?.[surface], { geometry } = object;
    if (!waves) return;
    if (!this.wavy.has(geometry)) this.wavy.set(geometry, uneven(geometry, waves, seed));
    if (!this.wavy.get(geometry)) return;
    Object.assign(own, { geometry: own.geometry || geometry, wavy: this.wavy.get(geometry) });
    object.geometry = own.wavy;
  }

  /** A round shape drawn with more faces, as many as the level lets one mesh have. */
  smoothen(object, own) {
    // The many small bodies on an organelle are a few pixels each at the shelf's stop: a quarter of what a large shape may have.
    const small = object.isInstancedMesh && object !== this.lens.outlines && !object.userData.bodies;
    const { geometry } = object, times = finerTimes(geometry, object.isInstancedMesh ? object.count : 1, this.row.finer / (small ? 4 : 1), this.row.round);
    if (!times) return;
    if (!this.smooth.has(geometry)) this.smooth.set(geometry, new Map());
    const made = this.smooth.get(geometry);
    if (!made.has(times)) made.set(times, finer(geometry, times));
    if (!made.get(times)) return;
    Object.assign(own, { geometry, smoother: made.get(times) });
    object.geometry = own.smoother;
  }

  /** The organelles' surfaces mirror the studio by themselves, a little less than the trays do, so that the side away from the sun is darker. */
  mirror() {
    const { scene } = this.lens.stage;
    for (const rich of this.worn.values()) {
      rich.envMap = this.lens.wet ?? scene?.environment ?? null;
      rich.envMapIntensity = (scene?.environmentIntensity ?? 1) * this.row.reflect;
    }
    if (!this.room) return;
    this.room.color.set(this.row.room[this.lens.stage.palette?.dark ? "dark" : "light"]);
    this.room.envMap = scene?.environment ?? null;
    this.room.envMapIntensity = (scene?.environmentIntensity ?? 1) * this.row.room.studio;
  }

  /** The view's light as Standard has it (`sun` and `sky`), turned into this level's. */
  light({ sun, sky, dark }) {
    if (!this.row) return;
    const { stage } = this.lens;
    this.liquid.tint();
    this.mirror();
    if (!this.from || !stage.sky) return;
    const { r, g, b } = stage.sky.groundColor, below = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const own = this.row.light[dark ? "dark" : "light"], lit = oneSided({ sun, sky, from: this.from, ground: below }, own);
    stage.sky.intensity = lit.sky;
    this.directions = lampsOf(lit.direction, 1 + this.lamps.length, this.row.shadow.apart);
    this.suns.forEach((lamp, index) => (lamp.intensity = this.directions[index].length()));
    if (this.back) {
      // Level, from behind and to the right: it lies along what faces up and behind what faces the visitor, and lights neither.
      this.back.position.set(0.5, 0, -1);
      this.back.intensity = own.back;
    }
    if (this.held) this.fit();
  }

  /** The shadows drawn again with the next picture. */
  renew() {
    if (this.row && this.lens.stage.sun?.shadow) for (const lamp of this.suns) lamp.shadow.needsUpdate = true;
  }

  /** How far contact shade reaches with the camera at `distance`, the bench's stop at `bench`, where Standard has it at `least`. */
  reach(distance, bench, least) {
    return this.row ? Math.max(least, this.row.reachOnScreen * (distance - bench)) : least;
  }

  /** How dark it is there, where Standard has it at `least`: as at Standard over the bench, and the level's own by the time the camera stands as far out as a shelf does. */
  shade(distance, bench, least) {
    return this.row ? least + (this.row.shade - least) * Math.min(1, Math.max(0, distance / bench - 1) / 3) : least;
  }

  /** What the camera looks at: the point, and how far round it the window shows. */
  seen() {
    const { rig, camera, width, height } = this.lens.stage;
    return { target: rig.target, radius: 1.8 * rig.distance * Math.tan(((camera?.fov || 34) * Math.PI) / 360) * Math.max(1, (width || 1) / (height || 1)) };
  }

  /** All that may throw a shadow or take one: the bench, and the planks behind it while they are drawn. */
  scene() {
    const { layout, shelf } = this.lens, box = new THREE.Box3();
    for (const bounds of [layout?.bounds, ...(shelf?.root.visible ? [shelf.layout.bounds, shelf.layout.small?.bounds] : [])].filter(Boolean)) {
      box.expandByPoint(new THREE.Vector3(bounds.minX, -1, bounds.minZ));
      box.expandByPoint(new THREE.Vector3(bounds.maxX, bounds.maxY + 1, bounds.maxZ));
    }
    return box;
  }

  /** The sun's shadow laid over what is looked at. */
  fit() {
    const { stage } = this.lens, scene = this.scene();
    if (!this.directions || scene.isEmpty()) return;
    const { target, radius } = this.seen();
    const round = new THREE.Box3().setFromCenterAndSize(target, new THREE.Vector3().setScalar(2 * radius)).intersect(scene);
    const most = stage.renderer?.capabilities?.maxTextureSize || Infinity;
    const map = Math.min(GRADES[stage.level]?.shadow || 2048, most);
    this.suns.forEach((lamp, index) => fitShadow(lamp, { region: round.isEmpty() ? scene : round, scene, direction: this.directions[index], map, soft: this.row.shadow.soft }));
    this.held = { target: target.clone(), radius };
  }

  /**
   * One frame: where the camera comes to rest farther out than the shadows reach, or over another place, they fade out,
   * are laid over what is now seen and fade in; where it comes to rest nearer, they are drawn finer where they stand.
   * Returns whether it goes on.
   */
  tick(dt, resting) {
    const { stage } = this.lens;
    if (!this.row || !this.giveBack || !stage.rig?.target) return false;
    const { target, radius } = this.seen(), { held } = this;
    const within = held && target.distanceTo(held.target) + radius <= 1.35 * held.radius;
    const instant = stage.reducedMotion || stage.rig.instant;
    if (resting && within && radius < held.radius / 1.6) this.fit();
    else if (resting && !within && (this.strength <= 0 || instant)) this.fit();
    const full = this.held && (this.held !== held || within) ? this.row.shadow.strength : 0;
    const step = instant ? 1 : dt * EASE * this.row.shadow.strength;
    const before = this.strength;
    this.strength = full > before ? Math.min(full, before + step) : Math.max(full, before - step);
    for (const lamp of this.suns) lamp.shadow.intensity = this.strength;
    return this.strength !== before || (resting && this.strength !== full);
  }
}
