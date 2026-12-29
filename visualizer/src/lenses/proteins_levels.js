// The ground of the Protein atlas's three pictures (the units, a species' own proteins, the close-up): what each kind of
// matter is like, the light on it, and what the levels above Standard add (src/core/quality.js; docs/FLUX_AND_LOOK.md, 13).
//
// How a picture uses it:
//   matter(kind, options)  a surface of one of MATTER's kinds, for as many things as wear it: one for many. It is told of the
//                          level by itself, whichever picture is drawn, and forgotten when it is disposed of. `options` are the
//                          material's own (colour, opacity, side). What changes with the level is only its finish.
//   stands(mesh)           says whether a mesh, instanced or not, throws a shadow and takes one, by its matter. Once, when it is made.
//   NM                     the scene's units in a nanometre: one scale for the whole tab.
//   ProteinFinery          the lens's one light and shadow. Whoever changes what stands in the picture calls `renew()` (a shadow
//                          is drawn once and kept) and, where another picture or one of another size is put in its place, `laid()`.
//
// What stands where, its size and its shape are the picture itself and the same at every level. Light, shadow and gloss are
// the picture's and stand for nothing.

import * as THREE from "../three.js";
import { makeEnvironment, makeWetStudio } from "../core/environment.js";
import { soften } from "../core/materials.js";
import { Finery } from "./machines_levels.js";

/** The scene's units in a nanometre. */
export const NM = 1;

/** The look the tab asks of the stage at every level (Stage.dress). `reach` and `shade` are contact shade's: how far, in the scene's units, and how dark. */
export const PROTEINS_LOOK = { rich: true, filmic: true, exposure: 1.02, contact: true, reach: 2.6 * NM, shade: 0.62 };

const FAR = 900; // from how far a protein is four pixels or fewer: contact shade is not seen there, and would draw every one of them a second time
const ON_SCREEN = 0.011; // the least contact shade reaches, as a share of how far the camera stands

/** The light by theme, as Standard has it: the studio's share, the sky's, the sun's, and a weak one from below and in front. */
const LIGHT = { light: { studio: 0.55, sky: 1.05, sun: 1.75, fill: 0.35 }, dark: { studio: 0.5, sky: 0.8, sun: 1.9, fill: 0.5 } };
/** From where the sun shines, seen from the scene, at Standard; above it the light falls from the left (`oneSided`, machines_levels.js). */
const SUN = new THREE.Vector3(-70, 150, 110);

/**
 * What the tab has at each level above Standard, in MACHINES_LEVELS' words (machines_levels.js): `light` by theme, `shadow` and its
 * lamps, how strongly things mirror the studio (`reflect`), the ground, and the most one picture may cost (`ceiling`).
 */
export const PROTEINS_LEVELS = {
  high: {
    light: { light: { sky: 0.42, side: 2.0, back: 0.5 }, dark: { sky: 0.3, side: 2.0, back: 0.8 } },
    shadow: { kind: THREE.BasicShadowMap, strength: 0.5, soft: 0.0028, lamps: 1, apart: 0 },
    reflect: 0.9,
    ground: "slate",
    ceiling: { draws: 96, triangles: 500_000 },
  },
  film: {
    light: { light: { sky: 0.36, side: 2.2, back: 1.0 }, dark: { sky: 0.24, side: 2.2, back: 1.4 } },
    shadow: { kind: THREE.BasicShadowMap, strength: 0.5, soft: 0.004, lamps: 5, apart: 0.07 },
    reflect: 1.15,
    ground: "slate",
    ceiling: { draws: 200, triangles: 1_500_000 },
  },
};

/**
 * Each kind of matter: `plain`, its finish at Standard; `rich`, what is changed of it above; `own`, what else its material is; whether
 * it throws a shadow (`casts`) and `takes` one; `rim`, how much light its edge lets through (and `glass`, how much more is seen of it
 * there); `wet`, whether it mirrors the darker studio above Standard; `film`, whether water lies over it, in slow waves.
 *   membrane   the faces of a sheet: heads of lipids under a film of water;
 *   cut        the edge where a sheet is cut: matt and moist;
 *   structure  a published shape: the finest matter here;
 *   body       a protein of which a length is known and no shape: plain, smooth, a little moist;
 *   standin    a generic law's grey stand-in: dull and dry at every level;
 *   clear      a candidate: seen through, a rim and little else;
 *   room       what is no matter (a tray, a floor): it takes shadows and throws none.
 */
export const MATTER = {
  membrane: { plain: { roughness: 0.42 }, rich: { roughness: 0.56, clearcoat: 0.9, clearcoatRoughness: 0.12 }, takes: true, wet: true, film: true },
  cut: { plain: { roughness: 0.62 }, rich: { roughness: 0.55, clearcoat: 0.35, clearcoatRoughness: 0.3 }, takes: true, wet: true },
  structure: { plain: { roughness: 0.46 }, rich: { roughness: 0.42, clearcoat: 0.45, clearcoatRoughness: 0.24, sheen: 0.3, sheenRoughness: 0.5 }, casts: true, takes: true, rim: 0.16, wet: true },
  body: { plain: { roughness: 0.52 }, rich: { roughness: 0.5, clearcoat: 0.25, clearcoatRoughness: 0.35 }, casts: true, takes: true, rim: 0.16, wet: true },
  standin: { plain: { roughness: 0.86 }, rich: { roughness: 0.9 }, casts: true, takes: true },
  clear: { plain: { roughness: 0.3 }, rich: { roughness: 0.2, clearcoat: 0.6, clearcoatRoughness: 0.1 }, own: { transparent: true, opacity: 0.3, depthWrite: false }, rim: 0.35, glass: 0.6 },
  room: { plain: { roughness: 0.8 }, rich: {}, takes: true },
};
/** What a finish has where a kind does not say. */
const DRY = { clearcoat: 0, clearcoatRoughness: 0, sheen: 0, sheenRoughness: 1 };

const live = new Set(); // every surface in use
let worn = null; // what they wear above Standard, { wet: the studio wet matter mirrors, shine: how strongly }, or null

/** A surface's finish as the level has it. Its colour, how far it is seen through and its sides are never touched. */
function finish(material) {
  const { plain, rich, wet, film } = MATTER[material.userData.matter];
  Object.assign(material, DRY, plain, worn && rich);
  material.envMap = (worn && wet && worn.wet) || null;
  material.envMapIntensity = material.envMap ? worn.shine : 1;
  if (film) material.clearcoatNormalMap = worn ? ripples() : null;
  return material;
}

/** A surface of one kind of matter (MATTER), for as many things as wear it. `options` are the material's own (colour, opacity, sides, pictures). */
export function matter(kind, options = {}) {
  if (!MATTER[kind]) throw new Error(`protein atlas: no matter called ${kind}`);
  const { own, rim, glass = 0 } = MATTER[kind], material = new THREE.MeshPhysicalMaterial({ metalness: 0, sheenColor: 0xdfe9f2, ...own, ...options });
  material.userData.matter = kind;
  if (rim) soften(material, { rim, alphaRim: glass });
  live.add(finish(material));
  material.addEventListener("dispose", () => live.delete(material));
  return material;
}

let waves = null;
/** The film of water on a membrane, as the way it faces: a few slow waves, 48 nm across and the same at every edge. */
function ripples() {
  if (waves) return waves;
  const side = 128, runs = [[1, 2, 0.4], [3, -1, 1.9], [-2, 3, 3.1], [4, 3, 0.9], [-5, 2, 4.4], [2, -6, 2.2]], field = new Float32Array(side * side);
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) for (const [a, b, from] of runs) field[y * side + x] += Math.sin((2 * Math.PI * (a * x + b * y)) / side + from) / Math.hypot(a, b);
  return (waves = facing(field, side, side, 1.1, 48 * NM));
}

/**
 * A picture of how a surface faces, from its height at each of its points; `lean` turns a step of height from one point to the next
 * into a slope; `across` and `along` are how much of the scene one copy covers. Kept as pixels: it comes back whole after a lost
 * context (core/painted.js).
 */
export function facing(field, width, height, lean, across, along = across) {
  const pixels = new Uint8Array(4 * width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width, up = ((y + 1) % height) * width, down = ((y + height - 1) % height) * width;
    for (let x = 0; x < width; x++) {
      const u = (lean * (field[row + ((x + 1) % width)] - field[row + ((x + width - 1) % width)])) / 2, v = (lean * (field[up + x] - field[down + x])) / 2;
      const long = 127.5 / Math.sqrt(u * u + v * v + 1), at = 4 * (row + x);
      pixels[at] = 127.5 - u * long;
      pixels[at + 1] = 127.5 - v * long;
      pixels[at + 2] = 127.5 + long;
      pixels[at + 3] = 255;
    }
  }
  return tiled(new THREE.DataTexture(pixels, width, height), across, along);
}

/** A picture laid over and over, `across` by `along` of the scene's units to a copy. */
export function tiled(texture, across, along = across) {
  Object.assign(texture, { wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, magFilter: THREE.LinearFilter, minFilter: THREE.LinearMipmapLinearFilter, generateMipmaps: true, anisotropy: 8, needsUpdate: true });
  texture.repeat.set(1 / across, 1 / along);
  return texture;
}

/** Whether a mesh throws a shadow and takes one, by its matter. Returns the mesh. */
export function stands(mesh) {
  const { casts = false, takes = false } = MATTER[mesh.material.userData.matter] || {};
  mesh.castShadow = casts;
  mesh.receiveShadow = takes;
  return mesh;
}

/** The colour of a surface by the theme, and with it the light at its edge. */
export function painted(material, colour, dark = false) {
  material.color.copy(colour);
  material.userData.rim?.uRimColor.value.copy(colour).lerp(WHITE, dark ? 0.35 : 0.65);
  return material;
}
const WHITE = new THREE.Color(0xffffff);

/**
 * The tab's light at every level and its shadows above Standard: the Machines' (the same sums, kept while nothing moves), over
 * surfaces that dress themselves (`matter`). One for the lens, whichever of its pictures is drawn.
 */
export class ProteinFinery extends Finery {
  constructor(lens) {
    super(lens);
    this.fill = new THREE.DirectionalLight(0xffffff, 0); // from below and in front, so that what hangs under a membrane is read
    this.fill.position.set(-80, -30, 60);
    this.environment = makeEnvironment(lens.stage.renderer);
  }

  /** The tab is opened: its light hung and its level put on. */
  enter() {
    const { stage } = this.lens, { sun, scene } = stage;
    // How the light stood, to be put back so: a tab that takes the light as it finds it (the Laws' does) finds it as it was.
    this.found = { from: sun.position.clone(), to: sun.target.position.clone(), casts: sun.castShadow, studio: scene.environmentIntensity };
    stage.scene.add(this.fill);
    stage.sun.castShadow = false;
    stage.sun.position.copy(SUN);
    stage.sun.target.position.set(0, 0, 0);
    this.restyle();
    this.stopLevel ??= stage.onLevel?.(() => this.lens.active && this.restyle());
  }

  /** The tab is left: everything it took is given back. */
  leave() {
    const { stage } = this.lens, { found } = this;
    this.wear(null);
    this.fill.removeFromParent();
    stage.sun.position.copy(found.from);
    stage.sun.target.position.copy(found.to);
    stage.sun.castShadow = found.casts;
    Object.assign(stage.scene, { environment: null, environmentIntensity: found.studio });
    stage.dress?.({ rich: false });
  }

  /** The level that is drawn, put on the light and on every surface. */
  restyle() {
    const { stage } = this.lens;
    this.look();
    this.wear(null);
    this.wear(PROTEINS_LEVELS[stage.level] || null);
    this.light();
    stage.invalidate();
  }

  /** What stands in the picture is another thing, or another size: its shadow is laid anew over what is seen. */
  laid() {
    this.held = null;
    this.renew();
  }

  /** The tab's look, asked of the stage: contact shade reaches PROTEINS_LOOK's own way, seen from further off no less than a few pixels, and from FAR on it is left out. */
  look() {
    this.reached = Math.max(PROTEINS_LOOK.reach, ON_SCREEN * this.lens.stage.rig.distance);
    this.lens.stage.dress?.({ ...PROTEINS_LOOK, contact: this.lens.stage.rig.distance < FAR, reach: this.reached }, PROTEINS_LEVELS);
  }

  /** One frame (Finery.tick), contact shade following the camera out and in a step at a time. */
  tick(dt, resting) {
    const reach = Math.max(PROTEINS_LOOK.reach, ON_SCREEN * this.lens.stage.rig.distance);
    if (Math.abs(reach - this.reached) > 0.06 * reach) this.look();
    return super.tick(dt, resting);
  }

  /** The surfaces dress themselves, and a mesh was told once of its shadow: there is nothing to go through. */
  dress() {
    this.renew();
  }

  undress() {
    return [];
  }

  strip() {}

  mirror() {}

  off() {
    super.off();
    worn = null;
    for (const material of live) finish(material);
  }

  /** The theme's light, turned to the level's where it is above Standard. */
  light() {
    const { stage } = this.lens, dark = Boolean(stage.palette.dark), { studio, sky, sun, fill } = LIGHT[dark ? "dark" : "light"];
    stage.scene.environment = this.environment;
    stage.scene.environmentIntensity = studio;
    stage.sky.intensity = sky;
    stage.sun.intensity = sun;
    this.fill.intensity = fill;
    if (!this.row) return;
    worn = { wet: makeWetStudio(stage.renderer), shine: studio * this.row.reflect };
    for (const material of live) finish(material);
    super.light({ sun, sky, dark });
  }

  /** All that may throw a shadow or take one: what is drawn, with a little room. */
  scene() {
    const { minX, maxX, minZ, maxZ, minY = -40, maxY = 40 } = this.lens.bounds;
    return new THREE.Box3(new THREE.Vector3(minX, minY, minZ), new THREE.Vector3(maxX, maxY, maxZ)).expandByScalar(4);
  }
}
