// What the sheet of cells (sheet_parts.js) wears above the Standard quality level (docs/FLUX_AND_LOOK.md, "Quality levels").
//
// It is the cell's own look carried on to its tissue: the same light from one side, wet surfaces and studio (cell_levels.js, whose rows
// these are laid over), worn on the same terms (`quiet`), and like it a matter of surfaces, light and shade alone: the places of things,
// their sizes, their colours and how clear a cell is are those of Standard.
//
//   High   the key light with soft shadows over the whole sheet, wet surfaces and rounder shapes
//   Film   as High; the light also comes through the cells: their insides glow where it enters, their swollen edges take it up, and
//          their wet tops a wide lamp's soft light
//
// All of it is made ahead, in pieces (`making`): with the change of level where the sheet is what is seen, else in the view's own time after it. The
// finer shapes are put on once the finished cell has gone from the picture (`shapes`): until then the cell is the greater part of what is drawn.

import * as THREE from "../three.js";
import { CELL_LEVELS, KEY, quiet } from "./cell_levels.js";
import { ANY_OPACITY } from "./sheet_parts.js";
import { KeyShade, KEY_SHADE_HEAD, lightsWithKeyShade } from "../core/key_shade.js";
import { makeWetStudio } from "../core/environment.js";
import { asIf, heldByCard, shadersOf, together } from "../core/making.js";
import { evenNoise } from "../core/materials.js";
import { wornOver, readThrough } from "../core/worn.js";

/** What each kind of surface of the sheet is like. The picture's choice, as the cell's are (`WEAR`, cell_levels.js). */
const WEAR = {
  near: { roughness: 0.34, clearcoat: 0.8, clearcoatRoughness: 0.24 },
  far: { roughness: 0.6 },
  body: { roughness: 0.42, clearcoat: 0.6, clearcoatRoughness: 0.16 },
  edge: { roughness: 0.5 },
  beyond: { roughness: 0.55 },
};
const SHADOW = { strength: 0.72, soft: 0.0035, lamps: 7, apart: 0.09, map: 1024 };
/** How bright a cell's inside is at its top in this light, and how much of that a unit of depth takes (`INSIDE`, sheet_parts.js): how clear it is, is the same at every level. */
const LIT_INSIDE = { high: [0.84, 0.06], film: [0.95, 0.05] };
/** What Film has over High: how much light comes through a swollen edge, how much lies on a wet top, and how much brighter the far side of a cell is where the light enters. */
const THROUGH = { edge: 0.45, top: 0.22, glow: 0.3 };

/** What Film adds to a surface's shader: light that comes through the cells, and the soft light of a wide lamp on their wet, swollen tops. It lies on what is there (`onIt`) and hides nothing, so that a cell is as clear as at every other level. */
const FILM = {
  near: `float lit = max(0.0, dot(normal, uSunWay)), soft = pow(max(0.0, dot(normal, normalize(uSunWay + normalize(vViewPosition)))), 16.0) * keyShade;
onIt = vec3(1.0, 0.95, 0.95) * ${THROUGH.top.toFixed(2)} * soft + mix(diffuseColor.rgb, vec3(1.0), 0.45) * ${THROUGH.edge.toFixed(2)} * aslant * lit * keyShade;\n`,
  beyond: `float lit = 0.5 + 0.5 * dot(normal, uSunWay), away = pow(1.0 - clamp(dot(normalize(vViewPosition), normal), 0.0, 1.0), 1.6);
outgoingLight *= mix(0.62, 1.1, lit * lit);
outgoingLight += diffuseColor.rgb * 0.5 * away * lit * lit;\n`,
  far: `outgoingLight += uInColour * ${THROUGH.glow.toFixed(2)} * keyShade * inSun;\n`,
};

export class SheetFinery {
  constructor(lens) {
    this.lens = lens;
    this.kits = new Map(); // a level's look, and what was made for it
    this.kit = null; // what is worn, or null
    this.had = new Map(); // a mesh, and its plain surface and shape
    this.fine = false; // whether the finer shapes are on
    this.uniforms = { uSunWay: { value: new THREE.Vector3() }, uSunFrame: { value: KEY } };
    this.place = () => this.follow();
  }

  get zone() {
    return this.lens.zones.find((zone) => zone.name === "tissue");
  }

  /** Whether the look the cell wears now is still to be made for the sheet. */
  get due() {
    const { row } = this.lens.finery;
    return Boolean(row && this.lens.sheet && !this.kits.get(row)?.made);
  }

  /** Whether it is made but for the light's pictures, let go when the view was left. Whoever comes to the sheet before they are drawn has them at once (`follow`). */
  get unlit() {
    const kit = this.kits.get(this.lens.finery.row);
    return Boolean(kit?.made && kit.shade.due);
  }

  /** What of the sheet takes the look: its lit surfaces; and what is drawn into the depth alone, which takes the shape of what it stands for. */
  *things() {
    const found = [];
    this.zone?.root.traverse((object) => {
      const { material: worn, geometry } = this.had.get(object) ?? object, material = worn?.userData?.twinOf ?? worn; // a planned part's own surface, also while its sketch stands in for it
      if (object.isMesh && material.visible && (material.isMeshStandardMaterial || material.userData.veil)) found.push({ object, material, geometry, veil: Boolean(material.userData.veil) });
    });
    yield* found;
  }

  /** What the picture at `level` needs, in pieces (core/making.js): surfaces, finer shapes, shaders and the light's own pictures. What is there already is not made again. */
  *making(level) {
    const { lens } = this, row = quiet(lens, lens.colourAsked ?? lens.colourBy) ? CELL_LEVELS[level]?.look : null, { renderer } = lens.stage;
    if (!row || !lens.sheet?.drawn) return;
    if (!this.kits.has(row)) this.kits.set(row, { row, film: Boolean(row.gel), worn: new Map(), shapes: new Map(), wet: makeWetStudio(renderer), shade: (this.shade ??= new KeyShade(renderer, SHADOW)), made: false });
    const kit = this.kits.get(row), things = [...this.things()];
    if (kit.made) return void (yield* kit.shade.making());
    for (const { material, veil } of things) {
      if (veil || kit.worn.has(material)) continue;
      kit.worn.set(material, this.surface(kit, material));
      yield;
    }
    yield* together(this.finer(kit, level, things), shadersOf(renderer, things.filter(({ veil }) => !veil).map(({ object, material }) => asIf(object, kit.worn.get(material))), lens.drawnHow));
    this.cast(kit, things);
    yield* kit.shade.making();
    kit.made = true;
  }

  *finer({ shapes }, level, things) {
    const { renderer, camera } = this.lens.stage;
    for (const { geometry } of things) {
      if (shapes.has(geometry) || !geometry.userData.grain) continue;
      const made = yield* geometry.userData.grain(level);
      shapes.set(geometry, made);
      yield* heldByCard(renderer, camera, [made]);
    }
  }

  /** Put on, or taken off, with the cell's own look. What is not made yet is not put on: the sheet stands as at Standard until it is (`due`). */
  dress() {
    const { lens } = this, { stage } = lens, kit = this.kits.get(lens.finery.row);
    if (kit !== this.kit || !kit?.made) this.off();
    if (![stage.level, stage.waiting].some((level) => CELL_LEVELS[level])) this.letGo();
    if (!kit?.made || this.kit) return;
    this.kit = kit;
    stage.beforeDraw.add(this.place);
    for (const { object, material, geometry, veil } of this.things()) {
      this.had.set(object, { material, geometry });
      if (!veil) object.material = kit.worn.get(material) ?? material;
    }
    const fine = this.fine;
    this.fine = false;
    this.shapes(fine);
  }

  /** The finer shapes put on or taken off. */
  shapes(fine) {
    if (fine === this.fine) return;
    this.fine = fine;
    for (const [object, { geometry }] of this.had) object.geometry = (fine && this.kit.shapes.get(geometry)) || geometry;
  }

  off() {
    if (!this.kit) return;
    for (const [object, { material, geometry }] of this.had) {
      if (object.material === this.kit.worn.get(material)) object.material = material; // else its colour has given it another by now
      object.geometry = geometry;
    }
    this.had.clear();
    this.lens.stage.beforeDraw.delete(this.place);
    this.kit = null;
  }

  *spent() {
    for (const { worn, shapes } of this.kits.values()) yield* [...worn.values(), ...shapes.values()];
  }

  letGo() {
    for (const made of this.spent()) made.dispose();
    this.shade?.dispose();
    this.shade = null;
    this.kits.clear();
  }

  /** The view is left: kept for the way back, as the cell's is (`CellFinery.leave`). */
  leave() {
    this.off();
    this.shade?.drop();
  }

  /** The view is closed. */
  strip() {
    this.off();
    this.letGo();
  }

  /** The sheet is about to be taken down: what was made of it goes with the cell's own, once the next picture stands (`CellFinery.clear`). */
  clear() {
    this.off();
    this.lens.finery.spent.push(...this.spent());
    this.shade?.cast([]);
    this.kits.clear();
  }

  surface({ film, wet, shade }, plain) {
    const kind = plain.userData.wear ?? "body", rich = readThrough(wornOver(plain, WEAR[kind]), plain);
    rich.emissive = plain.emissive;
    rich.envMap = wet;
    rich.premultipliedAlpha = plain.premultipliedAlpha;
    if (plain.userData.base > 0.9 && kind !== "near") rich.forceSinglePass = true;
    Object.assign(rich.defines, shade.defines, film && plain.userData.inside ? { IN_SUN: "" } : {});
    rich.onBeforeCompile = (shader, renderer) => {
      plain.onBeforeCompile.call(plain, shader, renderer);
      evenNoise(shader);
      Object.assign(shader.uniforms, shade.uniforms, this.uniforms);
      if (shader.uniforms.uInside) shader.uniforms.uInside = { value: new THREE.Vector3(shader.uniforms.uInside.value.x, ...LIT_INSIDE[film ? "film" : "high"]) };
      shader.fragmentShader = shader.fragmentShader
        .replace("#include <common>", `#include <common>\nuniform vec3 uSunWay;\n${KEY_SHADE_HEAD}`)
        .replace("#include <opaque_fragment>", ANY_OPACITY)
        .replace(ANY_OPACITY, `${(film && FILM[kind]) || ""}${ANY_OPACITY}`)
        .replace("#include <lights_fragment_begin>", `float keyShade = dot(normal, directionalLights[0].direction) > 0.0 ? keyLit(-vViewPosition, nonPerturbedNormal) : 1.0;\n${lightsWithKeyShade()}`);
    };
    const own = plain.customProgramCacheKey.call(plain);
    rich.customProgramCacheKey = () => `${own}|sheet-${film ? "film" : "high"}-${kind}`;
    return rich;
  }

  /**
   * What throws a shadow: what is solid, in Standard's shapes at every level (a shadow's edge is softer than the difference). A clear cell's own
   * sides let the light in, and what stands in it does not. Both levels have the same, so the light's pictures are drawn once.
   */
  cast({ shade }, things) {
    if (shade.casters.children.length) return;
    const { u, sheet } = this.lens, { side, base, top } = sheet.room;
    this.zone.root.updateMatrixWorld(true);
    shade.fit(new THREE.Box3(new THREE.Vector3(-side, base, -side).multiplyScalar(u), new THREE.Vector3(side, top, side).multiplyScalar(u)), KEY);
    shade.cast(things.filter(({ material }) => ["body", "edge"].includes(material.userData.wear) && material.userData.base > 0.9).map(({ object, material, geometry }) => asIf(object, material, geometry)));
  }

  /** Before each picture. */
  follow() {
    const { stage } = this.lens, { camera } = stage;
    if (!this.zone.root.visible) return;
    this.kit.shade.follow(camera);
    this.uniforms.uSunWay.value.copy(stage.sun.position).normalize().transformDirection(camera.matrixWorldInverse);
  }
}
