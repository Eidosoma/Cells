// The egg and all it divides into, to the hollow ball: one ball of small triangles in the embryo's skin (life_skin.js), and what is seen where a quarter of it opens.

import * as THREE from "../three.js";
import { makeStudio, makeWetStudio } from "../core/environment.js";
import { shadersOf } from "../core/making.js";
import { FINISH, lampsOf } from "./body_finish.js";
import { LAMPS, TINTED, inView } from "./body_parts.js";
import { ballGeometry, embryoSurface, plainColours, plainSurface, withinGeometry } from "./life_skin.js";

const STEPS = { standard: 62, high: 110, film: 150 };

export class LifeEgg {
  constructor(renderer, skin) {
    Object.assign(this, { renderer, skin, dresses: new Map(), worn: null });
    this.group = new THREE.Group();
    this.group.rotation.z = -Math.PI / 2; // the animal pole up
  }

  /** What its first picture is drawn with (`plain`: its form alone). The rest of it comes after, so that the egg is not waited for longer than it must be. */
  *making(level, { scene, camera, toneMapping, dark, plain: asPlain = false }) {
    if (!this.dresses.has(level)) {
      const lamps = { ball: lampsOf(), within: lampsOf() }, group = new THREE.Group(), n = STEPS[level], studio = level === "standard" ? makeStudio(this.renderer) : makeWetStudio(this.renderer), made = [];
      yield;
      for (const [on, shape] of [["ball", ballGeometry], ["within", withinGeometry]]) {
        const { material } = embryoSurface(level, { lamps: lamps[on], uniforms: this.skin, on, spacing: 1.4 / n });
        material.envMap = studio;
        const mesh = Object.assign(new THREE.Mesh(shape(n), material), { raycast: () => {} });
        group.add(mesh); made.push({ mesh, material, on });
        yield;
      }
      const plain = new THREE.Group(); plain.visible = false;
      for (const line of [true, false]) plain.add(Object.assign(new THREE.Mesh(made[0].mesh.geometry, plainSurface("ball", this.skin, { spacing: 1.4 / n, line })), { raycast: () => {} }));
      group.add(plain);
      group.visible = false;
      this.group.add(group);
      const dress = { level, group, lamps, made, plain, finish: FINISH[level], rest: null };
      this.dresses.set(level, dress);
      this.tint(dark, dress);
      const [ball, within] = made.map(({ mesh }) => mesh), first = asPlain ? plain.children : [ball];
      yield* shadersOf(this.renderer, first, { scene, camera, toneMapping });
      dress.rest = asPlain ? [ball, within] : [within, ...plain.children];
    }
    return this.dresses.get(level);
  }

  *after(dress, { scene, camera, toneMapping }) {
    const { rest } = dress;
    if (rest) yield* shadersOf(this.renderer, rest, { scene, camera, toneMapping });
    dress.rest = null;
  }

  tint(dark, only = null) {
    for (const dress of only ? [only] : this.dresses.values()) {
      const { sun, back, studio, round } = (dress.light = dress.finish.light[dark ? "dark" : "light"]), [key, fill] = TINTED[dress.level];
      // The yolk within keeps its own colour: the lamp behind, which is cold, falls on it weaker.
      for (const [on, much] of [["ball", 1], ["within", 0.42]]) { const { uKeyColour, uFillColour, uRound } = dress.lamps[on]; uKeyColour.value.set(key).multiplyScalar(sun); uFillColour.value.set(fill).multiplyScalar(back * much); uRound.value = round; }
      for (const { material } of dress.made) { material.envMapIntensity = studio; material.color.set(0xffffff); }
    }
  }

  wear(dress) { if (this.worn) this.worn.group.visible = false; this.worn = dress; if (dress) dress.group.visible = true; }

  /** `much`: how much of it there is, where it gives way to the egg's own cell; `plain`: the page's palette, where only the form is to be seen, and the picture's `size`. */
  before(camera, { sky, view, open, much = 1, plain = null, size = null }) {
    const { worn } = this;
    if (!worn || !this.group.visible) return;
    worn.plain.visible = Boolean(plain); worn.made[0].mesh.visible = !plain;
    if (plain) { worn.made[1].mesh.visible = false; for (const { material } of worn.plain.children) plainColours(material, plain, size); return; }
    for (const { uKey, uFill, uSky } of Object.values(worn.lamps)) {
      uKey.value.copy(inView(LAMPS.key, view)).transformDirection(camera.matrixWorldInverse);
      uFill.value.copy(inView(LAMPS.behind, view)).transformDirection(camera.matrixWorldInverse);
      uSky.value = worn.light.sky / sky;
    }
    worn.made[0].material.opacity = worn.made[0].material.userData.base * much; worn.made[0].material.depthWrite = much > 0.5;
    worn.made[1].mesh.visible = open > 0.002;
  }

  dispose() { for (const { made } of this.dresses.values()) for (const { mesh, material } of made) (mesh.geometry.dispose(), material.dispose()); for (const { plain } of this.dresses.values()) for (const { material } of plain.children) material.dispose(); this.dresses.clear(); this.group.removeFromParent(); }
}
