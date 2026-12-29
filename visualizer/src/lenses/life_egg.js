// The egg and all it divides into, to the hollow ball: one ball of small triangles in the embryo's skin (life_skin.js), and what is seen where a quarter of it opens.

import * as THREE from "../three.js";
import { makeStudio, makeWetStudio } from "../core/environment.js";
import { shadersOf } from "../core/making.js";
import { FINISH, lampsOf } from "./body_finish.js";
import { LAMPS, TINTED, inView } from "./body_parts.js";
import { ballGeometry, embryoSurface, withinGeometry } from "./life_skin.js";

const STEPS = { standard: 62, high: 110, film: 150 };

export class LifeEgg {
  constructor(renderer, skin) {
    Object.assign(this, { renderer, skin, dresses: new Map(), worn: null });
    this.group = new THREE.Group();
    this.group.rotation.z = -Math.PI / 2; // the animal pole up
  }

  *making(level, { scene, camera, toneMapping, dark }) {
    if (!this.dresses.has(level)) {
      const lamps = lampsOf(), group = new THREE.Group(), n = STEPS[level], studio = level === "standard" ? makeStudio(this.renderer) : makeWetStudio(this.renderer), made = [];
      for (const [on, geometry] of [["ball", ballGeometry(n)], ["within", withinGeometry(n)]]) {
        const { material } = embryoSurface(level, { lamps, uniforms: this.skin, on });
        material.envMap = studio;
        const mesh = Object.assign(new THREE.Mesh(geometry, material), { raycast: () => {} });
        group.add(mesh); made.push({ mesh, material, on });
        yield;
      }
      group.visible = false;
      this.group.add(group);
      const dress = { level, group, lamps, made, finish: FINISH[level], ready: false };
      this.dresses.set(level, dress);
      this.tint(dark, dress);
      yield* shadersOf(this.renderer, made.map(({ mesh }) => mesh), { scene, camera, toneMapping });
      dress.ready = true;
    }
    return this.dresses.get(level);
  }

  tint(dark, only = null) {
    for (const dress of only ? [only] : this.dresses.values()) {
      const { sun, back, studio, round } = (dress.light = dress.finish.light[dark ? "dark" : "light"]), { uKeyColour, uFillColour, uRound } = dress.lamps;
      uKeyColour.value.set(TINTED[dress.level][0]).multiplyScalar(sun); uFillColour.value.set(TINTED[dress.level][1]).multiplyScalar(back); uRound.value = round;
      for (const { material } of dress.made) { material.envMapIntensity = studio; material.color.set(0xffffff); }
    }
  }

  wear(dress) { if (this.worn) this.worn.group.visible = false; this.worn = dress; if (dress) dress.group.visible = true; }

  /** `much`: how much of it there is, where it gives way to the egg's own cell. */
  before(camera, { sky, view, open, much = 1 }) {
    const { worn } = this;
    if (!worn || !this.group.visible) return;
    const { uKey, uFill, uSky } = worn.lamps;
    uKey.value.copy(inView(LAMPS.key, view)).transformDirection(camera.matrixWorldInverse);
    uFill.value.copy(inView(LAMPS.behind, view)).transformDirection(camera.matrixWorldInverse);
    uSky.value = worn.light.sky / sky;
    worn.made[0].material.opacity = worn.made[0].material.userData.base * much; worn.made[0].material.depthWrite = much > 0.5;
    worn.made[1].mesh.visible = open > 0.002;
  }

  dispose() { for (const { made } of this.dresses.values()) for (const { mesh, material } of made) (mesh.geometry.dispose(), material.dispose()); this.dresses.clear(); this.group.removeFromParent(); }
}
