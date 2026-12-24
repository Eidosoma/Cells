// The feeling of being in a liquid, above the Standard quality level (src/core/quality.js): what stands farther off
// takes a little of the liquid's tint, and the ground behind is a quiet gradient, lighter above. It is a look and stands
// for nothing: no liquid, body or current is modelled, so nothing in it moves, and nothing in it has a direction to go.
//
// The haze is three.js's own (`scene.fog`, a part of its ready-made materials), with no shader code of ours. It is let
// onto named surfaces alone (`takes`): everything else in the view is left out of it by name, and a view lets go of it
// (`strength` 0) while any colour in its picture says how much of something there is.
//
// It follows the camera: it begins behind what is looked at, so that this is clear at every stop, and on the farthest side
// of the thing drawn it is `most` and no more.

import * as THREE from "../three.js";

/** The liquid's colours, for every view that wears it: the haze's tint by theme, and the ground behind (page.css, --ground-liquid). */
export const WATER = { tint: { light: "#c3d6dc", dark: "#0b1a21" }, ground: "liquid" };

/** Where the haze is `most` of the way to its tint, as a share of the way from where it begins to where it would be whole (three.js's smooth step, turned round). */
export function shareAt(most) {
  const m = Math.min(1, Math.max(0, most));
  return 0.5 - Math.sin(Math.asin(1 - 2 * m) / 3);
}

/** The depths at which the haze begins and would be whole, so that it is `most` at `to`. With nothing to show, both lie where no scene reaches. */
export function hazeBetween(from, to, most) {
  if (!(most > 0.001) || !(to > from)) return { near: 1e12, far: 2e12 };
  return { near: from, far: from + (to - from) / shareAt(most) };
}

/** The row of a view's level that asks for the liquid, or null; the address's word (`liquid=on`, `liquid=off`) wins over whether the row has it on. */
export function liquidOf(row, asked = null) {
  const liquid = row?.liquid;
  return liquid && (asked === "on" || (asked !== "off" && liquid.on)) ? liquid : null;
}

export class Liquid {
  /** `where()` says, before each picture, where the haze begins and is most, and how strong it is: { from, to, strength }. */
  constructor(stage, where) {
    Object.assign(this, { stage, where });
    this.row = null; // the liquid worn (a level's `liquid`), or null
    this.fog = null;
    this.apart = new Set(); // the materials left out of the haze, for as long as it is worn
    this.place = () => this.follow();
  }

  /** Put on (a level's `liquid`), over the scene under `root`: only the materials `takes` holds are hazed. Null takes it off. */
  wear(row, root, takes = new Set()) {
    if (!row) return this.off();
    const { scene, beforeDraw } = this.stage;
    if (!this.row) {
      this.before = scene.fog ?? null;
      this.fog = new THREE.Fog(0xffffff, 1e12, 2e12);
      beforeDraw?.add(this.place);
    }
    this.row = row;
    this.leaveOut(root, takes);
    this.tint();
    scene.fog = this.fog;
    return undefined;
  }

  /** Every material under `root` that is not in `takes` stands outside the haze: again whenever something was built. */
  leaveOut(root, takes) {
    if (!this.row && !this.fog) return;
    root?.traverse((object) => {
      for (const material of [object.material].flat()) {
        if (!material || material.fog !== true || takes.has(material)) continue;
        material.fog = false;
        this.apart.add(material);
      }
    });
  }

  /** The haze's colour, by the theme: a step darker than the ground's middle, since light is lost on the way through a liquid. */
  tint() {
    if (this.row) this.fog.color.set(this.row.tint[this.stage.palette?.dark ? "dark" : "light"]);
  }

  /** Where the haze lies for the picture about to be drawn. */
  follow() {
    if (!this.row) return;
    const { from, to, strength = 1 } = this.where() || {};
    Object.assign(this.fog, hazeBetween(from, to, this.now.most * strength));
  }

  /** The liquid worn, by the theme: what a row says under `dark` holds in the dark one, over the rest of it. */
  get now() {
    return this.stage.palette?.dark && this.row.dark ? { ...this.row, ...this.row.dark } : this.row;
  }

  off() {
    if (!this.row) return;
    this.row = null;
    this.stage.beforeDraw?.delete(this.place);
    this.stage.scene.fog = this.before;
    for (const material of this.apart) material.fog = true;
    this.apart.clear();
    this.fog = null;
  }
}
