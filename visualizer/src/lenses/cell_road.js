// One road from the whole body to the molecules (a living cell, cell_living.js: `living=1` in the address). The stops stay as named marks on it; between them
// one may stand anywhere. The wheel, a pinch, the keys and the knob in the Scale card all go along it (core/controls.js, `road`).
//
// The road says where the camera looks from each distance, and nothing of how it is turned: that stays the visitor's. Between two marks the place of the nearer one's picture
// goes on the screen from where it stands in the farther one's to the middle, so that what one goes to never leaves the window.

import * as THREE from "../three.js";

const clamp = (value, least, most) => Math.min(most, Math.max(least, value));
const AT = new THREE.Vector3();
const softly = (t) => t * t * t * (t * (6 * t - 15) + 10);

export class Road {
  /** `marks`: { id, target, distance }, in any order; `within`: nearer than this, an aim moved by hand is kept as it is, for there one looks round in the cell. */
  constructor(marks, within = 0) {
    this.marks = [...marks].sort((a, b) => a.distance - b.distance);
    this.within = within;
  }

  /** Between which two marks a distance is, and how far from the nearer to the farther one, 0 to 1, in even steps of its powers. */
  leg(distance) {
    const { marks } = this, last = marks.length - 1;
    let k = 0;
    while (k < last - 1 && distance > marks[k + 1].distance) k++;
    return { k, much: last ? clamp(Math.log(distance / marks[k].distance) / Math.log(marks[k + 1].distance / marks[k].distance), 0, 1) : 0 };
  }

  /** Where the camera looks from here. */
  at(distance, out = new THREE.Vector3()) {
    const { k, much } = this.leg(distance), near = this.marks[k], far = this.marks[k + 1] ?? near;
    return out.copy(far.target).sub(near.target).multiplyScalar((softly(much) * Math.min(distance, far.distance)) / far.distance).add(near.target);
  }

  /** A distance as a place in the list of marks (0: the nearest, 1: the next ...), and the other way round. */
  placeOf(distance) {
    const { k, much } = this.leg(distance);
    return k + much;
  }
  distanceAt(place) {
    const { marks } = this, k = clamp(Math.floor(place), 0, Math.max(0, marks.length - 2)), far = marks[k + 1] ?? marks[k];
    return marks[k].distance * (far.distance / marks[k].distance) ** clamp(place - k, 0, 1);
  }

  /** The mark a distance is nearest to. */
  nearest(distance) {
    return this.marks[Math.round(this.placeOf(distance))].id;
  }

  /** Whether an aim at a distance is on the road, or as good as. */
  holds(target, distance) {
    return this.at(distance, AT).distanceTo(target) < 0.05 * distance;
  }
}

/** How long a flight along the road takes, in milliseconds: the longer the road, the longer, so that one goes evenly in powers of ten. */
export const takes = (from, to) => 850 + 450 * Math.abs(Math.log10(to / from));

const STYLE = `
.scale-road { position: absolute; width: 22px; margin: 0; padding: 0; background: none; -webkit-appearance: none; appearance: none; writing-mode: vertical-lr; direction: ltr; cursor: grab; touch-action: none; }
.scale-road:active { cursor: grabbing; }
.scale-road::-webkit-slider-runnable-track { width: 2px; height: 100%; margin: 0 auto; background: color-mix(in srgb, var(--muted) 45%, transparent); border-radius: 1px; }
.scale-road::-moz-range-track { width: 2px; background: color-mix(in srgb, var(--muted) 45%, transparent); border-radius: 1px; }
.scale-road::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; width: 16px; height: 16px; margin-left: -7px; border: 3px solid var(--bg-raised, #fff); border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 1px var(--fg); }
.scale-road::-moz-range-thumb { width: 10px; height: 10px; border: 3px solid var(--bg-raised, #fff); border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 1px var(--fg); }
.rail.has-road button[data-stop]::before { background: var(--bg-raised, #fff); }
`;
const THUMB = 16;

/** The knob beside the names of the Scale card: where one stands on the road. Made once; the card puts it back each time it is written anew, but for while it is held. */
export class RoadKnob {
  constructor(lens) {
    this.lens = lens;
    this.held = false;
    this.input = Object.assign(document.createElement("input"), { type: "range", className: "scale-road", min: 0, step: 0.001 });
    this.input.setAttribute("aria-label", "Zoom");
    this.input.setAttribute("aria-orientation", "vertical");
    const style = Object.assign(document.createElement("style"), { textContent: STYLE });
    this.element = document.createElement("span");
    this.element.append(style, this.input);
    this.input.addEventListener("pointerdown", () => (this.held = true));
    for (const end of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) this.input.addEventListener(end, () => this.letGo());
    this.input.addEventListener("input", () => {
      const { rig } = this.lens.stage, road = rig.road?.();
      if (road) rig.goTo(road.distanceAt(Number(this.input.value)));
    });
    // An arrow goes a tenth of the way to the next mark; Page Up and Down a mark.
    this.input.addEventListener("keydown", (event) => {
      const step = { ArrowDown: 0.1, ArrowRight: 0.1, ArrowUp: -0.1, ArrowLeft: -0.1, PageDown: 1, PageUp: -1 }[event.key], { rig } = this.lens.stage, road = rig.road?.();
      if (!step || !road) return;
      event.preventDefault();
      event.stopPropagation();
      rig.goTo(road.distanceAt(clamp(road.placeOf(rig.goal ?? rig.distance) + step, 0, road.marks.length - 1)));
    });
  }

  letGo() {
    if (!this.held) return;
    this.held = false;
    this.lens.onChrome?.();
  }

  /** In the card, beside its first and its last name. */
  lay(card) {
    const names = [...card.querySelectorAll("button[data-stop]")], [first, last] = [names[0], names.at(-1)], middle = (name) => name.offsetTop + name.offsetHeight / 2;
    card.classList.add("has-road");
    card.append(this.element);
    if (!first?.offsetHeight) return; // folded away: laid when it is opened
    const top = middle(first), dot = 20; // where the names' dots stand (styles.js, .rail button)
    Object.assign(this.input.style, { left: `${dot - 11}px`, top: `${top - THUMB / 2}px`, height: `${middle(last) - top + THUMB}px` });
    this.input.max = names.length - 1;
    this.follow();
  }

  /** Where the camera stands. Not while it is held: then it stands where the hand has it. */
  follow() {
    const { rig } = this.lens.stage, road = rig.road?.();
    if (!road || this.held) return;
    const place = road.placeOf(rig.distance).toFixed(3);
    if (place === this.input.value) return;
    this.input.value = place;
    this.input.setAttribute("aria-valuetext", road.marks[Math.round(place)].label);
  }
}
