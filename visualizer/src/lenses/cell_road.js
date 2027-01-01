// One road from the whole body to the molecules (a living cell, cell_living.js: `living=1` in the address). The stops stay as named marks on it; between them
// one may stand anywhere. The wheel, a pinch, the keys and the knob in the Scale card all go along it (core/controls.js, `road`).
//
// The road says where the camera looks from each distance, and nothing of how it is turned: that stays the visitor's. Between two marks the place of the nearer one's picture
// goes on the screen from where it stands in the farther one's to the middle, so that what one goes to never leaves the window.

import * as THREE from "../three.js";
import { ROAD_STYLES } from "./cell_road_styles.js";

const clamp = (value, least, most) => Math.min(most, Math.max(least, value));
const AT = new THREE.Vector3();
const softly = (t) => t * t * t * (t * (6 * t - 15) + 10);

export class Road {
  /** `marks`: { id, target, distance }, in any order; `within`: nearer than this, an aim moved by hand is kept as it is, for there one looks round in the cell. */
  constructor(marks, within = 0) {
    this.marks = [...marks].sort((a, b) => a.distance - b.distance);
    this.within = within;
  }

  /** The end of the road: a little nearer than its last mark. Farther in there is only the inside of one bead. Off the road, by hand, one comes as close as the lens lets. */
  get end() {
    return 0.4 * this.marks[0].distance;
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

const THUMB = 16;

/** Beside which of the card's names each mark of the road stands. The card may name a place that is not on the road (a bacterium's motor): the knob passes it by. */
export const besides = (names, marks) => marks.map(({ id }, k) => (names.includes(id) ? names.indexOf(id) : k));
/** A place counted along one list of rising numbers, counted along another. */
export function counted(place, from, to) {
  if (from.length < 2) return to[0] ?? place;
  let k = 0;
  while (k < from.length - 2 && place > from[k + 1]) k++;
  return to[k] + ((place - from[k]) / (from[k + 1] - from[k])) * (to[k + 1] - to[k]);
}

/**
 * How fast time goes in a living cell (cell_living.js, SPEEDS): a line to choose on, from slow at the left to fast, and its word. The Scale card has one, under the motion's switch, and so has the card of a
 * molecule that was pressed, for with a card open the Scale card is away. It is one setting: each is told of it whichever was moved (`Living.tell`).
 */
export class Pace {
  constructor(lens) {
    this.lens = lens;
    this.element = Object.assign(document.createElement("label"), { className: "rail-speed" });
    this.input = Object.assign(document.createElement("input"), { type: "range", min: 0, step: 1 });
    this.word = document.createElement("span");
    this.element.append(this.word, this.input);
    this.input.setAttribute("aria-label", "Speed");
    this.input.addEventListener("input", () => {
      const { living } = this.lens;
      living.hasten(living.speeds[this.input.value].slower);
    });
  }

  /** Which speed it is: one of those to choose from, or the address's own, which stands at the nearest of them. */
  tell() {
    const { living } = this.lens, { slower, speeds } = living, off = speeds.map((one) => Math.abs(Math.log(one.slower / slower))), nearest = off.indexOf(Math.min(...off)), word = off[nearest] < 0.01 ? speeds[nearest].word : `${slower.toLocaleString("en-US")} times slowed`;
    Object.assign(this.input, { max: speeds.length - 1, value: nearest, disabled: !living.on });
    this.word.textContent = `Speed: ${word}`;
    this.input.setAttribute("aria-valuetext", living.on ? `${word}. ${living.words().split(". ")[0]}` : word);
  }
}

/** The knob beside the names of the Scale card: where one stands on the road. Made once; the card puts it back each time it is written anew, but for while it is held. */
export class RoadKnob {
  constructor(lens) {
    this.lens = lens;
    this.held = false;
    this.beside = null; // where the marks stand among the card's names, once it is laid
    this.input = Object.assign(document.createElement("input"), { type: "range", className: "scale-road", min: 0, step: 0.001 });
    this.input.setAttribute("aria-label", "Zoom");
    this.input.setAttribute("aria-orientation", "vertical");
    const style = Object.assign(document.createElement("style"), { textContent: ROAD_STYLES });
    this.element = document.createElement("span");
    this.element.append(style, this.input);
    this.pace = new Pace(lens);
    for (const input of [this.input, this.pace.input]) {
      input.addEventListener("pointerdown", () => (this.held = true));
      for (const end of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) input.addEventListener(end, () => this.letGo());
    }
    this.input.addEventListener("input", () => {
      const { rig } = this.lens.stage, road = rig.road?.();
      if (road) rig.goTo(road.distanceAt(this.beside ? counted(Number(this.input.value), this.beside, this.beside.map((_, k) => k)) : Number(this.input.value)));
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
    card.querySelector(".rail-motion")?.append(this.pace.element);
    this.pace.tell();
    if (!first?.offsetHeight) return; // folded away: laid when it is opened
    const top = middle(first);
    Object.assign(this.input.style, { top: `${top - THUMB / 2}px`, height: `${middle(last) - top + THUMB}px` });
    this.input.max = names.length - 1;
    this.beside = besides(names.map((name) => name.dataset.stop), this.lens.stage.rig.road?.()?.marks ?? []);
    this.follow();
  }

  /** Where the camera stands. Not while it is held: then it stands where the hand has it. */
  follow() {
    const { rig } = this.lens.stage, road = rig.road?.();
    if (!road || this.held) return;
    const place = road.placeOf(rig.distance), at = (this.beside?.length === road.marks.length ? counted(place, this.beside.map((_, k) => k), this.beside) : place).toFixed(3);
    if (at === this.input.value) return;
    this.input.value = at;
    this.input.setAttribute("aria-valuetext", road.marks[Math.round(place)].label);
  }
}
