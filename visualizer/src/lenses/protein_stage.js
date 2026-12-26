// The close-up of the Protein atlas: a protein or a unit that is chosen comes forward out of its place, large and lit, in a
// piece of its own membrane, with its family small beside it (proteins.js, closeUp).
//
// It is given one form at a time (ShelvesView.formOf, ProteinLens.formOfUnit) and draws that and no more:
//   { id, name, group, perNm, reach: { top, bottom, radius }, other, sits, standing, basis, said, family: [{ id, name }] }
// `reach` is in nanometres from the middle of its membrane, `other` the height of a second one's middle, where it goes through two. What is said under it is the form's own words; the one sentence
// of ours is on the lipids, which are a drawing.
//
// The pieces, each small:
//   Turntable   the hand turns the body under a camera that stands still; the camera the picture was seen from is kept as it was
//   Behind      the picture it came out of, drawn once, copied by the browser and blurred under the canvas: it costs no frame
//   bilayer     the lipids round the body, one draw; they grow outward from it, and are cut open towards the visitor
//   ProteinStage  which body stands where, its words, and how it comes and goes
//
// While it stands in front, the picture behind is hidden and answers a pointer with the close-up instead; when that picture is
// taken out of the scene (another tab, another species), everything is given back in the same moment. Nothing is drawn at rest.

import * as THREE from "../three.js";
import { OrbitRig } from "../core/controls.js";
import { focalOf } from "../core/focal.js";
import { seeded } from "./parts/geometry.js";
import { barLength, h } from "../ui/dom.js";
import { SHEET } from "./protein_parts.js";
import { matter, painted, stands } from "./proteins_levels.js";

const HALF = SHEET / 2;
const COMING = 460, GOING = 300, TRADING = 420; // milliseconds: out of its place, back into it, and one of the family for another
const VIEW = { azimuth: 0.42, polar: 1.22 }; // how it stands when it has come: a little turned, and seen a little from above,
const UNDER = 1.62; //                          or from as low as its membrane where it hangs beneath one
const NEARER = 0.3; // how near the family stands, as a share of the body's own distance: in front of it, whatever the zoom
const FAMILY = 8, PLACE = 84; // how many of its family stand beside it at most, and how many of the page's pixels each needs
const NARROW = 760; // (the page's own bound: ui/styles.js)
const OPENED = globalThis.location?.search ?? ""; // the address the page was opened with; it writes others as it goes
const ease = (t) => (t >= 1 ? 1 : 1 - (1 - Math.max(0, t)) ** 3);
const mix = (a, b, t) => a + (b - a) * t;

// ---------------------------------------------------------------- turning

/**
 * The hand on the body. The camera stands at the origin and looks along -z, and what is looked at turns, so that the light, the
 * family and the membrane's open side stay with the visitor. It takes the stage's own rig's place while the close-up is open;
 * a view that the picture behind asks for meanwhile is the rig's behind, which stands there when the close-up is gone.
 */
export class Turntable extends OrbitRig {
  constructor(under, onChange) {
    super(under.camera, under.element, onChange);
    this.under = under;
    this.instant = under.instant;
    under.enabled = false;
    if (under.flight) under.setView(under.flight.to);
    this.apply();
  }

  apply() {
    const { limits, camera } = this;
    this.polar = Math.min(limits.maxPolar, Math.max(limits.minPolar, this.polar));
    this.distance = Math.min(limits.maxDistance, Math.max(limits.minDistance, this.distance));
    this.target.clampLength(0, 0.6 * limits.maxDistance);
    camera.position.set(0, 0, 0);
    camera.quaternion.identity();
    Object.assign(camera, { near: this.distance / 60, far: this.distance * 8 });
    camera.updateProjectionMatrix();
  }

  flyTo(view) {
    this.setView(view);
  }

  setView(view) {
    this.under.setView(view);
    this.apply();
  }

  dispose() {
    super.dispose();
    this.under.enabled = true;
    this.under.apply();
  }
}

// ---------------------------------------------------------------- what lies behind

/** What the canvas shows now, copied by the browser at a share of its size, and blurred there, once. In the same task as the draw, as core/cover.js. */
function copyOf(canvas, share, name, filter = "none") {
  const copy = h("canvas", { class: `closeup-behind ${name}`, "aria-hidden": "true" });
  copy.width = Math.max(1, Math.round(canvas.width * share));
  copy.height = Math.max(1, Math.round(canvas.height * share));
  const pen = copy.getContext("2d");
  if (!pen) return null;
  Object.assign(pen, { imageSmoothingQuality: "high", filter });
  pen.drawImage(canvas, 0, 0, copy.width, copy.height);
  return copy;
}

const PALE = 0.34; // how much of the picture behind is left when it has stepped back

/** A copy let go, and its memory with it. */
const drop = (copy) => copy && (copy.remove(), (copy.width = copy.height = 0));

/** The picture the body came out of: sharp as it leaves and as it comes back, soft and pale while it stands in front. */
class Behind {
  constructor(canvas) {
    this.canvas = canvas;
  }

  /** The canvas as it is now, just drawn: a pixel to each of the page's, which is a quarter of it on a dense screen. */
  take() {
    this.clear();
    this.sharp = copyOf(this.canvas, Math.min(1, this.canvas.offsetWidth / this.canvas.width) || 1, "is-sharp");
    this.soft = copyOf(this.canvas, 1 / 6, "is-soft", "blur(2.7px)");
    this.canvas.before(...[this.sharp, this.soft].filter(Boolean));
  }

  /** How far it has stepped back, 0 to 1. Fully back, the sharp copy is let go, unless it is to come forward again (`returns`). */
  back(share, returns = false) {
    if (this.sharp) this.sharp.style.opacity = String(1 - share);
    if (this.soft) this.soft.style.opacity = String(PALE * share);
    if (share >= 1 && !returns) this.sharp = drop(this.sharp) && null;
  }

  clear() {
    drop(this.sharp);
    drop(this.soft);
    this.sharp = this.soft = null;
  }
}

// ---------------------------------------------------------------- the membrane

const APART = 0.86; // nanometres between lipids of one leaflet: 0.64 nm² each, a fluid bilayer's (Nagle & Tristram-Nagle 2000)
const HEAD = 0.36;

// How finely a lipid is drawn, by how many a piece of membrane holds: the more, the smaller each stands in the picture.
const FINE = [{ most: 700, round: [14, 9], along: 6, about: 5 }, { most: 1500, round: [8, 6], along: 3, about: 4 }, { most: Infinity, round: [7, 5], along: 2, about: 3 }];

/** One lipid, its head up and its two tails down to the middle of the sheet, as finely as `count` of them allow. */
const lipids = new Map();
function lipidShape(count) {
  const fine = FINE.find(({ most }) => count < most), { round, along, about } = fine;
  if (lipids.has(fine)) return lipids.get(fine);
  const parts = [new THREE.SphereGeometry(HEAD, ...round).translate(0, HALF - HEAD, 0)];
  for (const side of [-1, 1]) {
    const bend = [[0.06, HALF - 0.62], [0.2, HALF - 1.0], [0.16, HALF - 1.5], [0.25, 0.1]].map(([x, y], at) => new THREE.Vector3(side * x, y, at === 2 ? side * 0.07 : 0));
    parts.push(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(bend), along, 0.115, about));
  }
  const at = { position: [], normal: [], color: [] }, index = [];
  parts.forEach((part, which) => {
    const from = at.position.length / 3, { position, normal } = part.attributes;
    at.position.push(...position.array);
    at.normal.push(...normal.array);
    // Darker towards the middle of the sheet, where little light comes.
    for (let i = 0; i < position.count; i++) at.color.push(...Array(3).fill(which ? 0.74 + 0.2 * (position.getY(i) / HALF) : 1));
    index.push(...Array.from(part.index.array, (value) => value + from));
    part.dispose();
  });
  const shape = new THREE.BufferGeometry();
  for (const [name, values] of Object.entries(at)) shape.setAttribute(name, new THREE.Float32BufferAttribute(values, 3));
  shape.setIndex(index);
  lipids.set(fine, shape);
  return shape;
}

/**
 * Where the lipids of a round piece of membrane stand: on a lattice of `APART`, each a little off it, none nearer the middle than
 * `hole`. It is cut before the visitor, so that the lipids are seen from the side: at `front`, or, round a body that goes through it
 * (`hole`), beside the body and opening towards the visitor. The nearest come first, so that a sheet grows outward by drawing more
 * of them. Each is [x, z, turn, lean, face]: `face` 1 for the leaflet above, -1 for the one below.
 */
export function lipidPlaces({ hole = 0, radius, front = radius, seed = 7 }) {
  const random = seeded(seed), out = [], rise = (APART * Math.sqrt(3)) / 2, rows = Math.ceil(radius / rise);
  for (const face of [1, -1]) for (let row = -rows; row <= rows; row++) for (let at = -rows - 1; at <= rows + 1; at++) {
    const x = (at + (row & 1) / 2 + (face < 0 ? 0.33 : 0)) * APART + (random() - 0.5) * 0.24, z = (row + (face < 0 ? 0.3 : 0)) * rise + (random() - 0.5) * 0.24;
    const turn = random() * Math.PI * 2, lean = (random() - 0.5) * 0.3, off = Math.hypot(x, z);
    if (off > radius || off < hole || z > (hole ? 0.16 * Math.max(0, Math.abs(x) - hole) - 0.1 : front)) continue;
    out.push([x, z, turn, lean, face]);
  }
  return out.sort((a, b) => Math.hypot(a[0], a[1]) - Math.hypot(b[0], b[1]));
}

/** The widest a form is within a membrane's oily middle, `at` its height, in nanometres: the lipids stand clear of it. 0 where it holds nothing there. */
export function widthIn(form, at = 0) {
  const place = new THREE.Matrix4(), low = at - (HALF - 0.5), high = at + (HALF - 0.5), scale = 1 / form.perNm;
  let most = 0, x = 0, z = 0;
  const reach = (px, pz) => {
    const far = px * px + pz * pz;
    if (far > most) (most = far), (x = px), (z = pz);
  };
  form.group.updateMatrixWorld(true);
  const home = form.group.matrixWorld.clone().invert();
  form.group.traverse((mesh) => {
    if (!mesh.isMesh) return;
    const { index, attributes: { position } } = mesh.geometry, corners = index?.array, count = index ? index.count : position.count, points = new Float64Array(3 * position.count);
    for (let copy = 0; copy < (mesh.isInstancedMesh ? mesh.count : 1); copy++) {
      if (mesh.isInstancedMesh) mesh.getMatrixAt(copy, place);
      else place.identity();
      const m = place.premultiply(mesh.matrixWorld).premultiply(home).elements;
      for (let k = 0, o = 0; k < position.count; k++, o += 3) {
        const px = position.getX(k), py = position.getY(k), pz = position.getZ(k);
        for (let row = 0; row < 3; row++) points[o + row] = (m[row] * px + m[4 + row] * py + m[8 + row] * pz + m[12 + row]) * scale;
      }
      // Each edge of a face as far as it lies between the heads: the widest place is at one of its ends there.
      for (let k = 0; k < count; k++) {
        const next = k % 3 === 2 ? k - 2 : k + 1, a = 3 * (corners ? corners[k] : k), b = 3 * (corners ? corners[next] : next), ay = points[a + 1], by = points[b + 1];
        if ((ay < low && by < low) || (ay > high && by > high)) continue;
        const ax = points[a], az = points[a + 2], along = points[b] - ax, rise = by - ay, deep = points[b + 2] - az;
        for (const end of [low, high]) {
          const share = rise ? Math.max(0, Math.min(1, (end - ay) / rise)) : 0;
          reach(ax + along * share, az + deep * share);
        }
      }
    }
  });
  return Math.hypot(x, z);
}

// ---------------------------------------------------------------- the close-up

/** What a form holds of its own let go: every surface, and every shape that is not shared (`userData.shared`). */
export function letGo(form) {
  if (!form) return;
  if (form.dispose) return form.dispose();
  form.group.removeFromParent();
  form.group.traverse((object) => {
    if (object.geometry && !object.geometry.userData.shared) object.geometry.dispose();
    for (const material of [object.material].flat()) if (material && !material.userData.shared) material.dispose();
  });
}

/** Which shapes a form is drawn with, to tell a finer form from the same again. */
const shapesOf = ({ group }) => {
  const out = [];
  group.traverse((object) => object.geometry && out.push(object.geometry.uuid));
  return out.join();
};

/** What a unit is by the law inventory, in the words of the page's legend. */
const STANDING = { assigned: "Assigned in source", candidate: "Candidate", generic: "Generic" };
const NEAR = "The membrane is a drawing: how near it stands to one is not known.";
/** What the bar measures where a stand-in or a schematic is drawn, which has no size of its own. */
const STANDS_IN = "The bar is the membrane's: what stands for this unit has no size of its own. The lipids are a drawing.";
/** Where it sits, where the picture it came from has no words of its own for that; and what is said of the lipids drawn. */
const SITS = { in: ["It goes through its membrane.", "The lipids are a drawing."], outside: ["It is outside its membrane.", NEAR], inside: ["It is inside its membrane.", NEAR], "not known": [] };

/** The words under the body, in their order: what the form says of its shape, where it sits (`where`), how that is known, and what of the picture is only drawn. */
export function wordsOf(form, where = null) {
  const [sits, drawing] = SITS[form.sits] || [];
  return [form.said, where ?? sits, form.basis, ["candidate", "generic"].includes(form.standing) ? STANDS_IN : drawing].filter(Boolean).map((text) => (/[.!?]$/.test(text) ? text : `${text}.`)).join(" ");
}

/**
 * Who stands beside it: the ones that stood there, where they are its family too, each in its own place, with the one it took the place
 * of in the place it left; else the first of its family. `most` of them, and no more than there are.
 */
export function besideOf(form, before, left, most) {
  const family = new Map(form.family.map((member) => [member.id, member]));
  const kept = before.map((member) => (member.id === form.id ? left : member)).filter((member) => member && family.has(member.id));
  const stay = kept.length === before.length ? new Set(kept.map((member) => member.id)) : new Set();
  return [...[...stay].map((id) => family.get(id)), ...form.family.filter((member) => !stay.has(member.id))].slice(0, most);
}

export class ProteinStage {
  constructor(lens) {
    this.lens = lens;
    this.stage = lens.stage;
    this.id = null; // what stands in front, or is on its way; null when nothing is to
    this.asked = 0; // one more with each choice: what arrives for an older one is let go
    this.up = false; // whether the close-up is drawn, in the picture's place
    this.items = new Map(); // id -> { form, holder, inner, slot (null for the body itself), from, t, ms }
    this.beside = []; // the family's members that stand beside it, in their places
    this.share = 0; // how far the picture behind has stepped back
    this.middle = new THREE.Vector3(); // where the body stands
    this.across = 1; // and how far round it its piece of membrane reaches
    this.group = new THREE.Group();
    this.sheet = new THREE.Group(); // its piece of membrane
    this.group.add(this.sheet);
    this.behind = new Behind(this.stage.renderer.domElement);
    this.ray = new THREE.Vector3();
    this.gone = () => this.leave();
    this.build();
  }

  /** The words and the family's names: a block of the page under the body, whose windows the family is drawn into. */
  build() {
    const frame = this.lens.labels.container.parentNode?.parentNode;
    this.frame = frame;
    this.bar = h("span", { class: "closeup-bar" });
    this.length = h("span", { class: "closeup-length" });
    this.name = h("h3", { class: "closeup-name" });
    this.said = h("p", { class: "closeup-said" });
    this.members = h("div", { class: "closeup-members", role: "group" });
    this.head = h("p", { class: "closeup-head" });
    this.family = h("div", { class: "closeup-family" }, this.head, this.members);
    this.box = h("section", { class: "closeup", hidden: true, "aria-label": "The one chosen, close up" }, h("p", { class: "closeup-scale" }, this.bar, this.length), this.name, this.said, this.family);
    frame?.append(h("style", {}, CLOSEUP_CSS), this.box);
    this.watch = typeof ResizeObserver === "function" ? new ResizeObserver(() => this.room && ((this.room.key = null), this.stage.invalidate())) : null;
  }

  // ------------------------------------------------------------ coming and going

  /**
   * One protein or unit is chosen: it comes forward. Chosen again it stays; chosen in the place of another it takes its place.
   * It is put back when it is no longer the one chosen (`tick`), however that came about.
   */
  show(id) {
    if (!id || id === this.id || this.waved(id)) return;
    this.id = id;
    // The picture as the visitor sees it now, before the panel opens and moves it.
    if (!this.up) this.insets = { ...this.stage.insets };
    this.bring(id, ++this.asked);
  }

  /**
   * The address the page is opened with, where it chooses a protein, shows it where it stands, as it always has, unless it says
   * `close=1` too. The same one chosen afterwards comes forward, unless it is the page that chooses it again, on shelves laid out anew.
   */
  waved(id) {
    const { lens } = this, query = this.query === undefined ? (this.query = new URLSearchParams(OPENED)) : null;
    const named = query?.get("select"), on = [lens.mounted, lens.page];
    if (named && query.get("close") !== "1" && (named === id || lens.ownKey?.(named) === id)) this.wave = { id, on };
    else if (!this.wave || this.wave.id !== id || on.every((thing, at) => thing === this.wave.on[at])) this.wave = null;
    else this.wave.on = on;
    return Boolean(this.wave);
  }

  /** The form of a protein (`own:…`) or a unit, light or fine; null where there is none. */
  async formOf(id, fine) {
    const { lens } = this;
    const form = await (lens.nodes.has(id) ? lens.formOfUnit?.(id, { fine }) : lens.mounted?.formOf?.(id, { fine }));
    return form ? Object.assign(form, { fine }) : null;
  }

  /** What is chosen in the picture behind. */
  get chosen() {
    const { lens } = this;
    return lens.mounted ? lens.mounted.selected : lens.selected;
  }

  /** The light form as soon as there is one, then the family, then the fine one in its place. */
  async bring(id, asked) {
    const late = () => asked !== this.asked || !this.lens.active;
    const form = this.items.get(id)?.form || (await this.formOf(id, false).catch((error) => console.warn(`no close-up of ${id}`, error)));
    if (late() || !form || this.chosen !== id) {
      if (!this.items.has(id)) letGo(form);
      if (late()) return;
      if (this.up) this.back(); // the one that stands there is no longer the one chosen
      this.id = null;
      return;
    }
    this.put(form);
    await this.landed();
    await this.gather();
    if (late()) return;
    const fine = await this.formOf(id, true).catch(() => null);
    if (late() || !fine) letGo(fine);
    else this.replace(fine, shapesOf(fine) !== shapesOf(form));
  }

  /** Those of its family that are to stand beside it and do not yet, one after the other. */
  async gather() {
    const { asked } = this;
    for (const { id } of this.beside) {
      if (this.items.has(id)) continue;
      const small = await this.formOf(id, false).catch(() => null), at = this.beside.findIndex((member) => member.id === id);
      if (asked !== this.asked || at < 0 || !small || this.items.has(id)) letGo(small);
      else this.add(small, at, 260);
      if (asked !== this.asked) return;
    }
  }

  /** Settles once nothing is on its way any more and the browser is idle, or at once with less motion. */
  landed() {
    this.waiting?.();
    if (this.instant) return Promise.resolve();
    return new Promise((resolve) => (this.waiting = resolve)).then(() => new Promise((resolve) => (globalThis.requestIdleCallback ? requestIdleCallback(resolve, { timeout: 500 }) : setTimeout(resolve))));
  }

  get instant() {
    return Boolean(this.stage.rig.instant || this.stage.reducedMotion);
  }

  /** A form set before the visitor: the first, out of its place in the picture; or one of the family, out of its place beside it. */
  put(form) {
    const before = this.main;
    if (!this.up) this.take();
    this.seat(form, before && { id: before.form.id });
    // The one it took the place of goes to the place it left, if it is of the family.
    if (before && before.form.id !== form.id && this.items.has(before.form.id)) this.move(before, this.beside.findIndex((member) => member.id === before.form.id), TRADING);
    const item = this.items.get(form.id) || this.add(form, null, COMING, this.start(form));
    if (item.slot !== null || item.to) this.move(item, null, TRADING); // out of its place beside, or asked for again on its way back
    this.id = form.id;
    this.coming = true;
    this.box.hidden = false;
    this.say(form);
    this.lay(form);
    this.room = null;
    this.stage.invalidate();
  }

  /** The body that stands in the middle, or null. */
  get main() {
    return [...this.items.values()].find((item) => item.slot === null) || null;
  }

  /** Who of its family stands beside it, as many as have a place there; those that do no longer are let go. */
  seat(form, left = null) {
    const { sides } = this;
    this.places = Math.max(2, Math.min(FAMILY, Math.floor((sides.right - sides.left) / PLACE)));
    this.beside = besideOf(form, this.beside, left, this.places);
    const stay = new Set([form.id, ...this.beside.map((member) => member.id)]);
    for (const [id, item] of this.items) if (!stay.has(id)) this.remove(id, item);
  }

  /** Where its room begins and ends across the page: between the cards and the panel. */
  get sides() {
    const { width, insets, cardsLeft } = this.stage, narrow = width < NARROW;
    return { left: narrow ? 12 : (width < 1100 ? 0 : cardsLeft || 0) + 20, right: width - (narrow ? 12 : (insets?.right || 0) + 20) };
  }

  /** A form added to what is drawn: `slot` its place beside the body, or null for the body itself; it grows out of `from`, or out of nothing. */
  add(form, slot, ms, from = null) {
    const holder = new THREE.Group(), inner = new THREE.Group();
    this.stand(form);
    inner.add(form.group);
    holder.add(inner);
    holder.userData.pick = form.id;
    this.group.add(holder);
    const item = { form, holder, inner, slot, from, t: this.instant ? 1 : 0, ms };
    this.items.set(form.id, item);
    this.stage.invalidate();
    return item;
  }

  /** A form at the close-up's one scale, a unit to the nanometre; it throws a shadow and takes one, as its matter does where it is of one of the tab's kinds. */
  stand({ group, perNm }) {
    group.scale.setScalar(1 / perNm);
    group.traverse((object) => object.isMesh && (object.material.userData.matter ? stands(object) : (object.castShadow = object.receiveShadow = !object.material.transparent)));
  }

  remove(id, item) {
    item.holder.removeFromParent();
    letGo(item.form);
    this.items.delete(id);
  }

  /** On its way from where it is to another place. */
  move(item, slot, ms) {
    Object.assign(item, { from: item.pose || null, to: null, slot, t: this.instant ? 1 : 0, ms });
  }

  /** The fine form in the light one's place. While it stands still the light one fades off it; the browser holds that copy. */
  replace(form, fade = true) {
    const item = this.items.get(form.id), { canvas } = this.stage;
    const fades = fade && !this.instant && item.t >= 1 && !this.stage.rig.pointers?.size;
    let copy = null;
    if (fades) {
      this.stage.draw();
      copy = copyOf(canvas, 1, "is-old");
      if (copy) canvas.after(copy);
    }
    item.form.group.removeFromParent();
    letGo(item.form);
    item.form = form;
    this.stand(form);
    item.inner.add(form.group);
    if (item.slot === null) this.said.textContent = this.words(form);
    this.turned = null;
    this.stage.invalidate();
    if (!copy) return;
    copy.getBoundingClientRect();
    copy.style.opacity = "0";
    setTimeout(() => drop(copy), 300);
  }

  /** The picture's place taken: its last look copied, then hidden, and its rig, its light and its pointer the close-up's. */
  take() {
    const { stage, lens } = this;
    this.roots = lens.pickRoots;
    lens.mounted?.arrive?.();
    const rig = (this.rig = new Turntable(stage.rig, () => stage.invalidate()));
    this.share = 0;
    this.look();
    for (const root of this.roots) {
      // The picture answers a ray with what stands before it (Stage.pick asks a thing that answers in its own way even while it is hidden).
      root.raycast = (raycaster, hits) => (raycaster.intersectObjects([...this.items.values()].map((item) => item.holder).concat(this.sheet), true, hits), false);
      root.addEventListener("removed", this.gone);
    }
    stage.rig = rig;
    Object.assign(rig, { limits: { minDistance: 1, maxDistance: 1e4, minPolar: 0.06, maxPolar: Math.PI - 0.06 } });
    stage.scene.add(this.group);
    this.light(true);
    this.stopTick = stage.onTick((dt) => this.tick(dt));
    this.stopPalette = stage.onPalette(() => this.renew());
    this.watch?.observe(this.box);
    this.up = true;
    this.frame?.classList.add("has-closeup");
  }

  /**
   * The tab's light and its shadows (proteins_levels.js, ProteinFinery) are the lens's own: over the one body while it stands in front,
   * and over the picture behind again when it is gone.
   */
  light(near) {
    const { finery } = this.lens;
    delete finery.seen;
    delete finery.scene;
    if (near) {
      const { middle } = this;
      finery.seen = () => ({ target: middle, radius: this.across });
      finery.scene = () => new THREE.Box3().setFromCenterAndSize(middle, new THREE.Vector3().setScalar(2 * this.across));
    }
    if (finery.row) finery.fit();
  }

  /**
   * The picture behind drawn once from where it is seen, and copied; `insets` as they were when it was seen last. Its ring round
   * the one chosen is left out while that one stands in front.
   */
  look(insets = this.insets) {
    const { stage, rig, group, lens } = this, { insets: now } = stage, ours = group.visible;
    const rings = this.id === null ? [] : [lens.ring, lens.mounted?.ring].filter((ring) => ring?.visible);
    for (const ring of rings) ring.visible = false;
    const show = (picture) => {
      for (const root of this.roots) root.visible = picture;
      group.visible = !picture && ours;
      if (this.up) this.light(!picture);
      stage.insets = picture ? insets : now;
      stage.applyInsets();
      (picture ? rig.under : rig).apply();
    };
    show(true);
    this.home = this.markerOf(this.id ?? this.last);
    stage.draw();
    this.behind.take();
    this.behind.back(this.share, this.id === null);
    for (const ring of rings) ring.visible = true;
    show(false);
  }

  /** Where the one chosen stands in the picture behind, in the page's pixels, and how far it reaches there; null where nothing is drawn for it. */
  markerOf(id) {
    const { lens, stage } = this, node = lens.mounted ? lens.mounted.nodeOf?.(id) : lens.nodes?.get(id);
    const at = node && (node.group?.position || node.position);
    if (!at) return null;
    const { camera } = stage;
    camera.updateMatrixWorld();
    const point = stage.project(at, new THREE.Vector3()), depth = -at.clone().applyMatrix4(camera.matrixWorldInverse).z;
    return point.z < 1 && depth > 0 ? { x: point.x, y: point.y, wide: ((node.radius ?? node.reach?.radius ?? 1) * focalOf(camera, stage.height)) / depth } : null;
  }

  /** Where a body comes from and goes back to: its marker's place, as large as its marker. */
  start(form) {
    const { home } = this;
    return home && { x: home.x, y: home.y, k: Math.max(2, home.wide) / Math.max(form.reach.radius, 0.1), f: 1, mid: (form.reach.top + form.reach.bottom) / 2 };
  }

  /** It is no longer the one chosen: back into its place, and the picture stands there again. */
  back() {
    this.last = this.id;
    this.id = null;
    this.asked += 1;
    this.coming = false;
    if (this.instant) return this.leave();
    this.look(this.stage.insets);
    const item = this.main;
    for (const [id, other] of this.items) if (other !== item) this.remove(id, other);
    if (item) Object.assign(item, { from: item.pose, to: this.start(item.form) || { ...item.pose, k: 0.3 * item.pose.k }, t: 0, ms: GOING });
    this.box.hidden = true;
  }

  /** Everything given back, at once: also when the picture behind is taken out of the scene under it. */
  leave() {
    if (!this.up) return;
    const { stage } = this;
    this.up = false;
    this.id = null;
    this.asked += 1;
    this.stopTick();
    this.stopPalette();
    this.watch?.disconnect();
    for (const root of this.roots) {
      root.removeEventListener("removed", this.gone);
      delete root.raycast;
      root.visible = true;
    }
    this.rig.dispose();
    stage.rig = this.rig.under;
    this.light(false);
    this.group.removeFromParent();
    for (const [id, item] of this.items) this.remove(id, item);
    this.clearSheet();
    this.behind.clear();
    this.beside = [];
    this.members.replaceChildren();
    this.box.hidden = true;
    this.frame?.classList.remove("has-closeup");
    this.waiting?.();
    this.waiting = this.room = this.turned = this.home = null;
    stage.invalidate();
  }

  /** Another theme: the picture behind and every form in its colours. */
  renew() {
    this.repaint();
    this.look(this.stage.insets);
    const { asked } = this;
    for (const [id, { form }] of this.items) this.formOf(id, form.fine).then((again) => (again && asked === this.asked && this.items.has(id) ? this.replace(again, false) : letGo(again)));
  }

  // ------------------------------------------------------------ the membrane

  /** The membranes a form stands at, by the height of their middles: its own at 0, and the other one of a channel through two; none where its side is not known. */
  membranesOf(form) {
    if (form.sits === "not known") return [];
    const hue = { er: "bioEr", mitochondria: "bioMito" }[this.lens.nodes.get(form.id)?.entity.district] || "bioMembrane";
    return [0, form.other ?? null].filter((at) => at !== null).map((at) => ({ at, hue }));
  }

  /** Its piece of membrane laid round a body: cut before the visitor just clear of one that stands on it or hangs under it, and beside one that goes through it. */
  lay(form) {
    this.clearSheet();
    const { reach } = form, radius = reach.radius + 5.2, extent = { sits: form.sits, low: reach.bottom, high: reach.top, body: reach.radius, sheets: [] };
    for (const { at, hue } of this.membranesOf(form)) {
      const wide = form.sits === "in" ? widthIn(form, at) : 0, hole = wide && wide + 0.3, front = hole ? 0.16 * (radius - hole) : reach.radius + 0.5;
      const places = lipidPlaces({ hole, radius, front, seed: 7 + at }), set = new THREE.Object3D();
      this.skin ??= matter("structure", { vertexColors: true });
      const mesh = new THREE.InstancedMesh(lipidShape(places.length), this.skin, places.length);
      places.forEach(([x, z, turn, lean, face], index) => {
        set.position.set(x, at, z);
        set.rotation.set(face < 0 ? Math.PI + lean : lean, turn, 0, "XYZ");
        set.updateMatrix();
        mesh.setMatrixAt(index, set.matrix);
      });
      mesh.userData = { hue, whole: places.length, pick: form.id };
      mesh.frustumCulled = false;
      mesh.count = 0;
      this.sheet.add(stands(mesh));
      mesh.castShadow = true;
      extent.sheets.push({ at, front });
    }
    const all = [extent.low, extent.high, ...extent.sheets.flatMap(({ at }) => [at - HALF, at + HALF])];
    // It turns about its middle; how high and low it reaches is as it is first seen (`fit`).
    Object.assign(extent, { radius: extent.sheets.length ? radius : reach.radius, mid: (Math.min(...all) + Math.max(...all)) / 2 });
    Object.assign(this, { extent, grown: this.instant ? 1 : 0 });
    this.repaint();
  }

  /** How far what is laid reaches up and down the picture as it stands when it has come, in nanometres from its middle. */
  fit() {
    const { low, high, body, radius, sheets, mid } = this.extent, up = Math.sin(this.polar), lean = Math.cos(this.polar), out = Math.abs(lean);
    const tops = [(high - mid) * up + body * out], feet = [(low - mid) * up - body * out];
    for (const { at, front } of sheets) {
      tops.push((at + HALF - mid) * up + Math.max(radius * lean, -front * lean));
      feet.push((at - HALF - mid) * up + Math.min(radius * lean, -front * lean));
    }
    return { top: Math.max(...tops), foot: Math.min(...feet) };
  }

  /** From how high it is first seen. */
  get polar() {
    return this.extent.sits === "inside" ? UNDER : VIEW.polar;
  }

  clearSheet() {
    for (const mesh of [...this.sheet.children]) {
      mesh.removeFromParent();
      mesh.dispose();
    }
  }

  /** The lipids in the colours of the page's theme, each a shade off its neighbours. */
  repaint() {
    const { palette } = this.stage, dark = Boolean(palette.dark);
    if (this.skin) painted(this.skin, WHITE, dark);
    for (const mesh of this.sheet.children) {
      const base = new THREE.Color(palette[mesh.userData.hue] || palette.bioMembrane), random = seeded(5), tint = new THREE.Color();
      for (let at = 0; at < mesh.count || at < mesh.userData.whole; at++) mesh.setColorAt(at, tint.copy(base).lerp(dark ? BLACK : WHITE, (dark ? 0.3 : 0.18) + 0.16 * random()));
      mesh.instanceColor.needsUpdate = true;
    }
    this.stage.invalidate();
  }

  // ------------------------------------------------------------ the words, the room and the family's places

  say(form) {
    const more = form.family.length - this.beside.length, held = this.frame?.getRootNode().activeElement;
    // Several of one name (a family's predicted proteins) are told apart by their identifiers.
    const alike = ({ id, name }) => (form.name === name && form.id !== id) || form.family.some((other) => other.id !== id && other.name === name);
    this.name.replaceChildren(alike(form) ? `${form.name} · ${form.id.split(":").at(-1)}` : form.name, form.standing ? h("span", { class: "closeup-standing" }, STANDING[form.standing] || form.standing) : "");
    this.said.textContent = this.words(form);
    this.family.hidden = !this.beside.length;
    // (Among the units some are stand-ins, which have no size to be at a scale.)
    this.head.textContent = `Others of its ${this.kin(form)}, smaller${this.lens.nodes.has(form.id) ? "" : ", all at one scale"}`;
    this.members.setAttribute("aria-label", this.head.textContent);
    // Each place's button is kept while the ones in it change, so that the keyboard stays where it was.
    const buttons = this.beside.map(({ id, name }, at) => {
      const button = this.members.children[at]?.dataset.id ? this.members.children[at] : h("button", { type: "button", onclick: (event) => this.lens.choose(event.currentTarget.dataset.id) }, h("span", { class: "closeup-window" }), h("span", { class: "closeup-member" }));
      button.dataset.id = id;
      button.title = alike({ id, name }) ? `${name} · ${id.split(":").at(-1)}` : name;
      button.lastChild.textContent = alike({ id, name }) ? `…${id.slice(-6)}` : name;
      return button;
    });
    this.members.replaceChildren(...buttons, more > 0 ? h("button", { class: "closeup-more", type: "button", onclick: () => this.lens.escape?.() || this.lens.choose(null) }, `and ${more.toLocaleString("en-US")} more`) : "");
    if (held && this.members.contains(held)) held.focus({ preventScroll: true });
  }

  /** Its words. A protein's side is in those of the picture it came from ("It spans the cell membrane"), as its panel has it; a unit's form says all there is. */
  words(form) {
    const { mounted, nodes } = this.lens, item = mounted?.shelves.get(form.id), where = item && mounted.shelves.where(item.side, item.shelf);
    return wordsOf(form, nodes.has(form.id) ? "" : where ? `It ${where}.` : undefined);
  }

  /** What those beside it are to it: a family where the catalogue has them under one, else a group (one district's, a gathering of families of one). */
  kin({ id }) {
    const under = this.lens.mounted?.shelves.get(id)?.under;
    return under?.type === "f" && !under.holds ? "family" : "group";
  }

  /** The room the page leaves for the body, and the places of its family: read from the page when either may have changed. */
  measure() {
    const { stage, box } = this, narrow = stage.width < NARROW, host = stage.canvas.getBoundingClientRect(), root = this.frame;
    const edge = (selector, side) => {
      const element = root?.querySelector(selector), rect = element && !element.hidden ? element.getBoundingClientRect() : null;
      return rect?.width ? rect[side] - host[side === "bottom" || side === "top" ? "top" : "left"] : null;
    };
    const { left, right } = this.sides;
    const sheet = narrow ? edge("cells-panel", "top") : null;
    Object.assign(box.style, { left: `${left}px`, width: `${Math.max(120, right - left)}px`, bottom: `${sheet === null ? 14 : stage.height - sheet + 8}px` });
    const top = Math.max(edge(".bar", "bottom") ?? 0, edge(".atlas-trail", "bottom") ?? 0) + 10, bottom = box.getBoundingClientRect().top - host.top - 4;
    const places = [...this.members.querySelectorAll(".closeup-window")].map((window) => window.getBoundingClientRect()).map((rect) => ({ x: rect.left + rect.width / 2 - host.left, y: rect.top + rect.height / 2 - host.top, wide: rect.width, high: rect.height }));
    const { body, radius } = this.extent, { top: head, foot } = this.fit(), wide = right - left, tall = Math.max(60, bottom - top);
    // As large as the room lets it be; a sheet may run on past the room's sides, under the page's cards, and a body never.
    const k = Math.min((0.9 * wide) / (2 * body), (1.3 * wide) / (2 * radius), (0.88 * tall) / (head - foot));
    const room = { x: left + wide / 2, y: top + tall / 2 + (k * (head + foot)) / 2, k, places, width: stage.width, height: stage.height, key: this.key() };
    // The visitor's own zoom is kept when the room changes.
    const { rig } = this, fits = focalOf(stage.camera, stage.height) / k, zoom = this.room0 && !this.coming ? rig.distance / this.room0 : 1;
    this.room0 = fits;
    if (this.coming) Object.assign(rig, { azimuth: VIEW.azimuth, polar: this.polar }), rig.target.set(0, 0, 0);
    this.coming = false;
    Object.assign(rig.limits, { minDistance: 0.3 * fits, maxDistance: 3 * fits });
    rig.distance = fits * zoom;
    rig.apply();
    // The family at one scale, the largest of them filling its place.
    let small = Infinity;
    for (const { form, slot } of this.items.values()) if (slot !== null) small = Math.min(small, (places[0]?.wide ?? 60) / (2 * form.reach.radius), (places[0]?.high ?? 50) / (form.reach.top - form.reach.bottom));
    room.small = small < Infinity ? 0.94 * small : k;
    this.room = room;
  }

  key() {
    const { width, height, insets, cardsLeft } = this.stage;
    return [width, height, insets?.right || 0, insets?.bottom || 0, cardsLeft || 0, this.items.size].join();
  }

  // ------------------------------------------------------------ a frame

  /** Where an item is to stand: the middle of the room, or its place beside. `k` is the page's pixels for a nanometre, `f` its share of the body's distance. */
  rest(item) {
    const { room, extent, rig } = this, focal = focalOf(this.stage.camera, this.stage.height);
    if (item.to) return item.to;
    if (item.slot === null) return { x: room.x - (rig.target.x * focal) / rig.distance, y: room.y + (rig.target.y * focal) / rig.distance, k: focal / rig.distance, f: 1, mid: extent.mid };
    const place = room.places[item.slot] || { x: room.x, y: room.y }, { top, bottom } = item.form.reach;
    return { x: place.x, y: place.y, k: room.small, f: NEARER, mid: (top + bottom) / 2 };
  }

  /** The point under a pixel of the page, so far from the camera. */
  under({ x, y, f }) {
    const { width, height, camera } = this.stage, { ray } = this;
    ray.set((2 * x) / width - 1, 1 - (2 * y) / height, 0.5).applyMatrix4(camera.projectionMatrixInverse);
    return ray.multiplyScalar((f * this.rig.distance) / -ray.z);
  }

  /** One frame. Returns whether anything is still on its way. */
  tick(dt) {
    const { stage, rig } = this;
    if (this.id && this.chosen !== this.id) this.back();
    if (!this.up) return false;
    if (!this.room || this.room.key !== this.key()) {
      const { id, room, main, places, stage: { width, height } } = this;
      if (id && main) {
        this.seat(main.form);
        if (this.places !== places) this.say(main.form), this.gather(); // another number of its family has a place
      }
      this.measure();
      if (room && (room.width !== width || room.height !== height)) this.look(stage.insets);
    }
    const instant = this.instant, going = this.id === null;
    let moving = false;
    const onward = (now, ms) => (instant ? 1 : Math.min(1, now + dt / ms));
    if (going || this.share < 1) {
      this.share = going ? Math.max(0, this.share - dt / GOING) : onward(this.share, COMING);
      this.behind.back(this.share);
      moving = true;
    }
    const focal = focalOf(stage.camera, stage.height), tilt = Math.PI / 2 - rig.polar;
    for (const item of this.items.values()) {
      if (item.t < 1) (item.t = onward(item.t, item.ms)), (moving = true);
      const to = this.rest(item), from = item.from || { ...to, k: 0 }, t = ease(item.t);
      const pose = (item.pose = t >= 1 ? to : { x: mix(from.x, to.x, t), y: mix(from.y, to.y, t), k: from.k && to.k ? Math.exp(mix(Math.log(from.k), Math.log(to.k), t)) : mix(from.k, to.k, t), f: mix(from.f, to.f, t), mid: mix(from.mid, to.mid, t) });
      item.holder.position.copy(this.under(pose));
      item.holder.scale.setScalar(Math.max(1e-4, (pose.k * pose.f * rig.distance) / focal));
      item.holder.rotation.set(tilt, -rig.azimuth, 0, "XYZ");
      item.inner.position.y = -pose.mid;
      if (item.slot !== null) continue;
      // The sheet tilts with the body and does not turn with it: its open side stays the visitor's.
      const { x, y } = item.holder.position;
      this.middle.set(x, y, item.holder.position.z);
      this.across = Math.max(this.extent.radius, this.extent.high - this.extent.mid) * 1.05;
      this.sheet.position.copy(item.holder.position);
      this.sheet.scale.copy(item.holder.scale);
      this.sheet.rotation.set(tilt, 0, 0);
      for (const mesh of this.sheet.children) mesh.position.y = -pose.mid;
      this.grown = going ? Math.max(0, this.grown - (2 * dt) / GOING) : item.t > 0.4 || instant ? onward(this.grown, 520) : this.grown;
      if (this.grown < 1) moving = true;
      for (const mesh of this.sheet.children) mesh.count = Math.round(mesh.userData.whole * ease(this.grown) ** 1.5);
      if (going && item.t >= 1) return this.leave(), false;
    }
    if (going && !this.items.size) return this.leave(), false;
    this.measureBar(focal / rig.distance);
    // Its shadow follows it, and is drawn again only where something moved.
    const turned = [rig.azimuth, rig.polar, rig.distance, rig.target.x, rig.target.y, this.grown, this.room.x, this.room.y].join();
    if (moving || turned !== this.turned) this.lens.finery.fit();
    this.turned = turned;
    if (!moving && this.waiting) (this.waiting = this.waiting() && null);
    return moving;
  }

  /** The bar of nanometres under the body, at its own distance. */
  measureBar(k) {
    const { microns, words } = barLength(0.13 / k), wide = Math.round(microns * 1000 * k);
    if (wide === this.wide && words === this.length.textContent) return;
    this.wide = wide;
    this.bar.style.width = `${wide}px`;
    this.length.textContent = words;
  }
}

const WHITE = new THREE.Color(0xffffff), BLACK = new THREE.Color(0x000000);

/** The close-up's own rules: its words under the body, and what of the page gives way to it. */
const CLOSEUP_CSS = `
.has-closeup .stage { isolation: isolate; }
.closeup-behind { position: absolute; z-index: -1; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.closeup-behind.is-soft { opacity: 0; transform: scale(1.04); }
.closeup-behind.is-old { z-index: auto; transition: opacity .26s ease-out; }
.closeup { position: absolute; z-index: 1; display: grid; grid-template-columns: minmax(0, 1fr); justify-items: center; gap: 4px; text-align: center; pointer-events: none; color: var(--fg); }
.closeup[hidden] { display: none; }
.closeup > * { max-width: 100%; }
.closeup-scale { display: grid; justify-items: center; gap: 2px; margin: 0 0 4px; }
.closeup-bar { height: 6px; border: 1.5px solid var(--fg); border-top: 0; }
.closeup-length { font-size: 13px; font-variant-numeric: tabular-nums; }
.closeup-name { font-family: var(--font-display); font-size: 19px; font-weight: 600; line-height: 1.25; text-wrap: balance; }
.closeup-standing { display: inline-block; margin-left: 8px; padding: 1px 9px; border-radius: 999px; font: 500 12.5px/1.5 var(--font-body); vertical-align: 2px; background: var(--bg-raised); box-shadow: inset 0 0 0 1px var(--line); }
.closeup-said { width: min(68ch, 100%); font-size: 14px; line-height: 1.45; text-wrap: pretty; }
.closeup-family { width: 100%; margin-top: 6px; }
.closeup-family[hidden] { display: none; }
.closeup-head { font-size: 12.5px; color: var(--fg); opacity: .8; }
.closeup-members { display: flex; justify-content: center; gap: 4px; }
.closeup-members button { flex: 0 1 88px; min-width: 0; display: grid; justify-items: center; gap: 2px; padding: 4px 3px 5px; border: 0; border-radius: 12px; background: transparent; color: var(--fg); font: 500 13px/1.25 var(--font-body); cursor: pointer; pointer-events: auto; }
.closeup-members:not(:has(> :nth-child(6))) button { flex-basis: 136px; }
.closeup-members button:hover, .closeup-members button:focus-visible { background: color-mix(in srgb, var(--fg) 8%, transparent); }
.closeup-window { width: 74px; height: 56px; max-width: 100%; }
.closeup-member { max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.closeup-members .closeup-more { align-content: center; color: var(--accent); }
.has-closeup > :is(.caveat, .hint, .atlas-map, .atlas-say) { visibility: hidden; }
.has-closeup .labels > * { visibility: hidden !important; pointer-events: none !important; }
@media (max-width: 1099px) { .has-closeup .cards-left { visibility: hidden; } }
@media (max-width: 759px) {
  .has-closeup > :is(.view-toggle, .scalebar) { visibility: hidden; }
  .has-closeup cells-panel { max-height: 40%; }
  .closeup { gap: 2px; }
  .closeup-name { font-size: 16px; }
  .closeup-said { font-size: 13px; line-height: 1.35; }
  .closeup-window { height: 44px; }
  .closeup-head { display: none; }
}
`;
