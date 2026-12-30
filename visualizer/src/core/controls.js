// Camera control written for this viewer: orbit, pan, zoom and animated flights.
// Distances are interpolated on a log scale, so one control works from a membrane
// patch to a whole organism.

import * as THREE from "../three.js";
import { focalOf } from "./focal.js";

const TWO_PI = Math.PI * 2;
const clamp = (value, least, most) => Math.min(most, Math.max(least, value));
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

/**
 * How far from a smaller picture to a larger one a distance is, 0 to 1, for a camera whose aim goes from the one's middle
 * to the other's as it goes: by the distance itself, so that what the smaller picture is of never leaves the window on the
 * way, and a little faster than that (`GATHER`), so that it comes to the middle. Even steps of time or of the
 * distance's logarithm leave the aim far off while the picture is already small, and the way leads past it.
 */
export const alongScales = (distance, near, far) => (far > near * 1.01 ? clamp((distance ** GATHER - near ** GATHER) / (far ** GATHER - near ** GATHER), 0, 1) : 1);
const GATHER = 1.5;

/** How many steps one counts for at a distance: `STRIDE` where nothing is drawn, from one at either end of that stretch. */
export const strideAt = (distance, [near, far]) => 1 + (STRIDE - 1) * clamp(Math.min(Math.log2(distance / near), Math.log2(far / distance)), 0, 1);
const STRIDE = 2.5;

/** The same for a flight at a distance on its way, from its beginning to its end; `t` where the two are as near as each other. */
function shareOf({ from, to }, distance, t) {
  const [near, far] = [from.distance, to.distance].sort((a, b) => a - b);
  if (far <= near * 1.01) return t;
  const much = alongScales(distance, near, far);
  return to.distance > from.distance ? much : 1 - much;
}

/** A way at an even pace, but for its beginning and its end: 0 to 1. */
const evenly = (t) => (t < SOFT ? (t * t) / (2 * SOFT * (1 - SOFT)) : t > 1 - SOFT ? 1 - ((1 - t) * (1 - t)) / (2 * SOFT * (1 - SOFT)) : (t - SOFT / 2) / (1 - SOFT));
const SOFT = 0.2;
/** On a road the camera follows what the wheel asks for in about this many milliseconds; a step of the wheel goes this many times as far as without one; and an aim this near to the road, as a share of the distance, is on it. */
const FOLLOWS = 110, STEP = 1.7, ON = 0.02;

export class OrbitRig {
  constructor(camera, element, onChange) {
    this.camera = camera;
    this.element = element;
    this.onChange = onChange;
    this.target = new THREE.Vector3();
    this.distance = 60;
    this.azimuth = 0.7;
    this.polar = 1.05;
    this.limits = { minDistance: 4, maxDistance: 400, minPolar: 0.12, maxPolar: Math.PI / 2 - 0.02 };
    this.velocity = { azimuth: 0, polar: 0 };
    this.flight = null;
    this.dragged = false;
    this.enabled = true;
    this.instant = false; // set for still pictures: flights arrive at once
    // A lens whose pictures lie one within the other, not in each other's middles, says where the way in leads: () => ({ home, near,
    // middle, far, bare }), from the middle of the largest picture, seen from `far`, to `home`, reached at `near`. Between the two distances
    // of `bare` no picture is drawn, and a step goes farther. Null: only the distance changes.
    this.scales = null;
    // A lens with one road through all its pictures (lenses/cell_road.js) lays it here: () => ({ at(distance), holds(target, distance), within, end }), where the camera looks from each
    // distance, or null. It goes before `scales`. `goal`: how far out what was asked for on it is, until the camera is there.
    this.road = null;
    this.goal = null;
    this.pointers = new Map();
    this.listen();
    this.apply();
  }

  // ------------------------------------------------------------ views

  view() {
    return { target: this.target.clone(), distance: this.distance, azimuth: this.azimuth, polar: this.polar };
  }

  setView(view) {
    this.flight = this.goal = null;
    if (view.target) this.target.copy(view.target);
    if (view.distance !== undefined) this.distance = view.distance;
    if (view.azimuth !== undefined) this.azimuth = view.azimuth;
    if (view.polar !== undefined) this.polar = view.polar;
    this.velocity.azimuth = this.velocity.polar = 0;
    this.apply();
    this.onChange();
  }

  /** Animate to a view. With reduced motion, or when asked to be instant, the camera jumps there. */
  flyTo(view, milliseconds = 900, path = null) {
    if (this.instant || matchMedia("(prefers-reduced-motion: reduce)").matches || milliseconds <= 0) {
      this.setView(view);
      return;
    }
    const from = this.view();
    const to = {
      target: view.target ? view.target.clone() : from.target.clone(),
      distance: view.distance ?? from.distance,
      azimuth: view.azimuth ?? from.azimuth,
      polar: view.polar ?? from.polar,
    };
    // Take the short way round.
    let turn = (to.azimuth - from.azimuth) % TWO_PI;
    if (turn > Math.PI) turn -= TWO_PI;
    if (turn < -Math.PI) turn += TWO_PI;
    to.azimuth = from.azimuth + turn;
    this.goal = null;
    this.flight = { from, to, elapsed: 0, duration: milliseconds };
    if (path) {
      // The camera can be framed off-centre at either end of a drawn route.
      this.flight.path = path;
      this.flight.startOffset = from.target.clone().sub(path.getPoint(0));
      this.flight.endOffset = to.target.clone().sub(path.getPoint(1));
    }
    // Between the pictures of a lens that has them one within the other, the aim goes as the distance does.
    const near = this.scales?.()?.near, road = path ? null : this.road?.();
    if (road && Math.abs(Math.log(to.distance / from.distance)) > 0.4) this.flight.road = { road, from: from.target.clone().sub(road.at(from.distance)), to: to.target.clone().sub(road.at(to.distance)) };
    this.flight.byScale = !path && Math.max(from.distance, to.distance) > near * 1.01;
    this.velocity.azimuth = this.velocity.polar = 0;
    this.onChange();
  }

  /**
   * Nearer (a factor under 1) or farther. Where the lens has its pictures one within the other, the way in leads to what the
   * smallest is of, and the way out to the middle of the largest: what a hand has moved the aim by goes on the way in,
   * and stays on the way out.
   */
  zoom(factor, { asked = 1, direct = false } = {}) {
    const road = this.road?.();
    if (road) return this.goTo((direct ? this.distance : (this.goal ?? this.distance)) * factor ** asked, direct);
    const from = this.distance, lead = this.scales?.();
    this.distance *= factor ** (lead ? strideAt(from, lead.bare) : 1);
    if (!lead || Math.max(from, this.distance) <= lead.near) return;
    this.distance = clamp(this.distance, this.limits.minDistance, this.limits.maxDistance);
    const [was, now] = [from, this.distance].map((distance) => alongScales(distance, lead.near, lead.far));
    const route = (much) => lead.home.clone().lerp(lead.middle, much), aside = this.target.clone().sub(route(was));
    // Never more at once than the cube of the step: an aim moved by hand just outside the smallest picture does not jump.
    if (now < was) aside.multiplyScalar(Math.max(now / was, (this.distance / from) ** 3));
    this.target.copy(route(now)).add(aside);
  }

  /** Along the road to a distance: the camera follows softly, or stands there at once (`direct`: under a hand's own pinch, for less motion, for a still picture). */
  goTo(distance, direct = false) {
    const road = this.road(), goal = clamp(distance, road.holds(this.target, this.distance) ? Math.min(road.end, this.distance) : 1e-6, this.limits.maxDistance);
    this.flight = null;
    if (direct || this.instant || matchMedia("(prefers-reduced-motion: reduce)").matches) {
      this.goal = null;
      this.moveAlong(goal);
      this.apply();
    } else this.goal = goal;
    this.onChange();
  }

  /** To a distance on the road. An aim moved by hand off the road is kept near the cell's inside; farther out it comes back to the road on the way in, so that every way in ends in the cells. */
  moveAlong(distance) {
    const road = this.road(), from = this.distance, aside = this.target.clone().sub(road.at(from)), nearer = distance / from;
    this.distance = distance;
    if (aside.length() > ON * from && Math.max(from, distance) <= road.within) return;
    this.target.copy(road.at(distance)).add(nearer < 1 ? aside.multiplyScalar(nearer ** 1.5) : aside);
  }

  /** Advance animation by dt milliseconds. Returns true while something is still moving. */
  update(dt) {
    let moving = false;
    if (this.flight) {
      const flight = this.flight;
      flight.elapsed += dt;
      const t = (flight.road ? evenly : ease)(Math.max(0, Math.min(1, flight.elapsed / flight.duration)));
      if (flight.path) {
        flight.path.getPoint(t, this.target).addScaledVector(flight.startOffset, 1 - t).addScaledVector(flight.endOffset, t);
        flight.progress = t;
      }
      this.distance = Math.exp(Math.log(flight.from.distance) * (1 - t) + Math.log(flight.to.distance) * t);
      if (flight.road) {
        const { road, from, to } = flight.road, share = (end) => Math.min(1, this.distance / end.distance);
        this.target.copy(road.at(this.distance)).addScaledVector(from, (1 - t) * share(flight.from)).addScaledVector(to, t * share(flight.to));
      } else if (!flight.path) this.target.lerpVectors(flight.from.target, flight.to.target, flight.byScale ? shareOf(flight, this.distance, t) : t);
      this.azimuth = flight.from.azimuth + (flight.to.azimuth - flight.from.azimuth) * t;
      this.polar = flight.from.polar + (flight.to.polar - flight.from.polar) * t;
      if (flight.elapsed >= flight.duration) this.flight = null;
      moving = true;
    } else if (Math.abs(this.velocity.azimuth) + Math.abs(this.velocity.polar) > 1e-5) {
      this.azimuth += this.velocity.azimuth;
      this.polar += this.velocity.polar;
      const damping = Math.pow(0.9, dt / 16.7);
      this.velocity.azimuth *= damping;
      this.velocity.polar *= damping;
      moving = true;
    }
    if (this.goal !== null && !this.flight) {
      const left = this.road?.() ? Math.log(this.goal / this.distance) : 0, was = this.distance;
      if (left) this.moveAlong(Math.abs(left) < 0.001 ? this.goal : was * Math.exp(left * (1 - Math.exp(-dt / FOLLOWS))));
      this.apply();
      if (Math.abs(left) < 0.001 || (dt > 1 && Math.abs(Math.log(this.distance / was)) < 1e-6)) this.goal = null; // there, or as near as the camera may come; the first frame after a rest has no time in it
      return true;
    }
    this.apply();
    return moving;
  }

  apply() {
    const { limits } = this;
    this.polar = Math.min(limits.maxPolar, Math.max(limits.minPolar, this.polar));
    this.distance = Math.min(limits.maxDistance, Math.max(limits.minDistance, this.distance));
    const sin = Math.sin(this.polar);
    this.camera.position.set(
      this.target.x + this.distance * sin * Math.sin(this.azimuth),
      this.target.y + this.distance * Math.cos(this.polar),
      this.target.z + this.distance * sin * Math.cos(this.azimuth)
    );
    this.camera.lookAt(this.target);
    const near = Math.max(0.01, this.distance / 150);
    const far = this.distance * 60 + 500;
    if (Math.abs(this.camera.near - near) > near * 0.05 || Math.abs(this.camera.far - far) > far * 0.05) {
      this.camera.near = near;
      this.camera.far = far;
      this.camera.updateProjectionMatrix();
    }
  }

  // ------------------------------------------------------------ input

  listen() {
    const element = this.element;
    element.style.touchAction = "none";
    this.handlers = {
      pointerdown: (event) => this.down(event),
      pointermove: (event) => this.move(event),
      pointerup: (event) => this.up(event),
      pointercancel: (event) => this.up(event),
      wheel: (event) => this.wheel(event),
      contextmenu: (event) => event.preventDefault(),
    };
    for (const [name, handler] of Object.entries(this.handlers)) {
      element.addEventListener(name, handler, { passive: false });
    }
  }

  dispose() {
    for (const [name, handler] of Object.entries(this.handlers)) this.element.removeEventListener(name, handler);
  }

  down(event) {
    if (!this.enabled) return;
    this.element.setPointerCapture?.(event.pointerId);
    this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, button: event.button, shift: event.shiftKey });
    if (this.pointers.size === 1) {
      this.dragged = false;
      this.travel = 0;
    }
    this.flight = this.goal = null;
    this.velocity.azimuth = this.velocity.polar = 0;
    this.pinch = this.pinchState();
  }

  move(event) {
    const pointer = this.pointers.get(event.pointerId);
    if (!pointer || !this.enabled) return;
    const dx = event.clientX - pointer.x;
    const dy = event.clientY - pointer.y;
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    this.travel += Math.abs(dx) + Math.abs(dy);
    if (this.travel > 5) this.dragged = true;
    if (!this.dragged) return;
    if (this.pointers.size >= 2) {
      const now = this.pinchState();
      if (this.pinch && now) {
        this.zoom(this.pinch.spread / Math.max(1, now.spread), { direct: true });
        this.pan(now.x - this.pinch.x, now.y - this.pinch.y);
      }
      this.pinch = now;
    } else if (pointer.button === 2 || pointer.button === 1 || pointer.shift) {
      this.pan(dx, dy);
    } else {
      const speed = 0.0052;
      this.velocity.azimuth = -dx * speed;
      this.velocity.polar = -dy * speed;
      this.azimuth += this.velocity.azimuth;
      this.polar += this.velocity.polar;
    }
    this.apply();
    this.onChange();
  }

  up(event) {
    this.pointers.delete(event.pointerId);
    this.element.releasePointerCapture?.(event.pointerId);
    this.pinch = this.pinchState();
    this.onChange();
  }

  wheel(event) {
    if (!this.enabled) return;
    event.preventDefault();
    const step = event.deltaMode === 1 ? event.deltaY * 30 : event.deltaY;
    this.flight = null;
    this.zoom(Math.exp(Math.max(-240, Math.min(240, step)) * 0.0014), { asked: STEP });
    this.apply();
    this.onChange();
  }

  pinchState() {
    if (this.pointers.size < 2) return null;
    const [a, b] = [...this.pointers.values()];
    return { spread: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  }

  pan(dx, dy) {
    // Move the target in the camera's plane, by the world size of one pixel at the target, as the projection draws it
    // (core/focal.js: a picture drawn smaller into the room moves with the pointer all the same).
    const height = this.element.clientHeight || 1;
    const scale = this.distance / focalOf(this.camera, height);
    const right = new THREE.Vector3().setFromMatrixColumn(this.camera.matrix, 0);
    const up = new THREE.Vector3().setFromMatrixColumn(this.camera.matrix, 1);
    this.target.addScaledVector(right, -dx * scale).addScaledVector(up, dy * scale);
  }

  /** Keyboard steps, called by the viewer when the stage has focus. */
  nudge(key) {
    const step = 0.12;
    if (key === "ArrowLeft") this.azimuth -= step;
    else if (key === "ArrowRight") this.azimuth += step;
    else if (key === "ArrowUp") this.polar -= step;
    else if (key === "ArrowDown") this.polar += step;
    else if (key === "+" || key === "=") this.zoom(0.85);
    else if (key === "-" || key === "_") this.zoom(1 / 0.85);
    else return false;
    this.flight = null;
    this.apply();
    this.onChange();
    return true;
  }
}
