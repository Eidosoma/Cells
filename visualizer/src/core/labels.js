// Text labels drawn as HTML over the canvas, so they stay sharp, follow the theme
// and can be clicked. Each label follows a point in the scene. Two ways to place them:
//   in place   just above its point; where labels would overlap, the more important wins;
//   callout    in a column beside the subject, joined to its point by a leader line,
//              the way a textbook figure is labelled. Used when a lens gives a frame.

import * as THREE from "../three.js";
import { isPhone } from "./border.js";

const SVG = "http://www.w3.org/2000/svg";
const COLUMN_GAP = 30; // from the subject's edge to the label column
const COLUMN_SLIDE = 14; // how far the column may come toward the subject, where that alone clears a card (a leader's elbow stays outside the subject)
const ROW_GAP = 5;
const CARD_GAP = 8; // a name in the column stays this far above and below a card
const TURN = 16; // a name beside a card changes the end it goes to only when the other end is this much nearer

export class LabelLayer {
  constructor(container, stage) {
    this.container = container;
    this.stage = stage;
    this.labels = [];
    this.unread = new Map(); // labels whose size is not measured yet (read), and whether they are new
    this.keepClear = { top: 56 }; // the top bar: labels stay out from under it
    this.calloutFrame = null; // () => { x, y, radius } in pixels, or null
    this.blocked = null; // () => [{ left, top, right, bottom }] of panels labels must avoid
    this.scratch = new THREE.Vector3();
    this.leaders = document.createElementNS(SVG, "svg");
    this.leaders.setAttribute("class", "leaders");
    this.container.append(this.leaders);
  }

  /**
   * spec: { id, text, anchor: Vector3, priority, kind, lift, swatch, callout }.
   * priority: higher wins a collision. kind becomes a CSS class. lift: pixels above the anchor, or a function of the label
   * that gives them (a note that stands under another by their measured height, which follows the window: styles.js).
   * swatch: a status id, drawn as a dot before the text. callout: may be placed in a column.
   */
  add(spec) {
    const element = document.createElement(spec.id ? "button" : "div");
    element.className = `label label-${spec.kind || "part"}`;
    if (spec.swatch) {
      const dot = document.createElement("span");
      dot.className = `swatch swatch-${spec.swatch}`;
      dot.setAttribute("aria-hidden", "true");
      element.append(dot);
    }
    element.append(spec.text);
    if (spec.id) {
      element.dataset.label = spec.id;
      element.type = "button";
      element.tabIndex = -1;
    }
    this.container.append(element);
    const measured = { width: 0, height: 0 }, layer = this;
    const label = {
      ...spec,
      element,
      priority: spec.priority ?? 0,
      lift: spec.lift ?? 10,
      measured,
      get width() {
        return layer.read(), measured.width;
      },
      set width(pixels) {
        measured.width = pixels;
      },
      get height() {
        return layer.read(), measured.height;
      },
      set height(pixels) {
        measured.height = pixels;
      },
      shown: false,
      hidden: false,
      boost: 0,
    };
    this.unread.set(label, true);
    if (spec.callout) {
      label.path = document.createElementNS(SVG, "path");
      label.dot = document.createElementNS(SVG, "circle");
      label.dot.setAttribute("r", "2.6");
      this.leaders.append(label.path, label.dot);
      this.lead(label, false);
    }
    element.classList.add("is-off");
    this.labels.push(label);
    return label;
  }

  /** Change a label's words; its size is measured again. */
  setText(label, text) {
    if (label.text === text) return;
    label.text = text;
    label.element.lastChild.textContent = text;
    this.unread.set(label, false);
  }

  /**
   * Measure the labels added or changed since the last time, all at once, when the first size is asked for: the browser lays
   * the page out once for them all. (Measured one by one as they were added, a view of some hundred names took it half a second.)
   * A new one is measured in its plain weight, also where it is chosen by then; one that is not laid out now (its box is
   * hidden) is measured the next time.
   */
  read() {
    if (!this.unread.size) return;
    const bold = [...this.unread].filter(([{ element }, fresh]) => fresh && element.classList.contains("is-focus")).map(([{ element }]) => element);
    for (const element of bold) element.classList.remove("is-focus");
    for (const label of [...this.unread.keys()]) {
      const { element, measured } = label;
      Object.assign(measured, { width: element.offsetWidth, height: element.offsetHeight });
      if (measured.width || !label.text) this.unread.delete(label);
    }
    for (const element of bold) element.classList.add("is-focus");
  }

  remove(label) {
    const index = this.labels.indexOf(label);
    if (index < 0) return;
    this.labels.splice(index, 1);
    this.unread.delete(label);
    label.element.remove();
    label.path?.remove();
    label.dot?.remove();
  }

  clear() {
    for (const label of this.labels) {
      label.element.remove();
      label.path?.remove();
      label.dot?.remove();
    }
    this.labels = [];
    this.unread.clear();
  }

  /** Re-measure after fonts load or text changes: every label, or those given. */
  measure(these = this.labels) {
    for (const label of these) this.unread.set(label, false);
    this.read();
  }

  /** Whether any label stands to be placed (one not hidden): where none does, nothing of the page's layout is read for them. */
  wanted() {
    for (const label of this.labels) if (!label.hidden) return true;
    return false;
  }

  /** Place every label for the current camera. Call after each rendered frame. */
  layout() {
    // Nothing to place: each label is put away (as below, a hidden one is), and the panels they keep clear of are not read.
    if (!this.wanted()) {
      for (const label of this.labels) this.show(label, false);
      return;
    }
    this.read(); // before anything of the page is written
    const { stage, scratch } = this;
    const { width, height } = stage;
    const frame = this.calloutFrame ? this.calloutFrame() : null;
    const inPlace = [], callouts = [];
    for (const label of this.labels) {
      if (label.hidden || (label.roomy && width < 600)) { // `roomy`: a sentence shown only while the screen is wide enough for it (a phone may be turned)
        this.show(label, false);
        continue;
      }
      stage.project(label.anchor, scratch);
      if (scratch.z > 1 || scratch.z < -1 || scratch.x < -40 || scratch.x > width + 40 || scratch.y < -20 || scratch.y > height + 40) {
        this.show(label, false);
        continue;
      }
      label.x = scratch.x;
      label.y = scratch.y;
      label.depth = scratch.z;
      (frame && label.callout ? callouts : inPlace).push(label);
    }
    const placed = [];
    const left = this.column(callouts.filter((label) => this.sideOf(label, frame) === "left"), "left", frame, placed);
    const right = this.column(callouts.filter((label) => label.side === "right"), "right", frame, placed);
    this.placeInPlace([...inPlace, ...left, ...right], placed);
  }

  /** Which side of the subject a label's point is on, with a little stickiness so it does not flicker. */
  sideOf(label, frame) {
    const side = label.x < frame.x ? "left" : "right";
    if (!label.side || Math.abs(label.x - frame.x) > 16) label.side = side;
    return label.side;
  }

  /**
   * Places one column of callout labels. Returns the labels it could not take
   * (no room on that side), which are then placed in place.
   *
   * A name keeps clear of a card at its own row and by its own width: a card that only the longest name would
   * reach bars that name's rows beside it and no other's, a card no name reaches takes no room, and a name too
   * long for its side (the window's edge, or a card down the whole side) is placed in place while the shorter
   * names keep their column. (Until 18 December 2026 every card the longest name's span met closed the column
   * beside it for all, which then stood in the tallest stretch left, and a longest name cut by the window closed
   * the side: with larger words one name two pixels into a card sent a third of the names into the picture.)
   * Where coming up to COLUMN_SLIDE toward the subject clears a card for the longest name, the column does that
   * first, and no name moves from its row for that card.
   */
  column(labels, side, frame, placed) {
    if (!labels.length) return [];
    const { width, height } = this.stage;
    const cards = this.blocked ? this.blocked() : [];
    const top = this.keepClear.top + 8, bottom = height - 70;
    const out = side === "left" ? -1 : 1; // the way from the subject to the column
    const reach = (edge, wide) => (side === "left" ? [edge - wide, edge] : [edge, edge + wide]);
    const beside = (card, [from, to]) => card.right > from && card.left < to && card.bottom + CARD_GAP > top && card.top - CARD_GAP < bottom;
    const widest = Math.max(...labels.map((label) => label.width));
    let edge = frame.x + out * (frame.radius + COLUMN_GAP);
    // How far toward the subject the longest name would have to come to clear each card it reaches: the column comes
    // as far as the cards within COLUMN_SLIDE ask, and a card further in stays for the rows to keep clear of.
    const [from, to] = reach(edge, widest);
    const needs = cards.filter((card) => beside(card, [from, to])).map((card) => Math.ceil(side === "left" ? card.right - from : to - card.left)).filter((need) => need <= COLUMN_SLIDE);
    if (needs.length) edge -= out * Math.max(...needs);
    // Where a name's top may not be: beside each card its own words would meet, and anywhere if the window's edge
    // would cut it. Stretches that touch are one, so that an end of one is never inside another.
    const barredFor = (label) => {
      const own = reach(edge, label.width);
      if (own[0] < 6 || own[1] > width - 6) return [[-Infinity, Infinity]];
      const stretches = cards.filter((card) => beside(card, own)).map((card) => [card.top - CARD_GAP - label.height, card.bottom + CARD_GAP]).sort((a, b) => a[0] - b[0]);
      const joined = [];
      for (const stretch of stretches) {
        const last = joined[joined.length - 1];
        if (last && stretch[0] <= last[1]) last[1] = Math.max(last[1], stretch[1]);
        else joined.push([...stretch]);
      }
      return joined;
    };
    const spill = [], rows = [];
    for (const label of labels) {
      const barred = barredFor(label);
      // No row of the column is free for this name (a card down the whole side, or the window's edge): it is placed
      // in place, and takes no room from the names that fit.
      if (barred.some(([from, to]) => from < top && to > bottom - label.height)) spill.push(label);
      else rows.push({ label, barred });
    }
    rows.sort((a, b) => a.label.y - b.label.y);
    // Downward: each name at its point's height or below the name before it, and out of a card's stretch by the
    // nearer end. Upward: each name above the name after it and above the column's foot, and out of a card's
    // stretch by its upper end; so a name that went up past the name before it lifts those before it, and the
    // names after it keep their rows beside the card. Where that would lift a name out of the column's top, the
    // rows are laid again with a name going up only where the name before it leaves the room.
    const lay = (lifting) => {
      const tops = [];
      let floor = top;
      rows.forEach(({ label, barred }, index) => {
        let at = Math.max(label.y - label.height / 2, floor);
        for (const [from, to] of barred) {
          if (at <= from || at >= to) continue;
          const lean = label.columnEnd === "up" ? TURN : label.columnEnd === "down" ? -TURN : 0;
          const up = (lifting ? from >= top : from >= floor) && at - from <= to - at + lean;
          rows[index].end = up ? "up" : "down";
          at = up ? from : to;
        }
        tops.push(at);
        floor = at + label.height + ROW_GAP;
      });
      let ceiling = bottom;
      for (let index = rows.length - 1; index >= 0; index--) {
        const { label, barred } = rows[index];
        let at = Math.min(tops[index], ceiling - label.height);
        for (let n = barred.length - 1; n >= 0; n--) if (at > barred[n][0] && at < barred[n][1]) at = barred[n][0];
        tops[index] = at;
        ceiling = at - ROW_GAP;
      }
      return tops;
    };
    let tops = lay(true);
    if (tops.some((at) => at < top - 0.5)) tops = lay(false);
    rows.forEach((row, index) => {
      row.top = tops[index];
      if (row.end) row.label.columnEnd = row.end;
    });
    for (const { label, top: at } of rows) {
      if (at < top - 0.5) {
        spill.push(label); // the column is full
        continue;
      }
      const x = Math.round(side === "left" ? edge - label.width : edge);
      const y = Math.round(at);
      label.element.style.transform = `translate(${x}px, ${y}px)`;
      label.element.classList.add("is-callout");
      this.show(label, true);
      placed.push({ left: x - 3, top: y - 2, right: x + label.width + 3, bottom: y + label.height + 2 });
      const mid = y + label.height / 2;
      const start = side === "left" ? edge + 4 : edge - 4;
      const elbow = side === "left" ? edge + 16 : edge - 16;
      label.path.setAttribute("d", `M${start} ${mid} L${elbow} ${mid} L${label.x.toFixed(1)} ${label.y.toFixed(1)}`);
      label.dot.setAttribute("cx", label.x.toFixed(1));
      label.dot.setAttribute("cy", label.y.toFixed(1));
      this.lead(label, true);
    }
    return spill;
  }

  placeInPlace(labels, placed) {
    // Important labels first; among equals, the nearer one.
    labels.sort((a, b) => b.priority + b.boost - (a.priority + a.boost) || a.depth - b.depth);
    // A name is not drawn under a card that lies over the picture, where it would be cut or hidden, nor cut by the
    // window's edge: near an edge it moves along, its tick still at its point (--tick), and where even that leaves
    // its point outside it, it is not shown. What must stay (boost: the chosen part's name, what the picture says
    // of a layer) is never hidden for it: it may stand over a card, and moves inside the window as far as it can.
    // A name's padding may touch a card (6 px across, 2 down): only its words must stay clear.
    const cards = (this.blocked ? this.blocked() : []).map((card) => ({ left: card.left + 6, top: card.top + 2, right: card.right - 6, bottom: card.bottom - 2 }));
    const width = this.stage.width, EDGE = 4;
    const meets = (box, other) => box.left < other.right && box.right > other.left && box.top < other.bottom && box.bottom > other.top;
    // The chosen part's name does not lie over what else must stay (what the picture says of a layer): it steps down
    // below it, its tick then pointing up at its point. Other words that must stay (a close-up's) keep their places.
    // On a phone, where the view's folded line and its buttons stand across the picture's head, it steps down below them too.
    const kept = [], heads = isPhone(width) ? [{ left: 0, top: -1e4, right: width, bottom: this.keepClear.top }, ...cards.filter((card) => card.bottom < this.stage.height / 2)] : [];
    for (const label of labels) {
      if (label.callout) {
        label.element.classList.remove("is-callout");
        this.lead(label, false);
      }
      const forced = label.boost >= 1000;
      const middle = Math.round(label.x - label.width / 2);
      const chosen = forced && label.element.classList.contains("is-focus");
      // The chosen part's name ends before the panel at the right, which would cover its end.
      const end = width - EDGE - (chosen ? this.stage.insets?.right || 0 : 0);
      const left = end > EDGE + label.width ? Math.max(EDGE, Math.min(middle, end - label.width)) : middle;
      let top = Math.round(label.y - label.height - (typeof label.lift === "function" ? label.lift(label) : label.lift));
      const tick = forced ? Math.min(Math.max(label.x - left, 6), label.width - 6) : label.x - left;
      if ((top < this.keepClear.top && !(chosen && heads.length)) || (!forced && (tick < 6 || tick > label.width - 6))) {
        this.show(label, false);
        continue;
      }
      let box = { left: left - 3, top: top - 2, right: left + label.width + 3, bottom: top + label.height + 2 };
      const over = chosen ? [...kept, ...heads] : [];
      let below = false;
      for (let other = over.find((one) => meets(box, one)); other; other = over.find((one) => meets(box, one))) {
        top = Math.round(other.bottom + 4);
        box = { left: left - 3, top: top - 2, right: left + label.width + 3, bottom: top + label.height + 2 };
        below = true;
      }
      if (chosen || label.element.classList.contains("is-below")) label.element.classList.toggle("is-below", below);
      const clash = !forced && (placed.some((other) => meets(box, other)) || cards.some((card) => meets(box, card)));
      if (clash) {
        this.show(label, false);
        continue;
      }
      placed.push(box);
      // A name may keep what it names clear of the names after it (clear: { at, radius }, a point of the scene and a
      // radius there): the name under the pointer does, so that no other name comes over the marker pointed at.
      if (label.clear) placed.push(this.clearBox(label.clear));
      if (forced) kept.push(box);
      if (left !== middle) label.element.style.setProperty("--tick", `${Math.round(tick)}px`);
      else if (label.ticked) label.element.style.removeProperty("--tick");
      label.ticked = left !== middle;
      label.element.style.transform = `translate(${left}px, ${top}px)`;
      this.show(label, true);
    }
  }

  /** The box on the screen that a label keeps clear: around its point `at`, as wide as `radius` is there (6 px at least). */
  clearBox({ at, radius }) {
    const centre = this.stage.project(at, at.clone());
    const edge = this.stage.project(at.clone().setX(at.x + radius), at.clone());
    const r = Math.max(6, Math.abs(edge.x - centre.x));
    return { left: centre.x - r, top: centre.y - r, right: centre.x + r, bottom: centre.y + r };
  }

  /** Show or hide a label's leader line, matching the label's own emphasis. */
  lead(label, on) {
    if (!label.path) return;
    const state = !on ? "off" : label.element.classList.contains("is-focus") ? "focus" : label.element.classList.contains("is-dim") ? "dim" : "on";
    if (label.leadState === state) return;
    label.leadState = state;
    label.path.setAttribute("class", `lead-${state}`);
    label.dot.setAttribute("class", `lead-${state}`);
  }

  show(label, on) {
    if (!on && label.path) this.lead(label, false);
    if (label.shown === on) return;
    label.shown = on;
    label.element.classList.toggle("is-off", !on);
  }
}
