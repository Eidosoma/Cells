// The key to a cell's own proteins, and the name of the one under the pointer, where the Scope view's cell drawn to scale is filled
// with them by kind (schema/SPECIES_SHAPES.md, "The cell's proteins by kind"). The lens gives the words (lenses/protein_words.js,
// through its chrome and proteinAt); this draws them.
//
//   the key    under the bar at the right, over the Scale card, which moves down to give it room; its longer words stand where the
//              window has room for them, and in the cell's panel always. On a phone, and in a window too low for both cards, it
//              folds to one button; opened, it takes the place of the view's card (in a low window, of the Scale card), which is
//              back when it closes, so that it lies over no switch and not over the picture. It stands only while the picture
//              wears its colours, and never beside a panel.
//   the name   beside the pointer; on a touch screen where it was tapped, with a button for the part that stands there, since the tap
//              that names a protein chooses nothing. Escape, or a press anywhere else, puts it away. It takes no press itself,
//              so it never stands between the pointer and the picture.

import { h, emit } from "./dom.js";
import { PHONE_PAGE, WIDE_PAGE, isPhone } from "../core/border.js";

const GAP = 10; // between the key and what stands over and under it
const dot = (token) => h("span", { class: "protein-dot", style: `background: var(--${token})`, "aria-hidden": "true" });

function make(viewer) {
  const toggle = h("button", { class: "protein-toggle card", type: "button", "aria-expanded": "false", "aria-controls": "cells-proteins", "aria-label": "Colour key: proteins by job", onclick: () => open(viewer, !viewer.proteins.key.classList.contains("is-open")) }, h("span", {}, "Colour key"), h("span", { class: "chevron", "aria-hidden": "true" }));
  const body = h("div", { class: "protein-body card", id: "cells-proteins" });
  const key = h("section", { class: "protein-key", "aria-label": "Proteins by job", hidden: true }, toggle, body);
  const name = h("div", { class: "protein-name card", role: "status", hidden: true });
  viewer.frame.append(key, name);
  const { signal } = viewer.connection;
  // A finger lifted leaves the picture too, right after its tap: the name it brought stays until the next press.
  for (const moved of ["pointerleave", "wheel"]) viewer.canvas.addEventListener(moved, (event) => event.pointerType === "touch" || hide(viewer), { signal, passive: true });
  // A press anywhere else puts the name away, and closes the folded key, which lies over the picture.
  window.addEventListener("pointerdown", (event) => {
    const on = event.composedPath();
    if (!on.includes(name)) hide(viewer);
    if (!on.includes(key)) open(viewer, false);
  }, { signal, capture: true });
  // Escape puts the name away first, wherever the keyboard is, then closes the folded key. The same protein is not named again until the pointer has left it.
  window.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || (name.hidden && !key.classList.contains("is-open"))) return;
    if (name.hidden) {
      open(viewer, false);
      toggle.focus({ preventScroll: true });
    }
    viewer.proteins.away = viewer.proteins.shown;
    hide(viewer);
    event.stopImmediatePropagation();
  }, { signal, capture: true });
  new ResizeObserver(() => fit(viewer)).observe(viewer.frame);
  return { key, toggle, body, name, given: null, shown: null, away: null };
}

function open(viewer, yes) {
  const { key, toggle } = viewer.proteins;
  if (yes === key.classList.contains("is-open")) return;
  if (yes && viewer.state.railOpen) viewer.toggleRail(false);
  viewer.stage?.invalidate(); // the names on the picture keep clear of it
  key.classList.toggle("is-open", yes);
  viewer.frame.classList.toggle("proteins-open", yes); // opened from its button it stands where another card does, which gives way until it is closed (below)
  toggle.setAttribute("aria-expanded", String(yes));
}

function hide(viewer) {
  const box = viewer.proteins;
  if (!box || box.name.hidden) return;
  box.name.hidden = true;
  box.shown = null;
}

/** Draw the key as the lens's chrome gives it, or put it away (null). */
export function renderProteinKey(viewer, given) {
  viewer.frame.classList.toggle("among-proteins", Boolean(viewer.current?.cells?.[viewer.current.sizeMode]?.crowd?.kinds)); // coloured or grey
  if (!viewer.proteins && !given) return;
  const box = (viewer.proteins ??= make(viewer)), same = JSON.stringify(given) === box.given;
  box.key.hidden = !given;
  viewer.frame.classList.toggle("has-proteins", Boolean(given));
  if (!given) open(viewer, false);
  if (!same) {
    box.given = JSON.stringify(given);
    hide(viewer);
    if (given) box.body.replaceChildren(
      h("h2", { class: "protein-title" }, given.title),
      h("p", { class: "protein-lead" }, given.lead),
      h("ul", {}, [...given.rows, given.ribosomes].map(({ label, token, count }, at) => h("li", { class: at === given.rows.length ? "protein-row is-counted" : "protein-row" }, dot(token), h("span", {}, label), h("span", { class: "protein-count" }, count)))),
      h("p", { class: "protein-words" }, given.words),
      h("button", { class: "link-button protein-more", type: "button", onclick: () => emit(viewer.proteins.body, "cells-select", { id: given.open }) }, given.more)
    );
  }
  fit(viewer);
}

/**
 * Where the key and the Scale card under it stand: the key under the bar and what else stands there, with its longer words where they
 * leave the Scale card its room over the scale bar and the switches on it; folded to its button where not even its rows do.
 */
function fit(viewer) {
  const box = viewer.proteins, { frame, rail } = viewer;
  if (!box || box.key.hidden) return frame.style.removeProperty("--rail-top");
  const origin = viewer.getBoundingClientRect(), foot = (element) => (element && !element.hidden && element.offsetParent !== null ? element.getBoundingClientRect().bottom - origin.top : 0);
  const narrow = isPhone(viewer.offsetWidth);
  const top = Math.max(foot(viewer.bar), viewer.picks.contains(viewer.graphicsPick) ? foot(viewer.graphicsPick) : 0, narrow ? foot(viewer.railToggle) : 0) + GAP - 2;
  frame.style.setProperty("--key-top", `${top}px`);
  const floor = viewer.scaleBar.hidden ? origin.height - GAP : viewer.scaleBar.getBoundingClientRect().top - origin.top;
  const tall = rail.hidden || narrow ? 0 : rail.offsetHeight + GAP;
  // The least that is put away with which it fits: its longer words, then its link and its air, and last all but its button.
  const less = ["is-short", "is-tight", "is-folded"];
  box.key.classList.remove(...less);
  if (narrow) box.key.classList.add("is-folded");
  else for (const step of less) if (top + box.key.offsetHeight + tall + GAP > floor) box.key.classList.add(step);
  if (box.key.classList.contains("is-folded")) box.key.classList.remove("is-short", "is-tight"); // opened, it says all of it
  else open(viewer, false); // a window made larger: it stands unfolded, and nothing gives way to it
  const under = top + box.key.offsetHeight + GAP;
  frame.style.setProperty("--rail-top", `${Math.max(under, (origin.height - rail.offsetHeight) / 2)}px`);
}

/**
 * Name the protein that a press or the pointer met, or put the name away: `hit` is Stage.pick's answer, `at` where in the picture.
 * `tapped` on a touch screen. Returns whether a protein was named.
 */
export function nameProtein(viewer, hit, at, tapped = false) {
  const found = viewer.current?.proteinAt?.(hit) ?? null, box = viewer.proteins ?? (found && (viewer.proteins = make(viewer)));
  if (!box) return false;
  if (!found || (!tapped && found.mark === box.away)) {
    if (!found) box.away = null;
    hide(viewer);
    return false;
  }
  box.away = null;
  if (box.shown !== found.mark || tapped) {
    box.shown = found.mark;
    box.name.replaceChildren(...[
      h("p", { class: "protein-title" }, found.name),
      h("p", { class: "protein-job" }, found.token ? dot(found.token) : null, found.job),
      h("p", {}, found.copies),
      h("p", {}, found.size),
      found.where ? h("p", {}, found.where) : null,
      found.stands ? h("p", {}, found.stands) : null,
      found.source ? h("p", { class: "protein-source" }, found.source) : null,
      tapped && found.within ? h("button", { class: "protein-within", type: "button", onclick: () => (hide(viewer), viewer.select(found.within.id)) }, `Open ${found.within.label}`) : null,
    ].filter(Boolean));
    box.name.hidden = false;
  }
  // Beside the pointer, wholly inside the picture; over the finger that tapped, not under it.
  const { offsetWidth: wide, offsetHeight: tall } = box.name, room = 8;
  const x = Math.min(at.x + 16, viewer.offsetWidth - wide - room), y = tapped ? at.y - tall - 22 : at.y + 16;
  box.name.style.left = `${Math.max(room, x)}px`;
  box.name.style.top = `${Math.max(room, y + tall > viewer.offsetHeight - room || y < room ? (tapped ? at.y + 26 : at.y - tall - 12) : y)}px`;
  return true;
}

export const PROTEIN_KEY_CSS = `
.protein-dot { display: inline-block; flex: none; width: 12px; height: 12px; border-radius: 50%; box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--fg) 38%, transparent); }
.protein-key { position: absolute; top: var(--key-top, 64px); right: max(16px, env(safe-area-inset-right, 0px)); z-index: 1; display: grid; justify-items: end; gap: 6px; width: 242px; }
.protein-key[hidden], .has-panel .protein-key { display: none; }
.protein-body { width: 100%; padding: 10px 12px 9px; }
.protein-title { font-family: var(--font-display); font-size: 14px; font-weight: 600; line-height: 1.3; }
.protein-lead, .protein-words { font-size: 12px; line-height: 1.4; }
.protein-body ul { display: grid; gap: 3px; margin: 6px 0; font-size: 13px; line-height: 1.35; }
.protein-row { display: grid; grid-template-columns: 12px 1fr auto; align-items: center; gap: 8px; }
.protein-row.is-counted { margin-top: 3px; padding-top: 5px; border-top: 1px solid var(--line); }
.protein-count { font-variant-numeric: tabular-nums; white-space: nowrap; }
.protein-more { margin-top: 5px; font-size: 12px; color: var(--accent); }
.protein-toggle { display: none; align-items: center; gap: 12px; min-height: 44px; padding: 0 14px; font-weight: 500; }
.protein-toggle .chevron { transform: rotate(45deg); margin-top: -4px; }
.is-open > .protein-toggle .chevron { transform: rotate(-135deg); margin-top: 3px; }
.is-short .protein-words, .is-tight .protein-more { display: none; }
.is-tight .protein-body { padding: 8px 12px; }
.is-tight .protein-body ul { gap: 1px; margin: 4px 0 0; }
.protein-key.is-folded .protein-toggle { display: flex; }
.protein-key.is-folded:not(.is-open) { width: auto; }
.protein-key.is-folded:not(.is-open) .protein-body { display: none; }
.proteins-open .protein-key.is-folded { z-index: 3; }
.protein-name { position: absolute; z-index: 6; pointer-events: none; display: grid; gap: 2px; max-width: 264px; padding: 9px 12px; font-size: 12.5px; line-height: 1.4; }
.protein-name[hidden] { display: none; }
.protein-name .protein-title { overflow-wrap: anywhere; }
.protein-job { display: flex; align-items: center; gap: 7px; font-weight: 500; }
.protein-source { font-size: 12px; color: var(--muted); }
/* A note written in the picture stands on many colours there: it has the ground that a name has. */
.among-proteins .label-note { color: var(--fg); background: color-mix(in srgb, var(--bg) 78%, transparent); padding: 1px 6px; border-radius: 5px; }
.protein-within { pointer-events: auto; justify-self: start; min-height: 44px; margin: 3px 0 -4px; padding: 0 2px; font-weight: 500; color: var(--accent); text-decoration: underline; text-underline-offset: 3px; }
@media ${WIDE_PAGE} {
  .has-proteins:not(.has-panel) .rail { top: var(--rail-top, 50%); transform: none; }
  .has-proteins.proteins-open .rail { visibility: hidden; }
}
@media ${PHONE_PAGE} {
  .protein-key { display: contents; }
  .protein-toggle { position: absolute; top: var(--key-top, 120px); right: max(16px, env(safe-area-inset-right, 0px)); }
  .protein-body { position: absolute; top: max(68px, calc(var(--bar-height, 0px) + 8px)); left: max(16px, env(safe-area-inset-left, 0px)); width: min(236px, calc(100% - 154px)); padding: 10px 10px 9px; z-index: 3; }
  .protein-row { gap: 6px; }
  .protein-count { white-space: normal; text-align: right; }
  .protein-body .protein-words { display: none; }
  .protein-body .protein-more { min-height: 44px; margin: 0; align-items: center; }
  .has-proteins.proteins-open .view { visibility: hidden; }
}
`;
