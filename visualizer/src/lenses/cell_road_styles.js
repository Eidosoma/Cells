// What the Scale card wears beside its own (ui/styles.js) where a living cell has one road through all the scales (cell_road.js): the line with its knob, and the
// switch of the motion. For a finger the line has a column of its own, 44 px wide, beside the names.

import { PHONE_PAGE, WIDE_PAGE } from "../core/border.js";

export const ROAD_STYLES = `
.rail.has-road { --road: 28px; }
.rail.has-road button[data-stop] { grid-template-columns: calc(var(--road) - 16px) auto; }
.rail.has-road button[data-stop]::before { background: var(--bg-raised, #fff); }
.rail .rail-motion { display: grid; margin-top: 4px; padding-top: 4px; border-top: 1px solid var(--line); }
/* The speed under it: a line with a dot for each to choose from. */
.rail-speed { display: grid; gap: 2px; padding: 4px 8px 6px; font-weight: 500; white-space: nowrap; color: var(--fg); }
.rail-speed input { --dot: radial-gradient(circle, var(--muted) 2.5px, transparent 3px); width: 0; min-width: 100%; height: 20px; margin: 0; padding: 0; -webkit-appearance: none; appearance: none; cursor: grab; touch-action: pan-y; background: var(--dot) 0 50% / 16px 16px no-repeat, var(--dot) 25% 50% / 16px 16px no-repeat, var(--dot) 50% 50% / 16px 16px no-repeat, var(--dot) 75% 50% / 16px 16px no-repeat, var(--dot) 100% 50% / 16px 16px no-repeat, linear-gradient(color-mix(in srgb, var(--muted) 45%, transparent) 0 0) 50% 50% / calc(100% - 16px) 2px no-repeat; }
.rail-speed input:active { cursor: grabbing; }
.rail-speed input::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; box-sizing: border-box; width: 16px; height: 16px; border: 3px solid var(--bg-raised, #fff); border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 1px var(--fg); }
.rail-speed input::-moz-range-thumb { box-sizing: border-box; width: 16px; height: 16px; border: 3px solid var(--bg-raised, #fff); border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 1px var(--fg); }
.rail-speed:has(input:disabled) { opacity: 0.45; }
.rail-speed input:disabled { cursor: default; }
.scale-road { position: absolute; left: 6px; width: var(--road); margin: 0; padding: 0; background: none; -webkit-appearance: none; appearance: none; writing-mode: vertical-lr; direction: ltr; cursor: grab; touch-action: none; }
.scale-road:active { cursor: grabbing; }
.scale-road::-webkit-slider-runnable-track { width: 2px; height: 100%; margin: 0 auto; background: color-mix(in srgb, var(--muted) 45%, transparent); border-radius: 1px; }
.scale-road::-moz-range-track { width: 2px; background: color-mix(in srgb, var(--muted) 45%, transparent); border-radius: 1px; }
.scale-road::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; box-sizing: border-box; width: 16px; height: 16px; margin-left: -7px; border: 3px solid var(--bg-raised, #fff); border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 1px var(--fg); }
.scale-road::-moz-range-thumb { box-sizing: border-box; width: 16px; height: 16px; border: 3px solid var(--bg-raised, #fff); border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 1px var(--fg); }
/* The way of one molecule that was pressed (cell_living.js), over the picture and under its names; and what its card says of it first. */
.trail { position: absolute; left: 0; top: 0; pointer-events: none; }
.trail-said { display: grid; grid-template-columns: auto auto; justify-content: space-between; gap: 8px; margin: 0 0 12px; padding: 10px 12px; border-radius: 10px; background: color-mix(in srgb, var(--fg) 6%, transparent); }
.trail-said button:first-child[aria-pressed="true"] { background: var(--fg); color: var(--bg); }
.trail-said button + button[aria-pressed] { background: none; color: var(--fg); } /* the motion is on as a rule: its word says it, and it does not outshine the first */
.trail-said p { margin: 0; min-height: 3em; line-height: 1.5; white-space: pre-line; font-variant-numeric: tabular-nums; }
.trail-said p, .trail-said .rail-speed { grid-column: 1 / -1; }
.trail-said .rail-speed { grid-template-columns: auto minmax(0, 1fr); align-items: center; gap: 12px; padding: 0; }
.trail-said .rail-speed span { min-width: 7.4em; }
/* At the molecules a sentence keeps a plate behind it on the plain ground too: proteins go past under it. */
.frame:not([data-ground]):has(.rail.has-road button[data-stop="molecule"][aria-pressed="true"]) .label-note { --plate: color-mix(in srgb, var(--bg) 78%, transparent); color: var(--fg); background: var(--plate); box-shadow: 0 0 0 3px var(--plate); border-radius: 5px; }
@media ${PHONE_PAGE}, (max-height: 500px), (pointer: coarse) {
  .rail.has-road { --road: 44px; }
  .rail.has-road .rail-motion button, .rail-speed input { min-height: 44px; }
  .rail-speed { gap: 0; padding-bottom: 0; }
  .trail-said button { min-height: 44px; }
  .trail-said { row-gap: 2px; padding-bottom: 0; }
}
@media ${PHONE_PAGE} { .rail-speed { font-size: 12.5px; } }
/* In a low window (a phone on its side) the switch and the speed stand beside the levels, not under them, where the card would be taller than the window. */
@media (max-height: 500px) {
  .trail-said { margin-bottom: 8px; padding-top: 4px; }
  .rail.has-road { grid-template-columns: auto auto; column-gap: 6px; }
  .rail.has-road > button, .rail.has-road > .rail-note, .rail.has-road > .rail-title { grid-column: 1; }
  .frame .rail.has-road > .rail-motion { position: static; grid-column: 2; grid-row: 1 / span 12; align-content: start; margin: 0; padding: 0 0 0 6px; border-top: 0; border-left: 1px solid var(--line); }
}
/* A wide window too low for the card (a phone on its side): folded behind its button, as on a phone upright, which stands in the page's own row beside the Graphics'. */
@media ${WIDE_PAGE} and (max-height: 500px) {
  .frame:has(.rail.has-road) .rail-toggle { display: flex; flex: none; align-items: center; gap: 12px; padding: 0 14px; min-height: 44px; font-weight: 500; white-space: nowrap; pointer-events: auto; }
  .frame:has(.rail.has-road) .rail-toggle .seg-label { display: none; }
  .frame:has(.rail.has-road) .rail-toggle .chevron { transform: rotate(45deg); margin-top: -4px; }
  .frame:has(.rail.has-road) .rail-toggle.is-open .chevron { transform: rotate(-135deg); margin-top: 3px; }
  .frame:not(.rail-open) .rail.has-road, .frame.has-panel:has(.rail.has-road) .rail-toggle { display: none; }
  .frame.rail-open .rail.has-road { top: 62px; right: 272px; transform: none; z-index: 2; }
  .rail.has-road .rail-title { display: none; }
}
`;
