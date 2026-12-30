// What the Scale card wears beside its own (ui/styles.js) where a living cell has one road through all the scales (cell_road.js): the line with its knob, and the
// switch of the motion. For a finger the line has a column of its own, 44 px wide, beside the names.

export const ROAD_STYLES = `
.rail.has-road { --road: 28px; }
.rail.has-road button[data-stop] { grid-template-columns: calc(var(--road) - 16px) auto; }
.rail.has-road button[data-stop]::before { background: var(--bg-raised, #fff); }
.rail .rail-motion { display: grid; margin-top: 4px; padding-top: 4px; border-top: 1px solid var(--line); }
.scale-road { position: absolute; left: 6px; width: var(--road); margin: 0; padding: 0; background: none; -webkit-appearance: none; appearance: none; writing-mode: vertical-lr; direction: ltr; cursor: grab; touch-action: none; }
.scale-road:active { cursor: grabbing; }
.scale-road::-webkit-slider-runnable-track { width: 2px; height: 100%; margin: 0 auto; background: color-mix(in srgb, var(--muted) 45%, transparent); border-radius: 1px; }
.scale-road::-moz-range-track { width: 2px; background: color-mix(in srgb, var(--muted) 45%, transparent); border-radius: 1px; }
.scale-road::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; box-sizing: border-box; width: 16px; height: 16px; margin-left: -7px; border: 3px solid var(--bg-raised, #fff); border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 1px var(--fg); }
.scale-road::-moz-range-thumb { box-sizing: border-box; width: 16px; height: 16px; border: 3px solid var(--bg-raised, #fff); border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 1px var(--fg); }
/* At the molecules a sentence keeps a plate behind it on the plain ground too: proteins go past under it. */
.frame:not([data-ground]):has(.rail.has-road button[data-stop="molecule"][aria-pressed="true"]) .label-note { --plate: color-mix(in srgb, var(--bg) 78%, transparent); color: var(--fg); background: var(--plate); box-shadow: 0 0 0 3px var(--plate); border-radius: 5px; }
@media (max-width: 760px), (max-height: 500px), (pointer: coarse) {
  .rail.has-road { --road: 44px; }
  .rail.has-road .rail-motion button { min-height: 44px; }
}
/* A wide window too low for the card (a phone on its side): folded behind its button, as on a phone upright, which stands in the page's own row beside the Graphics'. */
@media (min-width: 761px) and (max-height: 500px) {
  .frame:has(.rail.has-road) .rail-toggle { display: flex; flex: none; align-items: center; gap: 12px; padding: 0 14px; min-height: 44px; font-weight: 500; white-space: nowrap; pointer-events: auto; }
  .frame:has(.rail.has-road) .rail-toggle .seg-label { display: none; }
  .frame:has(.rail.has-road) .rail-toggle .chevron { transform: rotate(45deg); margin-top: -4px; }
  .frame:has(.rail.has-road) .rail-toggle.is-open .chevron { transform: rotate(-135deg); margin-top: 3px; }
  .frame:not(.rail-open) .rail.has-road, .frame.has-panel:has(.rail.has-road) .rail-toggle { display: none; }
  .frame.rail-open .rail.has-road { top: 62px; right: 272px; transform: none; z-index: 2; }
  .rail.has-road .rail-title { display: none; }
}
`;
