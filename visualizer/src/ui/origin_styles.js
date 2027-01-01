// The assembly view's own styles (src/lenses/lineage.js): its colour tokens, light and dark, read
// by the lens from the page, and its swatches for the list and the legend. The hook-up puts
// `originTokens` beside the page's own tokens (src/page.css) and `originCss` in the viewer's shadow
// styles; nothing else of the page changes.
//
// Three molecule types wear colour, each also with its own shape (a diamond, a cube, a
// tetrahedron) and its name: only three hues stay apart for colour-blind readers where any two can
// sit side by side, checked with a colour-vision simulation (Machado and others, 2009) against the
// page's surfaces in both themes. The other types are neutral greys, chosen to stay apart from each
// of the three; since the view stands in water (src/lenses/lipid_water.js), they were checked again
// against the water's middle (#cfe9ec light, #0d2a3c dark) on 16 November 2026: a dark grey in pale
// water, a pale grey in dark water. In pale water the orange and the green fall under 3:1 against
// the water (2.5 and 2.2), so their heads' forms and names say them too. Counts and similarity use
// one violet ramp, faint to strong, so that no type's hue stands for a number. The tails' ivory is
// no type's: every type has the same tails.

import { PHONE_PAGE } from "../core/border.js";

export const originTokens = `
:root {
  --origin-type-1: #2a78d6; --origin-type-2: #eb6834; --origin-type-3: #1baf7a;
  --origin-type-other: #4f565e; --origin-type-other-2: #5d646b; --origin-tail: #8a99aa; --origin-glow: #1f6fd0; --origin-lipid-tail: #e6d9bb;
  --origin-ramp-0: #ece9fb; --origin-ramp-1: #c8c0f3; --origin-ramp-2: #9d90e8; --origin-ramp-3: #6f5fd9; --origin-ramp-4: #4a3aa7; --origin-ramp-5: #2f237a;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --origin-type-1: #3987e5; --origin-type-2: #d95926; --origin-type-3: #199e70;
    --origin-type-other: #b8bfc6; --origin-type-other-2: #a4adb5; --origin-tail: #6f8297; --origin-glow: #5b9dee; --origin-lipid-tail: #b9aa86;
    --origin-ramp-0: #1c1a3a; --origin-ramp-1: #2f2870; --origin-ramp-2: #4a3db0; --origin-ramp-3: #7566e0; --origin-ramp-4: #a69cf0; --origin-ramp-5: #d8d3fa;
  }
}
:root[data-theme="dark"] {
  --origin-type-1: #3987e5; --origin-type-2: #d95926; --origin-type-3: #199e70;
  --origin-type-other: #b8bfc6; --origin-type-other-2: #a4adb5; --origin-tail: #6f8297; --origin-glow: #5b9dee; --origin-lipid-tail: #b9aa86;
  --origin-ramp-0: #1c1a3a; --origin-ramp-1: #2f2870; --origin-ramp-2: #4a3db0; --origin-ramp-3: #7566e0; --origin-ramp-4: #a69cf0; --origin-ramp-5: #d8d3fa;
}
`;

export const originCss = `
.swatch-origin-type-1 { background: var(--origin-type-1); transform: rotate(45deg) scale(0.82); }
.swatch-origin-type-2 { background: var(--origin-type-2); }
.swatch-origin-type-3 { background: var(--origin-type-3); clip-path: polygon(50% 4%, 100% 96%, 0 96%); border-radius: 0; }
.swatch-origin-type-other { background: var(--origin-type-other); border-radius: 50%; }
.swatch-origin-threshold { background: color-mix(in srgb, var(--accent) 30%, transparent); box-shadow: inset 0 0 0 1.5px var(--accent); height: 6px; margin-top: 3px; }
.swatch-origin-fission { background: var(--fg); border-radius: 50%; }
.swatch-origin-break { border: 2px solid var(--fg); border-radius: 50%; background: transparent; }
.swatch-origin-part { border: 1.5px solid var(--ghost); }
.swatch-origin-tail { width: 4px; height: 13px; margin-inline: 5px; border-radius: 2px; background: var(--origin-lipid-tail); box-shadow: 5px 0 0 var(--origin-lipid-tail), inset 0 0 0 1px color-mix(in srgb, var(--fg) 22%, transparent); }
.swatch-origin-halo { border-radius: 50%; background: radial-gradient(circle, color-mix(in srgb, var(--origin-glow) 75%, transparent) 0 35%, transparent 72%); }
.swatch-origin-link { width: 16px; height: 4px; margin-top: 4px; border-radius: 2px; background: linear-gradient(90deg, color-mix(in srgb, #ffc875 35%, transparent), #ffc875); box-shadow: 0 0 4px #ffc875; }
.swatch-origin-free { border-radius: 50%; background: color-mix(in srgb, var(--origin-type-other) 70%, transparent); box-shadow: 4px -3px 0 -1px color-mix(in srgb, var(--origin-type-other) 55%, transparent); transform: scale(0.8); }
/* The view's packing has three choices (Protocell, Micelle, Cluster): one row of three, so that the card stays as short as with two. Only this view's choice is named "Packing". */
.seg[aria-label^="Packing"] { grid-template-columns: repeat(3, minmax(0, 1fr)); }
/* On a phone this view's card, opened while the view plays an example, stops short of the timeline by a band where the
   example's mark can stand clear of it (placeExample in lineage.js finds that place for the mark with its margins, up to three
   lines and a step of the search); what is more of the card scrolls inside it. The timeline stands 80 px over the window's foot (styles.js). */
.card-folds.view-open.has-timeline:not(.has-panel):not(.has-trail) .view:has(.seg[aria-label^="Packing"]):has(.view-notice) { max-height: calc(100% - max(118px, calc(var(--bar-height, 0px) + 58px)) - 236px); }
/* Held sideways there is no such band under the card: the mark stands beside it. */
@media (min-width: 640px) and ${PHONE_PAGE} and (max-height: 540px) { .card-folds.view-open.has-timeline:not(.has-panel):not(.has-trail) .view:has(.seg[aria-label^="Packing"]):has(.view-notice) { max-height: calc(100% - var(--under) - var(--over)); } }
/* As wide as its longest word at the least: a law's name is one word of 230 px, and ran out past the note's own ground. */
.label-wrap { white-space: normal; min-width: min-content; max-width: 178px; text-align: center; line-height: 1.17; }
.label-own { white-space: normal; max-width: min(440px, 80vw); text-align: center; font-size: 12px; line-height: 1.3; padding: 3px 8px; border-radius: 6px; color: var(--fg); background: color-mix(in srgb, var(--bg) 82%, transparent); }
.swatch-origin-ramp { width: 46px; background: linear-gradient(90deg, var(--origin-ramp-0), var(--origin-ramp-1), var(--origin-ramp-2), var(--origin-ramp-3), var(--origin-ramp-4), var(--origin-ramp-5)); }
.origin-strengths{font-size:12px;line-height:1.45;font-variant-numeric:tabular-nums}.origin-strengths summary{cursor:pointer;font-weight:650}.origin-strengths strong{display:block;margin-top:6px}
.origin-strengths button{display:block;width:100%;text-align:left;font:inherit;color:var(--fg);background:var(--bg-raised);border:1px solid var(--line);border-radius:5px;margin:3px 0;padding:5px;cursor:pointer}
`;
