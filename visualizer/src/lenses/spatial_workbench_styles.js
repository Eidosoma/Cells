// The styles of the charts' workbench of the spatial replay's view (spatial_workbench.js), and of what the card shows
// of it (spatial_card.js: its door, and what the steps stop at).
//
// Where the bench stands. On a wide window it is a card at the picture's right, from under the bar to above the
// timeline, and the picture is fitted to the room it leaves (SpatialWorkbench.room); with a part's panel open it
// stands beside the panel, narrower; "Wide" lays it over the picture from the card's edge. On a phone it lies over the
// picture between the bar and the timeline. It never reaches the timeline: the bench sets its own foot a little above
// the timeline's head, wherever the page has put the timeline (SpatialWorkbench.place); the feet given here hold
// until it has, and where no timeline stands.
//
// A chart's colours are written into it (src/charts/scene.js: THEMES), so that the page draws what a file holds; these
// rules colour only what is the page's own: the cursor, the stretch being dragged, the controls.

import { PHONE_PAGE } from "../core/border.js";

export const WORKBENCH_STYLES = `
.sp-bench{position:absolute;z-index:2;box-sizing:border-box;display:flex;flex-direction:column;gap:6px;padding:10px 12px 8px;top:64px;right:max(16px,env(safe-area-inset-right,0px));bottom:calc(104px + env(safe-area-inset-bottom,0px));width:min(560px,44%);font-size:12px;background:var(--bg-raised);--sp-arm-0:var(--accent);--sp-arm-1:#c5771f}
.sp-bench[hidden]{display:none}
.has-panel .sp-bench{right:calc(max(16px,env(safe-area-inset-right,0px)) + 376px);width:min(440px,32%)}
.sp-bench.is-wide{left:300px;width:auto}
.sp-bench-head{display:grid;grid-template-columns:minmax(0,1fr);gap:5px;flex:none}
.sp-bench-bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.sp-bench-title{margin:0 4px 0 0;font-family:var(--font-display);font-size:14px;font-weight:600}
.sp-bench .run-select{width:auto;min-width:0;max-width:100%;padding:4px 6px;font-size:12px}
.sp-bench-add{flex:1 1 150px}
.sp-bench-group{display:inline-flex;align-items:center;gap:4px}
.sp-bench-label{font-size:12px;font-weight:650;color:var(--muted)}
.sp-bench button{border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:4px 7px;font:inherit;font-size:12px;cursor:pointer}
.sp-bench button[aria-pressed="true"]{background:var(--fg);color:var(--bg-raised)}
.sp-bench button:focus-visible,.sp-bench select:focus-visible,.sp-bench summary:focus-visible,.sp-bench input:focus-visible,.sp-bench-chart:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.sp-bench-close{margin-left:auto}
.sp-bench-runs{margin:0;display:flex;flex-wrap:wrap;align-items:center;gap:4px 6px;font-size:12px;line-height:1.4}
.sp-bench-arm{display:inline-flex;align-items:center;gap:6px;min-width:0}
.sp-bench-key{flex:none;width:18px;height:0;border-top:2.6px solid var(--sp-arm-0);border-radius:2px}
.sp-bench-key.sp-arm-1{border-top:1.4px solid var(--sp-arm-1);box-shadow:0 0 0 .6px var(--sp-arm-1)}
.sp-bench-run{margin-right:8px;font-weight:600}
.sp-bench-lineup{flex-basis:100%;color:var(--muted);font-size:12px}
.sp-bench-said{margin:0;min-height:1.4em;font-size:12px;line-height:1.4;color:var(--muted)}
.sp-bench-copy{display:grid;gap:5px;justify-items:start}
.sp-bench-copy[hidden]{display:none}
.sp-bench-copy-text{width:100%;box-sizing:border-box;font:12px/1.35 ui-monospace,Menlo,Consolas,monospace;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:5px;resize:vertical}
.sp-bench-copy-picture{max-width:100%;max-height:180px;border:1px solid var(--line);border-radius:6px}
.sp-bench-scroll{flex:1 1 auto;min-height:0;overflow-y:auto;overflow-x:hidden;overscroll-behavior:contain;scrollbar-gutter:stable;scroll-padding-bottom:var(--sp-axis,64px);display:flex;flex-direction:column}
.sp-bench-ruler{height:0;flex:none}
.sp-bench-list{flex:1 0 auto;display:grid;align-content:start;gap:2px}
.sp-bench-empty{margin:8px 0;color:var(--muted)}
.sp-bench-chart{margin:0;padding:4px 0 2px;border-top:1px solid var(--line);position:relative}
.sp-bench-chart:first-child{border-top:0}
.sp-bench-pic{display:block;width:100%;height:auto;cursor:crosshair;touch-action:pan-y;user-select:none;-webkit-user-select:none}
.sp-bench-chart[data-kind="pair"] .sp-bench-pic{cursor:pointer}
.sp-bench-plotbox{position:relative}
.sp-bench-cursor{position:absolute;width:1px;margin-left:-.5px;background:var(--fg);pointer-events:none}
.sp-bench-pick{fill:var(--accent);opacity:.18;pointer-events:none}
.sp-bench-marker{fill:none;stroke-width:2;pointer-events:none}
.sp-bench-marker.sp-arm-0{stroke:var(--sp-arm-0)}.sp-bench-marker.sp-arm-1{stroke:var(--sp-arm-1)}
.sp-bench-tools{display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:flex-end;gap:5px;margin-bottom:2px}
.sp-bench-tools button,.sp-bench-change{padding:2px 6px;font-size:12px}
.sp-bench-edit{margin-right:auto;min-width:0;max-width:100%}
.sp-bench-change{display:inline-block;border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);cursor:pointer;list-style:none}
.sp-bench-change::-webkit-details-marker{display:none}
.sp-bench-edit[open] .sp-bench-change{background:var(--fg);color:var(--bg-raised)}
.sp-bench-fields{display:grid;gap:7px;margin:6px 0 4px;padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--bg)}
.sp-bench-fields label{display:grid;gap:3px}
.sp-bench-fields label>span{font-size:12px;font-weight:650;color:var(--muted)}
.sp-bench-fields .run-select{width:100%}
.sp-bench-series{margin:3px 0 5px;padding:0;list-style:none;display:grid;gap:3px}
.sp-bench-series li{display:flex;align-items:center;justify-content:space-between;gap:6px}
.sp-bench-series li>span{flex:1 1 auto;min-width:0;overflow-wrap:anywhere}
.sp-bench-series .sp-bench-member{flex:0 1 auto;width:auto;max-width:50%}
.sp-bench-scale{display:grid;grid-template-columns:repeat(auto-fit,minmax(96px,1fr));gap:6px;align-items:end}
.sp-bench-scale input{width:100%;box-sizing:border-box;padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);font:inherit;font-size:12px}
.sp-bench-axis{flex:none;position:sticky;bottom:0;background:var(--bg-raised);border-top:1px solid var(--line);padding-top:2px}
.sp-bench-axis[hidden]{display:none}
.sp-bench-axis svg{display:block;width:100%;height:auto}
.sp-dots{stroke-width:3;stroke-linecap:round}
.sp-dots.sp-arm-0{stroke:var(--sp-arm-0)}.sp-dots.sp-arm-1{stroke:var(--sp-arm-1)}
.sp-marks{stroke-linecap:round}
.sp-marks.sp-arm-0{stroke:var(--sp-arm-0)}.sp-marks.sp-arm-1{stroke:var(--sp-arm-1)}
.sp-state-mixed{opacity:.45}
.sp-chart-said{margin:2px 0 0;font-size:12px;line-height:1.35;color:var(--muted)}
.sp-chart-ask{margin-top:4px;border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:5px 7px;font:inherit;font-size:12px;cursor:pointer}
.sp-chart-ask:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.sp-bench-door{display:grid;gap:4px}
.sp-bench-open{border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:6px 8px;font:inherit;cursor:pointer;text-align:left}
.sp-bench-open[aria-expanded="true"]{background:var(--fg);color:var(--bg-raised)}
.sp-bench-open:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.sp-bench-hint,.sp-steps-said{margin:0;font-size:12px;line-height:1.4;color:var(--muted)}
.sp-steps-choice{display:grid;gap:3px}
.sp-steps-choice>span{font-size:12px;font-weight:650;color:var(--muted)}
.sp-stepping{display:grid;gap:5px}
@media ${PHONE_PAGE}{
  .sp-bench,.sp-bench.is-wide,.has-panel .sp-bench{left:max(12px,env(safe-area-inset-left,0px));right:max(12px,env(safe-area-inset-right,0px));width:auto;top:max(118px,calc(var(--bar-height,0px) + 58px));bottom:calc(164px + env(safe-area-inset-bottom,0px));z-index:4;padding:8px 9px 6px}
  /* Over a panel's sheet the room is less than the bench's own head: the whole card then scrolls, and nothing of it stands over the timeline. */
  .has-panel .sp-bench{bottom:calc(var(--sheet,56%) + 156px);overflow:hidden auto;overscroll-behavior:contain}
  .has-panel .sp-bench-scroll{flex:none;overflow:visible}
  .has-panel .sp-bench-axis{position:static}
  .sp-bench-wide{display:none}
  .sp-bench button{padding:6px 8px}
  .sp-bench-tools button,.sp-bench-change{padding:5px 8px}
}
`;
