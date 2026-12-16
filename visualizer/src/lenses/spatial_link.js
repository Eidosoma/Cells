// What the page's address says of the view beyond the choices each part writes for itself (VIEWER_AND_PACKAGER.md,
// section 18.26): the part kept in the middle (`centre`), the runs shown where no other word gives them (`runs`), the
// camera where it stands (`azimuth`, `polar`, `distance`, and `target` and `up`), and the link to the view as it stands
// that the card's "Copy a link to this view" gives (`linkWords`).
//
//   centre=<entity id>        the part kept in the middle: an entity of a run shown, or a member of a population
//                             (`<population>:<number>`, as a chart's series names one); one no run shown declares, or one
//                             with no frame of its own, is said on the card and not applied
//   centre=origin             nothing kept in the middle (the card's "The run's own origin"): written only where a package's
//                             hint would otherwise keep a part there (in the copied link, where a body model is drawn,
//                             which keeps one by itself). A part whose id is `origin` is not named by the word.
//   runs=<run id>[,<run id>]  the runs shown, first and beside it: written only where the arms differ from those the rest
//                             of the address opens on (a run or a repeat chosen by hand); one the package has not is said
//   target=<x>,<y>,<z>        what the camera looks at, in the picture's own units (a pan moves it; a preset sets its own)
//   up=<x>,<y>,<z>            the camera's up, where it is not the page's (a preset's): held until the visitor moves the
//                             camera, then turned back to the page's, as a preset's is (spatial_presets.js, holdUp)
//   picture=room              the camera's picture of the whole window drawn smaller into the room the page's cards leave,
//                             as a camera preset's is (core/stage.js, setDrawInto; VIEWER_AND_PACKAGER.md, section 18.28):
//                             written by the copied link while it is so drawn, and read only beside the camera's words.
//                             Without it the camera's words draw the picture as they always did, so that links given out
//                             before it open as they did. It names the picture, not the camera: the camera's words alone
//                             say where the camera stands.
//
// Each keeps the hint's own from being applied, as the other words do (spatial_hints.js, ADDRESS_WORDS). A number is
// written as JavaScript writes it (String), so that it reads back as the same 64 bits.
//
// The copied link (`linkWords`) is the page's address with every choice of the view stated outright, and
// `opening=viewer`: no item of a package's hint is applied on it, so that what the visitor let go of (a field, a colour,
// what moved, the trails, the part chosen, the charts, the part kept in the middle) stays let go, and a word absent is
// none. It carries the time and its side (it opens paused there), and the camera's five words. What it does not carry
// is LINK_LEAVES.

import { isEntityId, viewDeclares } from "../spatial/presentation.js";
import { formatCharts } from "../charts/request.js";
import { OWN_OPENING } from "./spatial_hints.js";
import { PAGE_UP } from "./spatial_presets.js";
import { partLabel } from "./spatial_path.js";

/** The centre's word for nothing kept in the middle: the card's "The run's own origin". */
export const CENTRE_ORIGIN = "origin";
/** The word `picture`'s one value: the picture drawn into the room the page's cards leave. */
export const PICTURE_ROOM = "room";

/** What the copied link cannot carry, in the card's words (VIEWER_AND_PACKAGER.md, section 18.26). */
export const LINK_LEAVES = Object.freeze([
  "how the runs are lined up",
  "a camera preset by its name (the link carries where the camera stands)",
  "the path's view brought to the body",
  "the charts laid wide",
  "what the steps stop at",
  "the card's own chart",
  "measuring from a part",
  "the charts a closed bench keeps",
]);

const NUMBER = /^-?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/;
const numberOf = (words) => (typeof words === "string" && NUMBER.test(words) ? Number(words) : NaN);
const three = (words) => {
  const parts = String(words ?? "").split(",").map(numberOf);
  return parts.length === 3 && parts.every(Number.isFinite) ? parts : null;
};

/**
 * The camera's words of an address (`get(name)` gives a word, or null): { azimuth, polar, distance, target, up }, each
 * where it is given and reads as a finite number (three, for `target` and `up`; an up of no length is none); null where
 * none is. `target` and `up` are arrays.
 */
export function cameraOf(get) {
  const camera = {};
  for (const name of ["azimuth", "polar", "distance"]) {
    const value = numberOf(get(name));
    if (Number.isFinite(value)) camera[name] = value;
  }
  const target = three(get("target")), up = three(get("up"));
  if (target) camera.target = target;
  if (up && Math.hypot(...up) > 0) camera.up = up;
  return Object.keys(camera).length ? camera : null;
}

/** The camera's words as it stands: all five, `up` only where it is not the page's. */
export function cameraWords(stage) {
  const rig = stage?.rig, camera = stage?.camera;
  if (!rig || !camera) return {};
  const up = [camera.up.x, camera.up.y, camera.up.z], own = up.every((value, k) => value === PAGE_UP[k]);
  return { azimuth: String(rig.azimuth), polar: String(rig.polar), distance: String(rig.distance), target: [rig.target.x, rig.target.y, rig.target.z].map(String).join(","), up: own ? null : up.map(String).join(",") };
}

/**
 * The part kept in the middle that the address asks for (`word`), for the arms shown: { follow } (an id, or null for
 * CENTRE_ORIGIN), or { refusal } in words, where it names no part a run shown declares with a place of its own.
 */
export function centreFor(word, arms) {
  if (word === CENTRE_ORIGIN) return { follow: null };
  if (!isEntityId(word)) return { refusal: `The address's centre=${word} names no part (an id, or a member of a population as <population>:<number>): nothing is kept in the middle by it.` };
  const arm = arms.find((one) => viewDeclares(one.run.view, word));
  if (!arm) return { refusal: `The address asks to keep “${word}” in the middle, which no run shown declares: it is not applied.` };
  const entity = arm.run.entities.get(word);
  if (entity && !entity.frame_id) return { refusal: `The address asks to keep “${partLabel(arm.run, word)}” in the middle, which has no frame of its own to keep there: it is not applied.` };
  return { follow: word };
}

/** The runs the address names (`runs=a,b`): their ids, at most two, each once; or null for none. */
export function parseRuns(words) {
  const ids = [...new Set(String(words ?? "").split(",").map((one) => one.trim()).filter(Boolean))];
  return ids.length ? ids : null;
}

/**
 * The runs an address opens on with no `runs` word: those of the comparison it names (`compare`); else, where a
 * package's hint applies (`hinted`) and names runs or a comparison, the hint's; else the package's own opening.
 */
export function openedRuns(view, { compare = null, hinted = false } = {}) {
  const arms = (list) => list.map((arm) => arm.run_id).filter((id) => id !== null);
  const item = (id) => view.comparing.list().find((one) => one.comparison.comparison_id === id) ?? null;
  if (compare && item(compare)) return arms(item(compare).arms);
  const hints = view.hints;
  if (hinted && hints?.applies()) {
    const opening = hints.found.opening;
    if (opening.comparison_id !== null && item(opening.comparison_id)) return arms(item(opening.comparison_id).arms);
    if (Object.hasOwn(view.pkg?.presentation?.document?.opening ?? {}, "run_ids")) return arms(opening.arms);
  }
  return arms(view.pkg?.opening?.arms ?? []);
}

/** The value of `runs` for the arms shown: their ids, where they differ from those the rest of the address opens on; else null. */
export function runsWord(view, { compare = null, hinted = false } = {}) {
  if (!view.pkg || !view.arms.length) return null;
  const shown = view.arms.map((arm) => arm.run.id), opened = openedRuns(view, { compare, hinted });
  return shown.length === opened.length && shown.every((id, k) => id === opened[k]) ? null : shown.join(",");
}

/**
 * The copied link's own words (the page puts the package and the page's own words with them: src/ui/viewer.js,
 * linkAddress): `opening=viewer` and every choice of the view stated outright, with the time, the side, the part chosen
 * and the camera as it stands. A word absent is none.
 */
export function linkWords(view) {
  const words = view.addressWords(), bench = view.workbench, compare = words.compare || null;
  return {
    ...words,
    opening: OWN_OPENING,
    charts: bench.open && bench.charts.length ? formatCharts({ charts: bench.charts, window: bench.window }) : null,
    // With no hint applied, a body model keeps a part in the middle by itself where none is asked: the model's own is left
    // to it, and none is said where a model is drawn.
    centre: view.follow ? (view.follow === view.bodies.followed ? null : view.follow) : view.bodies.id ? CENTRE_ORIGIN : null,
    runs: runsWord(view, { compare, hinted: false }),
    select: view.selected,
    time: String(view.player.time),
    side: view.player.side === "before" ? "before" : null,
    ...cameraWords(view.stage),
    // The picture drawn into the room (a preset's, or a link's that said so), so that the link opens on the same picture.
    picture: view.stage?.drawInto ? PICTURE_ROOM : null,
  };
}
