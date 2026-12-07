// The legend of the spatial replay's view (src/lenses/spatial.js): what each finish, each mark and each tone stands
// for, and the notes that say how the picture is to be read (docs/spatial_replay_v2/SPECIFICATION.md, sections 10.2
// and 13; schema/QUANTITY_LAYERS.md, rules 4, 6 and 11). The words that the numbers are invented come first, as on the
// picture, for as long as the package is shown.
//
// A function, not a class: the legend holds nothing of its own, and is read from the view at each build of the page's
// chrome. A new key is one item in `items`; a new note one line in the notes, in both the plain and the coloured lists
// where it must be said in both. Where a run's body is drawn with one of the viewer's body models, the keys are of
// what is in the picture: the model's own key and words (src/lenses/spatial_body.js), and no key of the declared
// shapes it stands in place of.

import { placeOf } from "../bodies/binding.js";
import { bodyLegend } from "./spatial_body.js";
import { pathLegend } from "./spatial_path.js";
import { lineupWords } from "./spatial_words.js";

/** The legend for the view as it now stands: { title, items, note, example, scale? } (src/ui/legend.js). */
export function legendOf(view) {
  const pkg = view.pkg, arms = view.arms;
  // A body model drawn, and the shapes that are in the picture: not those of the entities the model draws.
  const model = bodyLegend(view);
  // A part's path drawn: its own key and words (src/lenses/spatial_path.js).
  const path = pathLegend(view);
  const shapesOf = (arm) => [...arm.run.shapes.values()].filter((shape, i) => !arm.scene?.modelled[i]);
  const illustrated = arms.some((arm) => shapesOf(arm).some((shape) => shape.origin?.kind === "illustrative"));
  const unplaced = arms.reduce((sum, arm) => sum + (arm.scene?.unplaced ?? 0), 0);
  const all = arms.flatMap(shapesOf);
  const recorded = all.some((shape) => shape.kind !== "marker" && shape.origin?.kind !== "illustrative");
  const drawnAs = all.some((shape) => shape.kind !== "marker" && shape.origin?.kind === "illustrative");
  const points = all.some((shape) => shape.kind === "marker" && !arms.some((arm) => arm.scene?.rings.some((ring) => ring.shape === shape)));
  // While colour carries a quantity, the swatches of the finishes are drawn without a tone of their own: the colour is the quantity's.
  const colouring = view.colouring, form = colouring ? "-form" : "";
  // A mark that keeps its own tone while its part is coloured keeps its own swatch too.
  const kept = colouring && arms.some((arm) => arm.scene?.shapes.some((shape, i) => shape.kind === "marker" && !arm.scene.covered[i] && !arm.scene.modelled[i]));
  const markForm = colouring && !kept ? "-form" : "";
  // While colour carries a quantity the scale takes the legend's room: each key keeps to one short line there.
  const items = [
    ...(model ? model.items : []),
    ...(path ? path.items : []),
    ...(recorded ? [{ label: colouring ? "Recorded shape: glossy" : "A shape the run records: smooth and glossy", swatch: `sp-simulated${form}`, passive: true }] : []),
    ...(drawnAs ? [{ label: colouring ? "Illustration: not a run" : "Illustration: not a run. Matte, with fine rings", swatch: `sp-context${form}`, passive: true }] : []),
    // A mark that keeps its own tone on a coloured part says so by its swatch, which keeps the mark's tone.
    ...(arms.some((arm) => arm.scene?.rings.length) ? [{ label: colouring ? "A turning mark" : "A mark that turns with a recorded angle", swatch: `sp-mark${markForm}`, passive: true }] : []),
    ...(points ? [{ label: colouring ? "A point: no size in the run" : "A point: it has no size in the run", swatch: `sp-mark${markForm}`, passive: true }] : []),
  ];
  const colourNotes = [];
  if (colouring) {
    const scenes = arms.map((arm) => arm.scene).filter(Boolean);
    const coloured = scenes.flatMap((scene) => scene.shapes.filter((shape, i) => scene.covered[i]));
    // A model takes the colour at the place of the port the quantity is recorded for, and is faint glass everywhere else.
    const carried = Boolean(model) && scenes.some((scene) => scene.body && placeOf(scene.body.binding, colouring.track));
    const faded = Boolean(model) || scenes.some((scene) => scene.shapes.some((shape, i) => !scene.covered[i] && shape.kind !== "marker" && !scene.modelled[i]));
    items.push({ label: "No value at this time", swatch: "sp-blank", passive: true });
    if (faded) items.push({ label: "Glass: not recorded here", swatch: "sp-faded", passive: true });
    if (carried || coloured.some((shape) => shape.origin?.kind === "illustrative" && shape.kind !== "marker")) colourNotes.push("A coloured illustration: its colour is the recorded quantity, its form an illustration.");
    if (coloured.some((shape) => shape.kind === "tube" || shape.kind === "polyline") && colouring.track.onPoints) colourNotes.push("Along a tube, each point's value colours the half of each link beside it.");
  } else if (view.reading) colourNotes.push("Reading the range of the quantity chosen.");
  // That the numbers are invented is said in the legend's own box, first, as on the picture (rule 6); `example` gives
  // the same words to the card where a narrow window folds the legend away.
  const notes = pkg.example ? [`${pkg.example.says}.`] : [];
  // That a model is an illustration, what of it is the run's, and that the run's own shapes are a press away (rule 11):
  // in full where the legend has the room, and in the words that stay in view where a scale takes it.
  if (model) notes.push(...(colouring ? model.stays : model.notes));
  // That a path is the run's saved places joined, and what its colour is: in full where the legend has the room.
  if (path) notes.push(...path.stays, ...(path.coloured ? [path.coloured] : []), ...(colouring ? [] : path.notes));
  notes.push(...colourNotes);
  const look = view.stage?.look?.says?.();
  const example = pkg.example ? pkg.example.says : null;
  // Runs lined up at an event say their offsets and its basis wherever the legend says anything (section 13.3).
  const lined = lineupWords(view.lining, arms);
  // While colour carries a quantity, the scale takes the room: the notes keep to what the colour needs, so that the
  // card above the legend keeps its values and its controls in sight.
  if (colouring) {
    if (lined) notes.push(lined);
    if (unplaced) notes.push("A part with no recorded state at this time is not drawn.");
    if (look) notes.push(look);
    // With a colour chosen the legend keeps to its shortest words, in one note; a path's words are more than that
    // note has room for beside a scale, so with a path drawn the note is split here too.
    return { title: "Reading the picture", items, note: path ? split(notes) : { text: notes.join(" ") }, example, scale: colouring.scale.legend };
  }
  if (view.traced) notes.push("No shape is recorded, so nothing is drawn: each value of one number is traced on the card through its saved samples as they are, joined, or as steps where a value is held; a missing sample or a boundary breaks the trace.");
  if (illustrated) notes.push("A shape marked as an illustration is drawn for context. The run records its motion and its quantities, not its form.");
  if (arms.length > 1) notes.push(lined ?? "The runs are side by side at equal time from each run's own start.");
  if (unplaced) notes.push("A part with no recorded state at this time is not drawn.");
  if (all.some((shape) => shape.kind === "tube" || shape.kind === "polyline")) notes.push("A curve is drawn through its recorded points and no smoother: straight from one point to the next and round at each; nothing is drawn to a point that is missing.");
  if (all.some((shape) => shape.kind === "heading_glyph")) notes.push("A heading is drawn the same all the way round: the run records where the part points, not how it is turned about that line.");
  if (all.some((shape) => shape.kind === "marker")) notes.push("A mark keeps a size of the picture's own on the screen, never wider than the part it marks nor smaller than two pixels, and shows faintly through a part in front of it.");
  if (arms.some((arm) => arm.scene?.rings.length || arm.scene?.bodies.length)) notes.push("Where a recorded angle turns a part more than a sixteenth of a turn from one drawn frame to the next, the part fades into the form its turn sweeps out, wholly past an eighth: that form, in the part's own finish, has no angle of its own.");
  if (arms.some((arm) => [...arm.run.entities.values()].some((entity) => entity.lifetime.birth_s !== null || entity.lifetime.death_s !== null))) notes.push("A part is drawn only while it is alive in the run.");
  if (!view.traced) notes.push("Light and shadow are the picture's own.");
  if (look) notes.push(look);
  // With nothing chosen to colour by, the legend's scale is the key to a recorded state's tones on a model's turning parts.
  return { title: "Reading the picture", items, note: split(notes), example, ...(model?.scale ? { scale: model.scale } : {}) };

  /**
   * The legend's note. With a model or a path drawn, the note that stays in the legend's view keeps to the marks: that
   * the numbers are invented; that the model is an illustration and whose it is, that the run's mounts are schematic
   * where they are, and that the run's own shapes are a press away (`stays`, spatial_body.js); and that a path is the
   * run's saved places joined (`stays`, spatial_path.js). The rest of the words stand above it and scroll with the
   * keys (`more`, src/ui/legend.js), so that the keys are read whole without scrolling, whatever the window. With
   * neither drawn the note is one, as it was. Where a model, a path and a colour are all there the legend is at its
   * longest, and the note that stays leaves the way back to the run's own shapes (the model's last words) to the
   * words that scroll: the card's own "Drawn as" stands above it.
   */
  function split(all) {
    if (!model && !path) return { text: all.join(" ") };
    const models = model ? (path && colouring ? model.stays.slice(0, -1) : model.stays) : [];
    const inSight = [...(pkg.example ? [all[0]] : []), ...models, ...(path?.stays ?? [])];
    return { text: inSight.join(" "), more: all.filter((words) => !inSight.includes(words)).join(" ") };
  }
}

export const LEGEND_STYLES = `
.swatch-sp-simulated{background:radial-gradient(circle at 34% 30%,color-mix(in srgb,var(--accent) 35%,#fff) 0 16%,var(--accent) 58%,color-mix(in srgb,var(--accent) 78%,#000))}
.swatch-sp-context{background:repeating-linear-gradient(0deg,var(--ghost) 0 2px,color-mix(in srgb,var(--ghost) 60%,#000) 2px 3px)}
.swatch-sp-mark{background:radial-gradient(circle at 35% 32%,#f0a6cf 0 14%,#c2478f 52%);border-radius:50%}
.swatch-sp-simulated-form{background:radial-gradient(circle at 34% 30%,#fff 0 16%,var(--plate-edge) 58%,var(--muted))}
.swatch-sp-context-form{background:repeating-linear-gradient(0deg,var(--plate-edge) 0 2px,var(--muted) 2px 3px)}
.swatch-sp-mark-form{background:radial-gradient(circle at 35% 32%,#fff 0 14%,var(--muted) 56%);border-radius:50%}
.swatch-sp-blank{background:repeating-linear-gradient(90deg,var(--muted) 0 3px,color-mix(in srgb,var(--muted) 55%,var(--bg)) 3px 6px)}
.swatch-sp-faded{background:color-mix(in srgb,var(--ghost) 22%,transparent);box-shadow:inset 0 0 0 1.5px color-mix(in srgb,var(--ghost) 70%,transparent)}
.swatch-sp-model{background:radial-gradient(circle at 36% 32%,color-mix(in srgb,var(--bio-membrane,var(--accent)) 30%,#fff) 0 20%,color-mix(in srgb,var(--bio-membrane,var(--accent)) 55%,transparent) 62%);box-shadow:inset 0 0 0 1.5px color-mix(in srgb,var(--bio-membrane,var(--accent)) 80%,transparent);border-radius:40%}
.sp-drawn-says{margin:0;line-height:1.4;font-size:11px;color:var(--muted)}
.swatch-sp-path{background:linear-gradient(to bottom,transparent 0 40%,var(--fg) 40% 60%,transparent 60%);border-radius:0}
.sp-path-views{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 4px}
.sp-path-views .pill-button{font-size:12px;padding:3px 10px}
.sp-path-views .pill-button[aria-pressed="true"]{background:color-mix(in srgb,var(--fg) 12%,transparent)}
.label-model{white-space:normal;max-width:min(640px,calc(100vw - 24px));text-align:center;line-height:1.25}
`;
