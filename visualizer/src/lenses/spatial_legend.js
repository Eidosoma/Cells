// The legend of the spatial replay's view (src/lenses/spatial.js): what each finish, each mark and each tone stands
// for, and the notes that say how the picture is to be read (docs/spatial_replay_v2/SPECIFICATION.md, sections 10.2
// and 13; schema/QUANTITY_LAYERS.md, rules 4, 6 and 11). The words that the numbers are invented come first, as on the
// picture, for as long as the package is shown.
//
// A function, not a class: the legend holds nothing of its own, and is read from the view at each build of the page's
// chrome. A new key is one item in `items`; a new note one row of NOTES, said only when what it speaks of is in the
// picture. The notes are short: the thresholds the picture keeps (how far a part turns before it is swept, how small a
// mark may be) are in the code's comments, not here; what keeps the picture honest is said (invented numbers, an
// illustration, a form with no angle of its own, what is the picture's own choice). Where a run's body is drawn with
// one of the viewer's body models, or a part's path is drawn, the keys are of what is in the picture: the model's own key
// and words (src/lenses/spatial_body.js), the path's (src/lenses/spatial_path.js), and no key of the declared shapes a
// model stands in place of.

import { placeOf } from "../bodies/binding.js";
import { bodyLegend } from "./spatial_body.js";
import { pathLegend } from "./spatial_path.js";
import { fieldLegend } from "./spatial_field.js";
import { kindOf } from "./spatial_kinds.js";
import { lineupNote, number } from "./spatial_words.js";
import { entriesOf, entryCardId } from "./spatial_modelled.js";

/** A shape of a curve: a tube or a polyline. */
const curved = (shape) => shape.kind === "tube" || shape.kind === "polyline";

/**
 * The notes, in the order they are said, each on a line of its own in the page's legend (src/ui/legend.js: where there
 * are many, the first few are shown and the rest stand behind one disclosure). So those that keep the picture honest
 * come first: that the numbers are invented, what is an illustration, that no shape is recorded, how two runs are read
 * and what is not drawn; then how colour lies on a shape; then how each kind of shape is drawn. `when(p)` whether what it
 * speaks of is in the picture, `says` its words (or a function of the picture), `coloured` whether it is still said
 * while colour carries a quantity (the scale then takes the legend's room, and the notes keep to what the colour needs),
 * `plain` whether it is said when it does not.
 */
const NOTES = [
  { when: (p) => p.example, says: (p) => `${p.example}.`, plain: true, coloured: true },
  { when: (p) => p.view.reading, says: "Reading the range of the quantity chosen.", plain: true },
  { when: (p) => p.carried || p.colouredShapes.some((shape) => shape.origin?.kind === "illustrative" && !kindOf(shape).mark), says: "A coloured illustration: its colour is the recorded quantity, its form an illustration.", coloured: true },
  // A model's envelope coloured as a see-through tint over its cell (VIEWER_AND_PACKAGER.md, section 19.12): its pixels
  // are the key's colour mixed with the cell under it, and the legend says so.
  { when: (p) => p.tinted, says: "On a body drawn by the viewer's model the colour is a see-through tint over its cell, which stays drawn under it: the cell's own tones show through the colour.", coloured: true },
  { when: (p) => p.all.some((shape) => shape.origin?.kind === "illustrative"), says: "An illustration is drawn for context: the run records its motion and quantities, not its form.", plain: true },
  { when: (p) => p.view.traced, says: "No shape is recorded: the card traces each value, broken at a missing sample or a boundary.", plain: true },
  { when: (p) => p.overlaid, says: (p) => `The two runs are drawn in one space, about one origin, each in its own tone: the package says that their coordinates are shared.${p.overlaid.factor !== 1 ? ` The second run's lengths are brought from ${p.overlaid.units[1]} to ${p.overlaid.units[0]}.` : ""}`, plain: true },
  { when: (p) => p.lined, says: (p) => p.lined, plain: true, coloured: true },
  { when: (p) => p.arms.length > 1 && !p.lined, says: (p) => (p.overlaid ? "The runs are at equal time from each run's start." : "The runs are side by side at equal time from each run's start."), plain: true },
  { when: (p) => p.unplaced, says: "A part with no recorded state at this time is not drawn.", plain: true, coloured: true },
  { when: (p) => p.colouring?.track.onPoints && p.colouredShapes.some(curved), says: "Along a tube, each point's value colours the half of each link beside it.", coloured: true },
  { when: (p) => p.colouring?.track.axis === "vertex" && !p.colouring.track.categories, says: "A value at a surface's vertices blends across each face; a face with a corner that has none has no value.", coloured: true },
  { when: (p) => p.colouring?.track.axis === "vertex" && p.colouring.track.categories, says: "Each vertex's word colours the part of each face nearest it.", coloured: true },
  { when: (p) => p.colouring?.track.axis === "entity" && p.colouredShapes.some((shape) => shape.kind === "surface"), says: "Each face of a sheet takes its own part's value.", coloured: true },
  { when: (p) => p.all.some(curved), says: "A curve is straight between its recorded points, never drawn to a missing one.", plain: true },
  { when: (p) => p.all.some((shape) => shape.kind === "heading_glyph"), says: "A heading shows where a part points, not how it turns about that line.", plain: true },
  { when: (p) => p.all.some((shape) => shape.kind === "marker"), says: "A mark's size is the picture's own; it shows faintly through what stands in front.", plain: true },
  { when: (p) => p.arms.some((arm) => arm.scene?.rings.length || arm.scene?.bodies.length), says: "A part turned too fast to follow is drawn as the form its turn sweeps out, with no angle of its own.", plain: true },
  { when: (p) => p.all.some((shape) => shape.kind === "surface"), says: "A surface's faces are flat between recorded vertices, cut into triangles for drawing only, and drawn on both sides.", plain: true },
  { when: (p) => p.seeThrough, says: "A see-through shape is drawn as glass so that what lies inside it shows; the picture says nothing of what contains what: the run's relationships do.", plain: true, coloured: true },
  { when: (p) => p.all.some((shape) => shape.kind === "helix"), says: "A helix is a declared form, never a recorded curve.", plain: true },
  { when: (p) => p.arms.some((arm) => arm.scene?.surfaces.some((surface) => surface.seamed)), says: "The seams between a sheet's faces are the picture's own lines.", plain: true },
  { when: (p) => p.arms.some((arm) => arm.scene?.surfaces.some((surface) => surface.slab)), says: "A flat sheet is drawn as a slab whose thickness is the picture's own.", plain: true },
  { when: (p) => p.junctions, says: "A junction is drawn as a band on the edge its two cells share, or as the line the run states; one with an end that has no shape is listed, not drawn.", plain: true },
  { when: (p) => p.arrows, says: "Each junction's arrow points the way its quantity counts positive; it does not change with the value.", plain: true, coloured: true },
  { when: (p) => p.arms.some((arm) => [...arm.run.entities.values()].some((entity) => entity.lifetime.birth_s !== null || entity.lifetime.death_s !== null)), says: "A part is drawn only while it is alive in the run.", plain: true },
  // A population (populations@1; spatial_population.js): what each member's mark is, and what it is not.
  { when: (p) => p.crowds.length, says: (p) => `Each ${p.member} is drawn where the run records its place at the time shown, by its population's one shape: never outside its life or where its sample is missing, and a daughter from its first saved sample. Nothing splits, grows or fades.`, plain: true, coloured: true },
  { when: (p) => p.crowds.some((drawing) => !drawing.recipe.mark), says: (p) => `A ${p.member} that covers a few pixels is drawn as a flat disc of its size on the screen: the picture's detail, not the recording's.`, plain: true, coloured: true },
  { when: (p) => p.crowds.some((drawing) => drawing.followed.length), says: (p) => `A ${p.member} followed at a finer step is drawn from its own tracks, not again as one of its population.`, plain: true },
  { when: (p) => p.crowds.some((drawing) => drawing.recipe.turns && ["helix"].includes(drawing.shape.kind)), says: "A helix turned to a recorded heading takes the shortest turn from its declared axis: how it turns about the heading is the picture's own.", plain: true },
  { when: (p) => p.lineage, says: "Lineage lines are the picture's own, drawn over the bodies: from where a parent was last recorded to where each of its daughters is now. Descent is no thing in space.", plain: true, coloured: true },
  { when: (p) => !p.view.traced, says: "Light and shadow are the picture's own.", plain: true },
  { when: (p) => p.look, says: (p) => p.look, plain: true, coloured: true },
];

/**
 * The field's state in a short line, for its scale's head: "Shown as at 4.75 s: the time shown is being read", "Being
 * checked: drawn once the run's check holds it", "Being read"; null where every arm's field shown is the playhead's.
 */
export function fieldStatus(view) {
  const states = view.arms.map((arm) => view.fields.of(arm)?.source?.state).filter((state) => state && state.status !== "none");
  const stale = states.find((state) => state.stale);
  if (stale) return `Shown as at ${number(stale.heldAt)} s${stale.heldSide === "before" ? ", just before" : ""}: the time shown is ${stale.why === "checking" ? "being checked" : "being read"}`;
  if (states.some((state) => state.status === "loading" && state.why === "checking")) return "Being checked: drawn once the run's check holds it";
  if (states.some((state) => state.status === "loading")) return "Being read";
  return null;
}

/** The legend for the view as it now stands: { title, items, note, example, scale? } (src/ui/legend.js). */
export function legendOf(view) {
  const pkg = view.pkg, arms = view.arms;
  // A body model drawn, and a part's path: each with its own key and words (spatial_body.js, spatial_path.js).
  const model = bodyLegend(view), path = pathLegend(view), field = fieldLegend(view), marks = view.exchanges?.legend() ?? null;
  // The shapes that are in the picture: not those of the entities a model draws in their place.
  const all = arms.flatMap((arm) => [...arm.run.shapes.values()].filter((shape, i) => !arm.scene?.modelled[i]));
  const recorded = all.some((shape) => !kindOf(shape).mark && shape.origin?.kind !== "illustrative");
  const drawnAs = all.some((shape) => !kindOf(shape).mark && shape.origin?.kind === "illustrative");
  const points = all.some((shape) => kindOf(shape).mark && !arms.some((arm) => arm.scene?.rings.some((ring) => ring.shape === shape)));
  // While colour carries a quantity, the swatches of the finishes are drawn without a tone of their own: the colour is the quantity's.
  const colouring = view.colouring, form = colouring ? "-form" : "";
  // A shape drawn see-through in some arm's picture (spatial_scene.js: a mark never is).
  const seeThrough = arms.some((arm) => arm.scene?.seeing.some(Boolean));
  // Junctions drawn: on a sheet's edges (spatial_junctions.js), or as a segment; and, coloured by a quantity that is
  // directed, the darts that say which way it counts positive (a band's, or a segment's, the scene's form "dart:ink").
  const junctions = arms.some((arm) => arm.scene?.surfaces.some((surface) => surface.drawsJunctions)) || all.some((shape) => shape.kind === "segment");
  const arrows = Boolean(colouring) && arms.some((arm) => arm.scene?.surfaces.some((surface) => surface.way && surface.drawsJunctions) || arm.scene?.forms.has("dart:ink"));
  // A mark that keeps its own tone while its part is coloured keeps its own swatch too.
  const kept = colouring && arms.some((arm) => arm.scene?.shapes.some((shape, i) => arm.scene.kinds[i].mark && !arm.scene.covered[i] && !arm.scene.modelled[i]));
  const markForm = colouring && !kept ? "-form" : "";
  // In one space each run is told by its tone (spatial_compare.js): a key for each, named by its run.
  const overlaid = view.comparing?.overlaid ? view.comparing.overlayable() : null;
  // While colour carries a quantity the scale takes the legend's room: each key keeps to one short line there.
  const items = [
    ...(overlaid ? arms.map((arm, k) => ({ label: `${arm.label}: its tone`, swatch: `sp-arm-${k}`, passive: true })) : []),
    // The model's key held at a wide column's foot only above a note held there (one that says a mark standing nowhere else
    // in view: noteHeld), which reads under it (section 9); else the picture's own words say it in view (section 20.13).
    ...(model ? model.items.map((item) => (item.swatch === "sp-model" ? { ...item, held: noteHeld(model, path) } : item)) : []),
    ...(path ? path.items : []),
    ...(marks ? marks.items : []),
    ...(field ? field.items : []),
    ...(recorded ? [{ label: colouring ? "Recorded shape: glossy" : "A shape the run records: smooth and glossy", swatch: `sp-simulated${form}`, passive: true }] : []),
    ...(drawnAs ? [{ label: colouring ? "An illustration, not recorded by the run" : "An illustration, not recorded by the run: matte, with fine rings", swatch: `sp-context${form}`, passive: true, held: true }] : []),
    ...(all.some((shape) => shape.kind === "surface") ? [{ label: colouring ? "A surface: flat faces" : "A surface: flat faces between recorded vertices", swatch: `sp-surface${form}`, passive: true }] : []),
    ...(seeThrough ? [{ label: colouring ? "See-through: glass" : "See-through: glass, to show what lies inside", swatch: "sp-see", passive: true }] : []),
    ...(junctions ? [{ label: colouring ? "A junction: a band" : "A junction: a band on the edge two cells share", swatch: `sp-junction${form}`, passive: true }] : []),
    ...(arrows ? [{ label: "Arrow: the way it counts positive", swatch: "sp-way", passive: true }] : []),
    // A mark that keeps its own tone on a coloured part says so by its swatch, which keeps the mark's tone.
    ...(arms.some((arm) => arm.scene?.rings.length) ? [{ label: colouring ? "A turning mark" : "A mark that turns with a recorded angle", swatch: `sp-mark${markForm}`, passive: true }] : []),
    ...(points ? [{ label: colouring ? "A point: no size in the run" : "A point: it has no size in the run", swatch: `sp-mark${markForm}`, passive: true }] : []),
    // A population's lineage, where the visitor drew it: the picture's own lines, never the run's.
    ...(view.crowd?.lineage && arms.some((arm) => arm.scene?.crowds.some((drawing) => drawing.lineage)) ? [{ label: "Lineage: the picture's own, not recorded", swatch: "sp-lineage", passive: true }] : []),
  ];
  const scenes = arms.map((arm) => arm.scene).filter(Boolean);
  if (colouring) {
    items.push({ label: "No value at this time", swatch: "sp-blank", passive: true });

    // A model is faint glass wherever the quantity is not recorded for the place that takes its colour.
    if (Boolean(model) || scenes.some((scene) => scene.shapes.some((shape, i) => !scene.covered[i] && !scene.kinds[i].mark && !scene.modelled[i]))) items.push({ label: "Glass: not recorded here", swatch: "sp-faded", passive: true });
  }
  // What the notes speak of: what is in the picture now.
  const picture = {
    view,
    arms,
    all,
    colouring,
    colouredShapes: colouring ? scenes.flatMap((scene) => scene.shapes.filter((shape, i) => scene.covered[i])) : [],
    // A model takes the colour at the place of the port the quantity is recorded for: a coloured illustration.
    carried: Boolean(colouring && model) && scenes.some((scene) => scene.body && placeOf(scene.body.binding, colouring.track)),
    tinted: Boolean(colouring && model) && scenes.some((scene) => scene.body?.model?.carrier === "body" && scene.body.model.skinned),
    seeThrough,
    junctions,
    arrows,
    example: pkg.example ? pkg.example.says : null,
    overlaid,
    // Runs lined up at an event say their offsets wherever the legend says anything (section 13.3).
    lined: lineupNote(view.lining, arms),
    unplaced: arms.reduce((sum, arm) => sum + (arm.scene?.unplaced ?? 0), 0) > 0,
    look: view.stage?.look?.says?.() ?? null,
    // The populations' shapes drawn, and what one member is called ("body"), and whether lineage is drawn.
    crowds: arms.flatMap((arm) => arm.scene?.crowds ?? []),
    member: (arms.flatMap((arm) => [...(arm.run.populations?.values() ?? [])])[0]?.of.label ?? "member").toLowerCase(),
    lineage: Boolean(view.crowd?.lineage) && arms.some((arm) => arm.scene?.crowds.some((drawing) => drawing.lineage)),
  };
  const said = NOTES.filter((note) => (colouring ? note.coloured : note.plain) && note.when(picture)).map((note) => (typeof note.says === "function" ? note.says(picture) : note.says));
  // A field shown: its own notes, after the words that the numbers are invented (spatial_field.js, fieldLegend).
  if (field) said.splice(picture.example ? 1 : 0, 0, ...field.notes);
  // An exchange's marks: their own notes, after the field's (spatial_exchange.js, ExchangeChoice.legend).
  if (marks) said.push(...marks.notes);
  // That the numbers are invented is said in the legend's own box, first, as on the picture (rule 6); `example` gives
  // the same words to the card where a narrow window folds the legend away. The notes are a list: each on its own line.
  // With nothing chosen to colour by, the legend's scale is the key to a recorded state's tones on a model's turning parts.
  // A field shown takes the picture's one scale, which a quantity sampled from it shares (spatial.js, shareScale).
  const legend = { title: "Reading the picture", items, note: model || path ? withBody(said) : { text: said }, example: picture.example };
  // How the quantity that colours is modelled, as the first run that states an entry of it says (its card sets the runs
  // side by side): a press at the end of the scale's words opens that entry's card (MODELLED_PARTS.md, "Three ways to reach
  // it": from what it gives), there so that the legend takes no more room.
  const modelledBy = colouring ? arms.map((arm) => ({ arm, entry: entriesOf(arm.run).find((one) => Array.isArray(one.applies_to?.tracks) && one.applies_to.tracks.includes(colouring.track.id)) })).find((item) => item.entry) : null;
  const colourScale = colouring ? { ...colouring.scale.legend, ...(modelledBy ? { select: entryCardId(modelledBy.arm.run.id, modelledBy.entry.id), selectWords: "How it is modelled" } : {}) } : null;
  // A field's scale says, in view under its title, while the field shown is not the playhead's: the time the picture is of, or
  // that its saved rows are being checked or read (VIEWER_AND_PACKAGER.md, section 19.12); nothing once the field is level.
  const drawn = field ? { ...legend, scale: { ...(view.fields.legendScale?.() ?? view.fields.scale.legend), status: fieldStatus(view) } } : colouring ? { ...legend, scale: colourScale } : model?.scale ? { ...legend, scale: model.scale } : legend;
  // The marks' scale, the amount's own: the legend's one where nothing else holds it, else a second under it.
  if (!marks?.scale) return drawn;
  return drawn.scale ? { ...drawn, scales: [marks.scale] } : { ...drawn, scale: marks.scale };

  /**
   * The legend's note where a body model or a part's path is drawn: not the list of short notes, but one note that
   * stays in the legend's view, with the rest of the words above it, scrolling with the keys (`more`,
   * src/ui/legend.js). The note that stays keeps to the marks: that the numbers are invented; that the model is an
   * illustration and whose it is, that the run's mounts are schematic where they are, and that the run's own shapes
   * are a press away (`stays`, spatial_body.js); that a path is the run's saved places joined, and what its colour is
   * (`stays`, spatial_path.js). So the keys are read whole without scrolling, whatever the window. The rest: the
   * model's and the path's own words in full (where no scale takes the legend's room), then the picture's notes.
   * With a colour chosen and a model alone, the legend keeps to its shortest words in one note, as it did. Where a
   * model, a path and a colour are all there the legend is at its longest, and the note that stays leaves the way
   * back to the run's own shapes (the model's last words) to the words that scroll: the card's own "Drawn as" stands
   * above it.
   */
  function withBody(notes) {
    const first = pkg.example ? [notes[0]] : [], others = pkg.example ? notes.slice(1) : notes;
    const every = [...first, ...(model ? (colouring ? model.stays : model.notes) : []), ...(path ? [...path.stays, ...(path.coloured ? [path.coloured] : []), ...(colouring ? [] : path.notes)] : []), ...others];
    // `held`: whether the note says a mark that stands nowhere else in view (VIEWER_AND_PACKAGER.md, sections 9 and 20.12):
    // a guess, the schematic mounts, a level or beads shown, a path. The words that the numbers are invented stand in the
    // page's stamp and on the picture, that the model is an illustration and whose in the key held in view and on the
    // picture, and the way back to the run's own shapes is the card's "Drawn as": a note of those alone is not held at the
    // foot of a wide window's column (viewer.js, liftCards), where it would cover the card's choices.
    const held = noteHeld(model, path);
    if (colouring && !path) return { text: every.join(" "), held };
    const models = model ? (path && colouring ? model.stays.slice(0, -1) : model.stays) : [];
    const inSight = [...first, ...models, ...(path?.stays ?? [])];
    return { text: inSight.join(" "), more: every.filter((words) => !inSight.includes(words)).join(" "), held };
  }
}

/**
 * Whether the legend's note with a body model or a path is held at a wide column's foot: where it says a mark that stands
 * nowhere else in view (a guess, the schematic mounts, a level or beads shown: the model's `stays` past its first and last
 * words; a path), VIEWER_AND_PACKAGER.md, sections 9, 20.12 and 20.13.
 */
export const noteHeld = (model, path) => Boolean(path) || (model ? model.stays.length > 2 : false);

export const LEGEND_STYLES = `
.swatch-sp-simulated{background:radial-gradient(circle at 34% 30%,color-mix(in srgb,var(--accent) 35%,#fff) 0 16%,var(--accent) 58%,color-mix(in srgb,var(--accent) 78%,#000))}
.swatch-sp-context{background:repeating-linear-gradient(0deg,var(--ghost) 0 2px,color-mix(in srgb,var(--ghost) 60%,#000) 2px 3px)}
.swatch-sp-mark{background:radial-gradient(circle at 35% 32%,#f0a6cf 0 14%,#c2478f 52%);border-radius:50%}
.swatch-sp-simulated-form{background:radial-gradient(circle at 34% 30%,#fff 0 16%,var(--plate-edge) 58%,var(--muted))}
.swatch-sp-context-form{background:repeating-linear-gradient(0deg,var(--plate-edge) 0 2px,var(--muted) 2px 3px)}
.swatch-sp-mark-form{background:radial-gradient(circle at 35% 32%,#fff 0 14%,var(--muted) 56%);border-radius:50%}
.swatch-sp-surface{background:linear-gradient(135deg,color-mix(in srgb,var(--accent) 70%,#fff) 0 50%,var(--accent) 50% 100%);clip-path:polygon(25% 4%,75% 4%,100% 50%,75% 96%,25% 96%,0 50%)}
.swatch-sp-surface-form{background:linear-gradient(135deg,var(--plate-edge) 0 50%,var(--muted) 50% 100%);clip-path:polygon(25% 4%,75% 4%,100% 50%,75% 96%,25% 96%,0 50%)}
.legend-scale-more{font-size:11.5px}
.legend-scale-status{margin:2px 0 4px;font-size:12px;font-weight:600;line-height:1.3;color:var(--fg)}
.swatch-sp-blank{background:repeating-linear-gradient(90deg,var(--muted) 0 3px,color-mix(in srgb,var(--muted) 55%,var(--bg)) 3px 6px)}
.swatch-sp-faded{background:color-mix(in srgb,var(--ghost) 22%,transparent);box-shadow:inset 0 0 0 1.5px color-mix(in srgb,var(--ghost) 70%,transparent)}
.swatch-sp-model{background:radial-gradient(circle at 36% 32%,color-mix(in srgb,var(--bio-membrane,var(--accent)) 30%,#fff) 0 20%,color-mix(in srgb,var(--bio-membrane,var(--accent)) 55%,transparent) 62%);box-shadow:inset 0 0 0 1.5px color-mix(in srgb,var(--bio-membrane,var(--accent)) 80%,transparent);border-radius:40%}
.sp-drawn-says{margin:0;line-height:1.4;font-size:11px;color:var(--muted)}
.swatch-sp-path{background:linear-gradient(to bottom,transparent 0 40%,var(--fg) 40% 60%,transparent 60%);border-radius:0}
.sp-path-views{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 4px}
.sp-path-views .pill-button{font-size:12px;padding:3px 10px}
.sp-path-views .pill-button[aria-pressed="true"]{background:color-mix(in srgb,var(--fg) 12%,transparent)}
.label-model{white-space:normal;max-width:min(640px,calc(100vw - 24px));text-align:center;line-height:1.25}
.swatch-sp-junction{background:linear-gradient(90deg,var(--accent) 0 36%,#eef3f6 36% 64%,var(--accent) 64%);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--fg) 25%,transparent)}
.swatch-sp-junction-form{background:linear-gradient(90deg,var(--plate-edge) 0 36%,#fff 36% 64%,var(--plate-edge) 64%);box-shadow:inset 0 0 0 1px var(--muted)}
.swatch-sp-way{background:var(--fg);clip-path:polygon(8% 6%,96% 50%,8% 94%,34% 50%)}
.swatch-sp-lineage{background:linear-gradient(135deg,transparent 0 44%,var(--fg) 44% 56%,transparent 56%);border-radius:0}
.swatch-sp-see{border-radius:50%;background:radial-gradient(circle at 50% 56%,var(--fg) 0 18%,transparent 21%),radial-gradient(circle at 34% 30%,color-mix(in srgb,var(--ghost) 45%,transparent) 0 30%,color-mix(in srgb,var(--ghost) 18%,transparent) 62%);box-shadow:inset 0 0 0 1.5px color-mix(in srgb,var(--ghost) 80%,transparent)}
`;
