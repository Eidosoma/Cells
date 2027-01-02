// The spatial replay's view: a play package of the v2 contract, played in three dimensions in the Experiments tab's
// place (docs/spatial_replay_v2/SPECIFICATION.md, section 13).
//
// It shows what the package recorded and what the package says of it. As a package opens, it draws what the package
// declares and nothing else:
//   - every shape is placed by the reader (src/spatial/package.js) from recorded state at the playhead's time, on its
//     side ("at", or "before" an event); a shape with no state at that time is not drawn;
//   - the words are the package's own: its experiment, its runs, its quantities with their units, its events;
//   - a package whose numbers are invented says so on the picture and in the legend (schema/QUANTITY_LAYERS.md,
//     rule 6), and a shape drawn for context says it is an illustration (rule 11);
//   - two runs are two arms, side by side, under one playhead at equal time from each run's own origin, or lined up at
//     an exact event of a kind both have, each read at its own time, the offset said;
//   - runs that record no shape are shown as traces on the card (the trace view), with nothing drawn.
//
// A run's body may also be drawn with one of the viewer's body models (docs/spatial_replay_v2/DECISIONS.md, decision
// 15; spatial_body.js): chosen under "Drawn as", a model stands in place of the declared shapes of the entities it
// draws, moved by the run's recorded pose and angles and to scale, and everything of it that the run did not record
// is marked as an illustration on the picture, in the legend and in a part's panel (rule 11). The run's own shapes stay
// a press away. This view's code still names no species: a model is a kind of body, and reads a species' sizes from
// the scene's own entry of it.
//
// Where each thing lives:
//   SpatialLens     (here)                  the view's life as the page sees it (src/ui/viewer.js: activate, update,
//                                           chrome, has, describe, ...), the arms and their scenes, the stage's look
//                                           and light, the opening view, and placing every arm at the playhead; the
//                                           choices the card offers and holds none of: colour by value, the lining
//                                           up, the part measured from, the track charted, the part kept in the
//                                           middle. `timeOf(arm)` is the one place that says at what time of its own
//                                           run an arm is read.
//   ArmScene        spatial_scene.js        one run's shapes, placed at a time: instanced forms, tubes, swept forms
//   ShapeKind       spatial_kinds.js        each kind of shape, one class behind ShapeKind, in KINDS by its kind: its
//                                           reach, thickness, parts, placing, swept form and what colours it, with
//                                           FormKind behind the six declared forms (shape_forms@1); and CurveSweep, a
//                                           curve's tube at each time. A see-through shape's glass, its order and the
//                                           rule of a press through it are the scene's (spatial_scene.js)
//   SurfaceDrawing  spatial_surface.js      a surface's faces at each time: each epoch's mesh, cut into triangles once,
//                                           coloured by face, by vertex or by a sheet's cells: a skin (EpochMesh), or for
//                                           a flat sheet of cells a thin slab (SlabMesh), its depth the picture's own
//   edges           spatial_edges.js        what joins what in an epoch, found once: each edge's twin across it, each face
//                                           entity's face, the size of a sheet's cells
//   EdgeJunctions   spatial_junctions.js    the junctions drawn on a sheet's edges, each epoch's (a band on the edge two
//                                           cells share, an arrow where a directed quantity colours them); a junction
//                                           whose cells share no edge is drawn by its segment (SegmentKind)
//   SweptForm       spatial_swept.js        what a turning frame's parts are drawn as when they turn too fast to be
//                                           followed: SweptMark (a ring) and SweptBody (a body of revolution)
//   BodyChoice      spatial_body.js         what the runs' bodies are drawn as: their own recorded shapes, or a body
//                                           model (src/bodies/) that fits them; and BodyScene, one arm's model, bound
//                                           to its run and placed from the reader inside its ArmScene
//   unit forms      spatial_forms.js        the shared geometry: unit forms at three levels (a ring's and a helix's by
//                                           their proportions), a curve's swept tube, a body of revolution
//   finishes        spatial_finish.js       how a recorded shape, an illustration and a mark are told apart, and a
//                                           see-through shape's glass in each
//   colour by value spatial_colour.js       what can colour the picture, and its scale
//   SpatialCard     spatial_card.js         the card: one method for each section, built again at each `onChrome`;
//                                           `readout` fills what follows the playhead between two builds
//   SpatialChart    spatial_chart.js        a chart of a track over the playhead's time; Series, the samples it reads
//   SpatialWorkbench spatial_workbench.js   the charts' workbench: as many charts as asked under one time axis, with
//                                           the playhead as their one cursor; the charts chosen, which the address
//                                           carries (`charts=`); and what the timeline's steps stop at (StepChoice)
//   SpatialInspector spatial_inspector.js   the panel's words for a part chosen (Picked: an entity, a curve's point
//                                           by its own id, or a surface's face by its epoch and place), and the
//                                           index's list of parts
//   ids             spatial_ids.js          the page's ids of an entity, a curve's point and a surface's face, and
//                                           their reader
//   ComparisonChoice spatial_compare.js     the comparison a package states that is shown (revision 2.0, step 2): its arms
//                                           by the opening's one rule (src/spatial/comparisons.js), a case's repeats, one
//                                           space where the package says the runs share their world, the card's section
//                                           with what each kind adds (KINDS), a sweep's chart and the difference, and the
//                                           address's `compare` and `space`; where no arm is a run, no run is open (`idle`)
//   FieldChoice     spatial_field.js        a field the runs give by a rule, shown (revision 2.0, step 3): the choice, the
//                                           scale from the rule's exact ends, each way of drawing it (DRAWINGS: FieldSlice,
//                                           FieldLevel) lent to each arm's scene as a FieldGuest, the timeline's marks of its
//                                           epochs and the address's `field`; its probe is a Picked (spatial_inspector.js)
//   CrowdDrawing    spatial_population.js   a population's shape drawn (revision 2.0, step 5): one draw of its form and one of
//                                           its flat marks however many members, each member's place, heading and value
//                                           written into one buffer from the reader's typed rows (kind: spatial_kinds.js,
//                                           CrowdKind); PopulationChoice, what the visitor chose of the populations shown
//                                           (lineage, the viewer's own histogram) and the viewer's own count, which the
//                                           card shows as the viewer's; LineageDrawing, the picture's own lines of descent;
//                                           a member's panel is a Picked (spatial_inspector.js, PickedMember), its path
//                                           read by spatial_path.js (sourceOf), its chart by src/charts/members.js
//   legendOf        spatial_legend.js       the legend's keys and notes (a function: it holds nothing of its own)
//   words           spatial_words.js        how numbers, times and a track's value at a time are written
//   the playhead    src/spatial/playhead.js the timeline's run, the side, the steps along saved samples
//   Lineup          src/spatial/lineup.js   how each arm's own time is read from the playhead's: at equal time, or
//                                           lined up at an exact event of a kind both runs have
//
// Where the next thing goes: a new behaviour of the picture as a whole, here, as a method of the lens with its state
// on the lens (the card reads it, and never holds a choice itself); a new kind of shape, one class in spatial_kinds.js
// and one line in its KINDS, with any new geometry in spatial_forms.js and its key in the legend;
// a new section of the card, one method of SpatialCard put in its place in `own`; a new kind of thing to choose and
// describe, a subclass of Picked in spatial_inspector.js, with its id in spatial_ids.js; a new body model, a class and
// an entry of the table in src/bodies/ (nothing here changes for it).

import * as T from "../three.js";
import { mountStyles } from "../ui/entry_views.js";
import { BLUR, sharpness } from "../layers/machine_motion.js";
import { makeEnvironment, makeStudio } from "../core/environment.js";
import { openPackage } from "../spatial/package.js";
import { stagingRefusal } from "../spatial/staging.js";
import { SpatialPlayer, neighbourSample, timelineRun } from "../spatial/playhead.js";
import { Lineup, lineupsOf } from "../spatial/lineup.js";
import { RANGE_LIMIT, hasEnds, rangeOf } from "../spatial/range.js";
import { ArmScene, boundsOf } from "./spatial_scene.js";
import { BodyChoice, clearAtHead, parseOwnId } from "./spatial_body.js";
import { PathChoice, parsePath } from "./spatial_path.js";
import { firstReads, undrawnShape } from "./spatial_kinds.js";
import { colourChoices, scaleOf } from "./spatial_colour.js";
import { CARD_STYLES, SpatialCard } from "./spatial_card.js";
import { Series } from "./spatial_chart.js";
import { SpatialInspector } from "./spatial_inspector.js";
import { SpatialWorkbench } from "./spatial_workbench.js";
import { LEGEND_STYLES, legendOf } from "./spatial_legend.js";
import { COMPARE_STYLES, ComparisonChoice, kindWords } from "./spatial_compare.js";
import { FIELD_STYLES, FieldChoice, ROOM, SIGHT } from "./spatial_field.js";
import { gridBox } from "./spatial_field_grid.js";
import { MARK, charts, seconds } from "./spatial_words.js";
import { PopulationChoice, isMemberOf, rowOf } from "./spatial_population.js";
import { sourceOf } from "./spatial_path.js";
import { entityId, parseId } from "./spatial_ids.js";
import { Outline } from "./spatial_outline.js";
import { EXCHANGE_STYLES, ExchangeChoice } from "./spatial_exchange.js";
import { TrailsChoice, parseTrails } from "./spatial_trails.js";
import { HintChoice } from "./spatial_hints.js";
import { CENTRE_ORIGIN, PICTURE_ROOM, centreFor, linkWords, parseRuns, runsWord } from "./spatial_link.js";
import { RunChecks } from "./spatial_checks.js";
import { FETCH_STYLES, FetchLine } from "./spatial_fetch.js";
import { SpatialChart } from "./spatial_chart.js";
import { MODELLED_STYLES, entryOf, markedBy, parseEntryId } from "./spatial_modelled.js";
import { CloudDepth, cloudOrder } from "./spatial_cloud.js";
import { h, emit } from "../ui/dom.js";

const MICRONS = { m: 1e6, mm: 1e3, um: 1, nm: 1e-3 };
const RADIUS = 3.2; // the picture's units an arm's shapes reach from its centre
const NOTE_LIFT = 10; // how far over their place the words that the numbers are invented stand, in pixels
const GAP = RADIUS * 2.5; // from one arm's centre to the next's
const FILL = 0.62; // how much of the screen's half height, or half width, the arms reach across in the opening view
const CLOSEST = 1.5; // how near the camera may come to the middle of the picture, in the picture's units; nearer while a body model is drawn
const BODY_ROOM = 2.5; // brought to the body with the run's own shapes, the picture reaches this many times as far as the shapes do at one time
const EASE_MS = 700; // how long the picture takes from the whole path to the body, or back
/**
 * The look this view asks of the stage (core/look.js): studio reflections, filmic light, and contact shade where parts
 * come close, reaching less than a tenth of the room between two arms, so that one run never shades another. While
 * colour carries a quantity, filmic light and contact shade are left out, so that a colour is the legend's.
 */
const LOOK = { rich: true, filmic: true, exposure: 1.05, contact: true, reach: 0.4, shade: 0.5 };
const SURVEY_LIMIT = 16 << 20; // bytes of a run's arrays under which the picture is fitted to the whole run, not to its start alone
const TURN = 2 * Math.PI;
/**
 * The most readings of a phase in one drawn frame's stretch for its sharpness (sweptTurns): a fixed few, so that a slow
 * frame, whose stretch holds many saved samples, reads no more than a quick one (or a slow frame would make the next
 * slower still).
 */
const MOST_SAVED = 4;
/**
 * How a turning part's sharpness is judged while the run plays (VIEWER_AND_PACKAGER.md, section 19.13): by the turns its
 * recorded phase makes in a frame of the page's nominal length (`frame`, in seconds of the visitor's time: the run's
 * recorded rate over the drawn frame's stretch, times the play's speed, times this), never by one drawn frame's own
 * length, which varies from frame to frame (a frame with a cloud drawn takes two to six times as long) and carried a
 * thread across the line between "followed" and "too fast" and back, frame by frame; and the picture shown follows that
 * judgement over time, never switched in one frame (`fade`, the seconds of the visitor's time in which it covers about
 * two thirds of the way; within `snap` of it, at it, so that a thread is wholly swept, or wholly itself, once it is).
 */
export const SHARP = Object.freeze({ frame: 1 / 60, fade: 0.12, snap: 0.005 });
/** A junction's band where nothing colours it, pale against the cells; and the arrow of its way, in the page's ink (--fg). */
const JUNCTION = { light: "#eef3f6", dark: "#d4dde3" };
const WAY = { light: "#12283a", dark: "#e6edf3" };
/** The second arm's tone, the card's (--sp-arm-1, spatial_card.js): in one space its shapes are drawn in it, the first arm's in the page's accent. */
const SECOND_ARM = "#c5771f";

/**
 * What of the camera and the screen the frame's step (watch) last told the scenes and the words over the picture of,
 * into `out` (VIEW_KEY numbers): where the camera stands, how it is turned, its projection (its field of view, its
 * shape and the offset the cards' room gives the picture), the screen's size and the cards' room on the left. Its turn
 * and its projection count too (VIEWER_AND_PACKAGER.md, section 19.12): a camera turned where it stands (its up brought
 * back to the page's once a preset or the opening's own is left) left the words where the turn before would have put
 * them, mid-picture.
 */
export const VIEW_KEY = 15;
export function viewKey(camera, stage, out = new Float64Array(VIEW_KEY)) {
  const p = camera.position, q = camera.quaternion, m = camera.projectionMatrix.elements;
  out[0] = p.x, out[1] = p.y, out[2] = p.z, out[3] = q.x, out[4] = q.y, out[5] = q.z, out[6] = q.w;
  out[7] = camera.fov, out[8] = m[0], out[9] = m[5], out[10] = m[8], out[11] = m[9];
  out[12] = stage.width ?? 0, out[13] = stage.height ?? 0, out[14] = stage.cardsLeft ?? 0;
  return out;
}

/**
 * What this view draws so far. The reader may read more (src/spatial/package.js, SUPPORTED): a package that requires a
 * capability the picture cannot show is named and not played, never played with that part left out in silence.
 */
export const DRAWS = Object.freeze(["raw_binary@1", "phase_attachment@1", "entity_quantity@1", "events@1", "rigid_pose@1", "position@1", "direction@1", "lifetimes@1", "curve_geometry@1", "material_frames@1", "curve_quantity@1", "sheet_geometry@1", "surface_quantity@1", "shape_forms@1", "quantity_members@1", "junctions@1", "field_rule@1", "populations@1", "field_grid@1", "array_bricks@1", "field_exchange@1", "body_model@1"]);

export class SpatialLens {
  /**
   * `resolver` gives the package's files (src/spatial/resolver.js); `name` is what the page calls the package until
   * its own title is read. `back` is called by nobody here: the page's own control leaves the view. `species` are the
   * scene's species (schema/SPECIES.md), from whose entries the viewer's body models read their sizes (none: no model
   * is offered). `machines` reads a machine's file by the path a species' entry gives it (none: beside the page, as the
   * Machines side reads it; spatial_body.js, loadMachineFile). `hints`: whether a package's hints are read and applied
   * (spatial_hints.js); the page asks for them (src/ui/viewer.js), and a lens made with none opens every package as the
   * viewer's own opening. `fetches`: what the page's fetch of the package's files waits for (spatial_fetch.js,
   * FetchWaits), said on the card; none for a folder the visitor chose, or a lens of other code.
   */
  constructor(stage, labels, { resolver, name = "Experiment", autoplay = true, local = false, unlisted = false, root = null, document = globalThis.document, species = [], machines = null, hints = false, fetches = null } = {}) {
    this.stage = stage;
    /** Whether the page is its own server's (tools/serve.mjs). On any other page a package marked private is refused. */
    this.local = local;
    /**
     * Whether this is an unlisted experiment's page, opened by its link (docs/HOSTING_AND_API.md, section 11; the owner's
     * decision of 11 December 2026): the one package at its own address, which may be marked private or state no licence.
     * Its card says what it is. On a public page the refusal stays whole.
     */
    this.unlisted = unlisted;
    this.labels = labels;
    this.id = "spatial";
    this.name = name;
    this.wantsLeftRoom = true;
    this.root = new T.Group();
    this.pickRoots = [this.root];
    this.player = new SpatialPlayer();
    this.autoplay = autoplay && !stage?.reducedMotion;
    this.arms = []; // { run, k, scene, offset, label }: k is the arm's place, first or second
    this.runs = [];
    this.lining = new Lineup(); // how each arm's own time is read from the playhead's (src/spatial/lineup.js)
    this.stretch = { from: 0, to: 0 }; // the stretch of an arm's run a drawn frame covers, written in place at each frame
    this.follow = null; // an entity id whose frame the picture is centred on, or null
    this.centreAsked = undefined; // the address's `centre` (spatial_link.js), parked until the runs are built
    this.centreRefusal = null; // why the address's centre is not applied, in words, until the visitor chooses one
    this.runsAsked = null; // the address's `runs`: the run ids to show, parked until the package is read
    this.runsRefusal = null; // what of the address's runs the package has not, in words
    this.bodies = new BodyChoice(this, species, { load: machines }); // what the runs' bodies are drawn as: their own recorded shapes, or one of the viewer's body models (spatial_body.js)
    this.paths = new PathChoice(this); // the path a part has taken, where one is drawn: so far, or whole (spatial_path.js)
    this.close = false; // whether a press of a path's brought the picture to the body (`seePath`)
    this.ease = null; // an eased change of the picture's scale under way: { from: { scale, follow }, elapsed }
    this.moment = 0; // how far the runs' shapes reach at one time, in the run's length unit
    this.plot = null; // the track charted
    this.series = new Series(); // the samples the card's chart reads, once for each run and track
    this.card = new SpatialCard(this);
    this.inspector = new SpatialInspector(this);
    this.status = "Reading the experiment";
    this.failed = null;
    this.selected = null;
    this.measureFrom = null; // the part measured from, or null
    this.colourChoice = null; // the quantity chosen to colour by (its track's id), or null
    this.colouring = null; // once its range is read: { trackId, track, member, ranges, scale }
    // The member chosen of each quantity that lists members (quantity_members@1), by its track's id: what colours the
    // picture where that quantity does, the member the card and a panel name first, and the one its chart is of.
    this.memberChoice = new Map();
    this.colourToken = 0;
    this.reading = false;
    this.colourRefusal = null; // why the quantity last chosen cannot colour the picture, where it cannot
    this.rangeLimit = RANGE_LIMIT; // the bytes one member's own range is read from at most (src/spatial/range.js)
    // The anchor of the words that the numbers are invented, and where they stand on the screen in the opening view.
    this.noteAt = null;
    this.noteScreen = null;
    this.noteDepth = new T.Vector3();
    this.shown = { time: null, side: null, at: 0 };
    // A part chosen while the playhead stands still: the address follows its time (written once a seek settles, never while it plays).
    // The part a package's hint chose writes nothing by itself (spatial_hints.js: a hint writes no address until the visitor's
    // first change does); a part the visitor chose does.
    this.onTime = () => (this.active && this.show(), this.selected && this.selected !== this.hints.part && !this.player.playing && this.built && this.onAddress?.());
    this.player.addEventListener("time", this.onTime);
    // Paused, a turning part is drawn sharp at its recorded angle at once (section 13.4): a pause is no motion.
    this.wake = () => {
      if (this.active && !this.player.playing && this.shown.time !== null) this.show(true);
      this.stage?.invalidate?.();
    };
    this.player.addEventListener("state", this.wake);
    this.workbench = new SpatialWorkbench(this, { root, document }); // the charts' workbench, and what the steps stop at
    // How the runs relate, as the package states it: the comparison chosen and what follows from it (spatial_compare.js).
    this.comparing = new ComparisonChoice(this);
    this.idle = null; // where no run is open (neither arm of a comparison is a run): { words }, and the visitor chooses runs
    // A field the runs give by a rule, where one is shown: drawn as a slice or a level surface (spatial_field.js).
    this.fields = new FieldChoice(this);
    this.exchanges = new ExchangeChoice(this); // what the bodies took from a field and gave to it (spatial_exchange.js)
    this.trails = new TrailsChoice(this); // every body's trail at once (spatial_trails.js)
    // What the visitor chose of the populations shown: lineage drawn, and the quantity of the viewer's own histogram (spatial_population.js).
    this.crowd = new PopulationChoice(this);
    // How the package asks to be opened, read once and applied once, the address winning (spatial_hints.js).
    this.hints = new HintChoice(this, { on: hints, root, document });
    // Each run's whole check, paced on the page: a field's row is drawn only once its check holds it (spatial_checks.js).
    this.checks = new RunChecks(this);
    // A fetch of the package's files that did not arrive, tried again and waited for, never taken for a file that is not
    // there (spatial_fetch.js): the card's line says each wait, written in place as it changes.
    this.fetches = fetches;
    this.fetchLine = new FetchLine(fetches, { shown: () => this.onChrome?.() });
    mountStyles("spatial", { shadow: CARD_STYLES + LEGEND_STYLES + COMPARE_STYLES + FIELD_STYLES + MODELLED_STYLES + EXCHANGE_STYLES + FETCH_STYLES }, { root, document });
    this.ready = this.open(resolver);
  }

  // ------------------------------------------------------------ reading the package

  async open(resolver) {
    try {
      this.pkg = await openPackage(resolver, { supports: DRAWS });
      if (this.pkg.manifest) this.name = this.pkg.experiment.title || this.name;
      if (!this.pkg.level || this.pkg.blocked) return this.fail(this.pkg.blocked || "The package cannot be read.", this.pkg.problems);
      // A package that may not be staged is not played on a public page either, whatever else is true of it (section 13.1).
      const refused = this.local || this.unlisted ? null : stagingRefusal(this.pkg.manifest, "This package");
      if (refused) return this.fail(refused);
      // Each run given without the document its provenance names (its evidence: nothing of it is drawn), so that its bodies
      // are drawn first; the run's whole check reads it before it says anything (the reader's evidence "later"; the view's
      // third speed round), and the check's line says it is being read meanwhile (spatial_checks.js).
      this.runs = await Promise.all(this.pkg.runs.map((entry) => this.pkg.openRun(entry.run_id, { evidence: "later" })));
      const unread = this.runs.find((run) => run.blocked);
      if (unread) return this.fail(`${unread.label}: ${unread.blocked}`, unread.problems);
      // A shape of a kind the picture has no class for (spatial_kinds.js), or a population's shape it cannot draw yet, is
      // named, with why, and the package is not played.
      const undrawn = undrawnShape(this.runs);
      if (undrawn) return this.fail(`${undrawn.run.label}: ${undrawn.why}.`);
      // The picks a check refused are no runs: each is read for its reason alone, and one that cannot be read says so.
      this.refusals = await Promise.all(this.pkg.refused.map((entry) => this.pkg.refusal(entry.run_id).catch((error) => ({ run_id: entry.run_id, case_id: entry.case_id, reason: null, unread: String(error?.says || error?.message || error) }))));
      // The opening, from the manifest alone (src/spatial/comparisons.js): the two arms of the package's first comparison,
      // or its first two runs where it states none; or those of a comparison the address asked for (spatial_compare.js).
      // An arm that is a refused pick alone shows no run, and the card says so. Where no arm is a run, or the first
      // comparison cannot be read, no run is open: the card says why, and the visitor chooses runs (`idle`).
      // The package's hint, read before any arm is shown (spatial_hints.js): the runs or the comparison it asks for, where
      // the address names no comparison; then the view's record of its opening is the hint's, and the card says so there.
      await this.hints.read();
      const hinted = this.hints.arms();
      this.opening = hinted ? this.hints.opening() : this.pkg.opening;
      const shown = this.runsShown(hinted ?? this.comparing.settle());
      this.comparing.fresh = true;
      this.status = null;
      if (!shown.length) {
        this.hints.spend(); // no arm to settle: the hint is not applied to runs the visitor chooses later
        this.rest();
      } else this.setArms(shown);
    } catch (error) {
      this.fail(String(error?.says || error?.message || error), error?.code ? [{ code: error.code, says: error.says }] : []);
    }
    this.onChrome?.();
    return this;
  }

  /**
   * What the view opened on, in words, where the package states a comparison: its first, and its two arms, an arm that
   * is a refused pick alone said to be one (COMPARISONS.md, "What the view must never draw": never as an empty run).
   * The comparison's label is the package's own words. Nothing more of a comparison is drawn yet.
   */
  openingWords() {
    if (this.opening?.unread) return ["The package's first comparison cannot be read as one (the reader's problems below say why), so it opens on no run: choose the runs to show."];
    const comparison = this.opening?.comparison;
    if (!comparison) return [];
    // Said only while that comparison is the one shown: where the address or the visitor chose another, the card's own
    // choice says which (14 December 2026: opened by an address that named the second comparison, the card still said
    // it had opened on the first).
    if (this.comparing.id !== comparison.comparison_id) return [];
    const label = typeof comparison.label === "string" ? comparison.label : comparison.comparison_id;
    const arm = (item) => (item.run_id !== null ? `“${this.runs.find((run) => run.id === item.run_id)?.label ?? item.run_id}”` : `${item.case_id}, a pick a check refused before it ran, which is no run and is not shown`);
    return [`Opened on the package's first comparison, “${label}” (${kindWords(comparison)}): ${this.opening.arms.map(arm).join(", and ")}.`];
  }

  /**
   * The runs the package opens on: those the address names (`runs`: spatial_link.js), where it names runs the package
   * has (any it has not said on the card); else `ids`, the opening's, the hint's or a comparison's the address asked for.
   */
  runsShown(ids) {
    const asked = this.runsAsked;
    this.runsAsked = null;
    if (!asked) return ids;
    const known = asked.filter((id) => this.runs.some((run) => run.id === id)).slice(0, 2), unknown = asked.filter((id) => !this.runs.some((run) => run.id === id));
    this.runsRefusal = unknown.length ? `The address names ${unknown.length === 1 ? "a run" : "runs"} this package has not (${unknown.map((id) => `“${id}”`).join(", ")})${known.length ? "" : ": it opens as it would without them"}.` : null;
    return known.length ? known : ids;
  }

  /**
   * No run is open (`idle`): neither arm of the comparison is a run, or the first comparison cannot be read. Nothing is
   * drawn, nothing is said to be a run, and the card says why and offers every run to show.
   */
  rest() {
    for (const arm of this.arms) {
      if (!arm.scene) continue;
      this.root.remove(arm.scene.group);
      arm.scene.dispose();
    }
    this.arms = [];
    this.built = false;
    this.player.pause();
    const shown = this.comparing.shown();
    const why = this.opening?.unread && !shown ? this.openingWords()[0] : `Neither arm of ${shown ? `“${shown.comparison.label}”` : "the comparison"} is a run (${(shown?.arms ?? []).map((arm) => this.comparing.caseWords(arm.case_id)).join("; ")}), so no run is open: choose the runs to show.`;
    this.idle = { words: why, problems: this.opening?.unread ? this.pkg.problems.filter((problem) => problem.code.startsWith("comparison.")) : [] };
    this.labels?.clear?.();
    this.onChrome?.();
  }

  fail(words, problems = []) {
    this.failed = { words, problems };
    this.status = null;
    this.onChrome?.();
    return this;
  }

  /**
   * Show these runs as the arms, side by side, under one playhead. `lineup`: the id of a way to line them up that is
   * kept where the new arms have it (a repeat shown in an arm's place keeps the lining up of the arms before it).
   */
  setArms(ids, { lineup = null } = {}) {
    this.built = false; // until the new runs' scenes are made: nothing is placed meanwhile
    this.checks.stop(); // the arms shown before are checked no more
    for (const arm of this.arms) {
      if (!arm.scene) continue;
      this.root.remove(arm.scene.group);
      arm.scene.dispose();
    }
    const runs = ids.map((id) => this.runs.find((run) => run.id === id)).filter(Boolean).slice(0, 2); // two arms in space at most (COMPARISONS.md, its limits)
    this.idle = null;
    this.arms = runs.map((run, k) => ({ run, k, scene: null, label: run.label }));
    this.series.clear();
    this.comparing.clear();
    this.keptLineup = lineup;
    const keep = this.player.playing, time = this.player.run ? this.player.time : null;
    this.lining = new Lineup(null, runs.length); // new arms are shown at equal time, until lined up again
    this.measureFrom = null; // a part of the arms shown before is no part of these
    this.player.load(this.comparing.mark(timelineRun(runs)));
    // The steps go along saved samples, or, where the visitor chose so, from change to change of a state (spatial_workbench_steps.js).
    this.player.neighbour = (at, direction, side) => this.workbench.steps.neighbour(at, direction, side) ?? neighbourSample(runs[0], this.stepStream(), at, direction, side);
    if (time !== null) this.player.seek(time);
    const chartable = [...(runs[0]?.tracks.values() ?? [])].filter(charts);
    this.plot = chartable.some((track) => track.id === this.plot) ? this.plot : (chartable.find((track) => track.kind === "quantity")?.id ?? chartable[0]?.id ?? null);
    // The picture is fitted once where the shapes are is read: over five times of a small run, so that what moves stays
    // in the picture; at the start alone of a run too large to read through for that.
    const survey = async (run) => {
      const bytes = Object.values(run.store.index.resources).reduce((sum, entry) => sum + entry.byte_length, 0);
      const found = [];
      for (const time of firstReads(run)) await run.prepare(time); // what a shape's form needs first (a slab's depth)
      for (const part of bytes <= SURVEY_LIMIT ? [1, 0.75, 0.5, 0.25, 0] : [0]) {
        const time = run.start + part * (run.end - run.start);
        await run.prepare(time);
        const bounds = boundsOf(run, time);
        if (bounds) found.push(bounds);
      }
      // A run with no shape to draw (a medium and what bodies took from it, the bodies with no place): its picture is
      // framed by the boxes of its fields' grids, in their own frames as they stand at the start.
      if (!found.length) for (const field of run.fields?.values() ?? []) for (const epoch of field.epochs ?? []) if (epoch.grid) {
        const box = gridBox(epoch.grid), centre = [0, 1, 2].map((n) => (box.low[n] + box.high[n]) / 2);
        found.push({ centre, radius: Math.hypot(...[0, 1, 2].map((n) => (box.high[n] - box.low[n]) / 2)) });
      }
      return found; // the start is read last: it is the first state shown
    };
    Promise.all(runs.map(survey)).then((surveyed) => {
      if (this.arms.some((arm, k) => arm.run !== runs[k])) return;
      this.build(surveyed);
      if (keep || (this.autoplay && this.active)) this.player.play();
      else this.show(true); // a time asked for while the package was read: what it needs is read now
    });
  }

  /** Make the picture. `surveyed` holds, for each arm, where its shapes were at the times looked at ({ centre, radius } each). */
  build(surveyed) {
    const runs = this.arms.map((arm) => arm.run);
    // Each arm is drawn about the middle of where its shapes were at those times, and all at one scale: the widest arm's.
    const bounds = surveyed.map((found) => {
      if (!found.length) return null;
      const low = [0, 1, 2].map((n) => Math.min(...found.map((item) => item.centre[n] - item.radius))), high = [0, 1, 2].map((n) => Math.max(...found.map((item) => item.centre[n] + item.radius)));
      const centre = low.map((value, n) => (value + high[n]) / 2);
      return { centre, radius: Math.max(...found.map((item) => Math.hypot(item.centre[0] - centre[0], item.centre[1] - centre[1], item.centre[2] - centre[2]) + item.radius)) };
    });
    this.unit = runs[0]?.view.coordinates.length_unit ?? "nm";
    this.arms.forEach((arm, k) => (arm.centre = bounds[k]?.centre ?? [0, 0, 0]));
    const extent = this.together(bounds) ?? Math.max(...bounds.map((found) => found?.radius ?? 0), 0);
    this.whole = extent > 0 ? RADIUS / extent : 1; // the scale at which everything the runs' shapes pass through fits
    // What was looked at is kept: a path, once read, is fitted with it (`reframe`), and how far the shapes reach at one
    // time is what the picture is fitted to when it is brought to the body (`scaleNow`).
    this.arms.forEach((arm, k) => (arm.surveyed = surveyed[k]));
    this.moment = Math.max(0, ...surveyed.flat().map((item) => item.radius));
    this.ease = null;
    this.bodies.settle(); // a body model asked for while the runs were read, or drawn before these runs were shown
    // How near the camera may come follows what the runs open drawn as: a package opened by its model (BodyChoice.opening)
    // chooses it here, not through setBody, and the machine at a part's foot is to be reached.
    if (this.active && this.stage?.rig?.limits) this.stage.rig.limits.minDistance = this.bodies.closest() ?? CLOSEST;
    this.paths.settle(); // and a path asked for meanwhile
    this.fields.settle(); // and a field
    this.exchanges.settle(); // and an exchange
    this.trails.settle(); // and every body's trail
    this.settleCentre(); // and the part the address keeps in the middle, over one a body model keeps there
    this.hints.settle(); // and what the package's hint asks of these arms, once
    this.scale = this.scaleNow();
    // The quantity that coloured the arms before is read again for these: its scale is theirs, both together.
    const wanted = this.colourChoice;
    this.colouring = null;
    this.makeScenes();
    this.built = true;
    // A part chosen before the runs were read (the page's address): its card is said again with what is drawn now (its charts).
    if (this.selected) queueMicrotask(() => (this.onPanel?.(), this.outlined()));
    if (wanted && colourChoices(runs).some((choice) => choice.id === wanted && choice.offered)) this.setColour(wanted);
    else this.colourChoice = null;
    if (this.wanted) {
      this.player.pause();
      this.player.seek(this.wanted.time, this.wanted.side);
      this.autoplay = false;
      this.wanted = null;
    }
    // A comparison just chosen (or opened on): the tracks its change names are charted first, and its runs are lined up
    // where it gives aligned_at. A repeat put in an arm's place keeps the lining up the arms had.
    const lineup = this.comparing.fresh ? this.comparing.lineup() : this.keptLineup;
    if (this.comparing.fresh) {
      const first = this.comparing.shown()?.first();
      if (first && this.arms.some((arm) => arm.run.tracks.has(first))) this.plot = first;
      this.comparing.fresh = false;
    }
    this.keptLineup = null;
    if (lineup && this.lineups().some((choice) => choice.id === lineup)) this.setLineup(lineup);
    if (this.active) {
      this.fit();
      this.light(); // for these arms: with two, the key light has no part across their row
      this.names();
      this.show(true);
    }
    this.checks.start(); // each run's whole check, once its first picture is drawn
    // The package's first picture: its chrome after it is drawn, so that the bodies wait for no card (section 18.23). Arms
    // the visitor chose since (a comparison, a run): at once, as before, so that no frame reads a card of the arms before
    // (its table has a cell for each arm that was shown).
    if (this.builtOnce) this.onChrome?.();
    else this.chromeSoon();
    this.builtOnce = true;
  }

  /**
   * Where the arms are drawn in one space (spatial_compare.js: the package says their world frames are one), each arm's
   * centre is the middle of what both arms' shapes pass through, in its own unit, and the extent is theirs together, in
   * the first arm's unit: the same place of the world is the same place of the picture. Returns that extent, or null
   * where the arms stand side by side (each about its own middle). `bounds` are each arm's { centre, radius }, or null.
   */
  together(bounds) {
    if (!this.comparing.overlaid || this.arms.length !== 2) return null;
    const factor = this.comparing.overlayable().factor, found = bounds.map((item, k) => (item ? { centre: item.centre.map((value) => value * (k ? factor : 1)), radius: item.radius * (k ? factor : 1) } : null)).filter(Boolean);
    if (!found.length) return null;
    const low = [0, 1, 2].map((n) => Math.min(...found.map((item) => item.centre[n] - item.radius))), high = [0, 1, 2].map((n) => Math.max(...found.map((item) => item.centre[n] + item.radius)));
    const centre = low.map((value, n) => (value + high[n]) / 2);
    this.arms[0].centre = centre;
    this.arms[1].centre = centre.map((value) => value / factor);
    return Math.max(...found.map((item) => Math.hypot(item.centre[0] - centre[0], item.centre[1] - centre[1], item.centre[2] - centre[2]) + item.radius));
  }

  /** How many of the first arm's length units one of this arm's is: 1 but in one space, where lengths are brought to one unit. */
  unitScale(arm) {
    return arm.k && this.comparing.overlaid ? this.comparing.overlayable().factor : 1;
  }

  /** Each arm's scene, made anew: at the scale and the places of the picture, coloured by the quantity chosen, if any. */
  makeScenes() {
    const one = this.comparing.overlaid;
    this.shareScale(); // a field shown takes the picture's one scale: made first, for the colour the scenes are made with
    this.arms.forEach((arm, k) => {
      if (arm.scene) {
        this.root.remove(arm.scene.group);
        arm.scene.dispose();
      }
      // In one space both arms stand about one origin, each in its own tone, the second's lengths in the first's unit.
      arm.scene = new ArmScene(arm.run, { scale: this.scale * this.unitScale(arm), colours: this.colours(one ? k : null), numbers: this.stage?.numbers ?? null, dark: Boolean(this.stage?.palette?.dark), colouring: this.colouring, body: this.bodies.of(arm), lineage: this.crowd.lineage });
      arm.offset = one ? 0 : (k - (this.arms.length - 1) / 2) * GAP;
      arm.scene.group.position.x = arm.offset;
      this.root.add(arm.scene.group);
    });
    this.trail();
    this.lendFields();
    this.seen = null; // the screen the scenes were last told of: they are told again at the next frame
  }

  /**
   * Each arm's scene given its field, where one is shown (spatial_field.js): with two arms side by side each is drawn
   * within its own arm's room, so that no rule that holds everywhere runs into the other run's picture.
   */
  lendFields() {
    const one = this.comparing.overlaid;
    for (const arm of this.arms) {
      if (!arm.scene) continue;
      const guest = this.fields.of(arm);
      guest?.setRoom(this.arms.length > 1 && !one ? [arm.offset - GAP / 2, arm.offset + GAP / 2] : null);
      arm.scene.setField(guest);
      // And the marks of an exchange, in the same room.
      const marks = this.exchanges.of(arm);
      marks?.setRoom(this.arms.length > 1 && !one ? [arm.offset - GAP / 2, arm.offset + GAP / 2] : null);
      arm.scene.setGuest("exchange", marks);
    }
  }

  /**
   * The field's scale, made for the arms as they stand (spatial_field.js: prepare), and taken by the colour where a
   * quantity sampled from that field colours the bodies: one scale, so that a body's colour and the slice under it agree.
   */
  shareScale() {
    this.fields.prepare();
    if (this.colouring && this.fields.scale && this.fields.shares(this.colouring.track)) this.colouring.scale = this.fields.scale;
  }

  /**
   * The scene in sight in an arm, in its run's world and length unit ({ low, high }): the box of what its shapes pass
   * through at the times looked at (`surveyed`), with SIGHT of the picture's extent about it on every side, and never
   * past the room the opening view gives the arm. A rule that holds everywhere is drawn over it (spatial_field.js).
   */
  sightOf(arm) {
    const extent = RADIUS / ((this.whole || 1) * this.unitScale(arm)), centre = arm.centre ?? [0, 0, 0], found = arm.surveyed ?? [];
    const room = [0, 1, 2].map((n) => [centre[n] - ROOM * extent, centre[n] + ROOM * extent]);
    if (!found.length) return { low: room.map((pair) => pair[0]), high: room.map((pair) => pair[1]) };
    const low = [0, 1, 2].map((n) => Math.max(room[n][0], Math.min(...found.map((item) => item.centre[n] - item.radius)) - SIGHT * extent));
    const high = [0, 1, 2].map((n) => Math.min(room[n][1], Math.max(...found.map((item) => item.centre[n] + item.radius)) + SIGHT * extent));
    return { low, high };
  }

  /**
   * Each arm's scene given its part's path, where one is drawn and its places are read (spatial_path.js): with two
   * arms each path is drawn within its own arm's room, so that no run's path runs through the other's picture.
   */
  trail() {
    const one = this.comparing.overlaid; // in one space the runs' paths share the picture, as their places share the world
    for (const arm of this.arms) {
      if (!arm.scene) continue;
      const trail = this.paths.of(arm);
      trail?.setRoom(this.arms.length > 1 && !one ? [arm.offset - GAP / 2, arm.offset + GAP / 2] : null);
      arm.scene.setPath(trail);
      // And every body's trail of the chosen body's kind, in the same room.
      const trails = this.trails.of(arm);
      trails?.setRoom(this.arms.length > 1 && !one ? [arm.offset - GAP / 2, arm.offset + GAP / 2] : null);
      arm.scene.setGuest("trails", trails);
    }
    this.paths.recolour();
    this.trails.recolour();
  }

  /** A path's places are read: it is drawn, the picture is fitted to hold all of it, and the picture's words follow. */
  pathRead() {
    if (!this.built) return;
    if (this.reframe()) this.rescale(true);
    else this.trail();
    if (this.active) this.show(true);
    this.stage?.invalidate?.();
    this.onChrome?.();
  }

  /** A path's colours are read: the frame is drawn again, and the legend's words follow. */
  pathPainted() {
    this.stage?.invalidate?.();
    this.chromeSoon();
  }

  /** The chrome after a read that ended: once, after the next frame (the page's onChromeSoon); at once where the page gives none. */
  chromeSoon() {
    if (this.onChromeSoon) this.onChromeSoon();
    else this.onChrome?.();
  }

  /**
   * The picture's own tones: a shape the run records, an illustration, a mark; a junction's band where nothing colours it,
   * and the arrow that says which way a junction's quantity counts positive (spatial_junctions.js), the page's ink.
   */
  colours(tone = null) {
    const palette = this.stage?.palette ?? {}, dark = Boolean(palette.dark);
    const own = { simulated: new T.Color(palette.accent || "#2f8f83"), context: new T.Color(palette.ghost || palette.muted || "#8a94a0"), mark: new T.Color(MARK), junction: new T.Color(JUNCTION[dark ? "dark" : "light"]), way: new T.Color(WAY[dark ? "dark" : "light"]) };
    if (tone === null) return own;
    // In one space each arm is told by its tone (the card's --sp-arm-0 and --sp-arm-1): a recorded shape in it, an
    // illustration in a paler mix of it, a mark in a deeper one. The finishes still tell recorded from illustration.
    const base = new T.Color(tone ? SECOND_ARM : palette.accent || "#2f8f83"), white = new T.Color(dark ? "#1b2733" : "#ffffff"), black = new T.Color("#000000");
    return { ...own, simulated: base.clone(), context: base.clone().lerp(white, 0.45), mark: base.clone().lerp(black, 0.35) };
  }

  /**
   * The time of its own run an arm is read at: the playhead's, or, where the runs are lined up at an event, the
   * playhead's shifted by the arm's offset (src/spatial/lineup.js). Every arm is read on the playhead's side.
   */
  timeOf(arm) {
    return this.lining.timeOf(arm.k, this.player.time);
  }

  /** The ways the arms shown can be lined up at an event: exact events of one kind that both have. */
  lineups() {
    return this.built ? lineupsOf(this.arms.map((arm) => arm.run)) : [];
  }

  /**
   * Line the arms up at one of `lineups()` (its id), or show them at equal time from each run's start (null). The
   * playhead keeps its time, which is the first arm's own; the timeline is laid out again for the stretch both cover.
   */
  setLineup(id) {
    const choice = this.lineups().find((item) => item.id === id) ?? null;
    if ((choice?.id ?? null) === (this.lining.choice?.id ?? null)) return;
    const time = this.player.time, side = this.player.side, playing = this.player.playing;
    this.lining = new Lineup(choice, this.arms.length);
    this.comparing.clear(); // a difference is worked out again with the runs' new offset
    this.player.load(this.comparing.mark(timelineRun(this.arms.map((arm) => arm.run), { at: this.lining.at })));
    this.player.seek(time, side);
    if (playing) this.player.play();
    this.show(true);
    this.onChrome?.();
  }

  /** The time and the side an arm is read at, for words. */
  readAt(arm) {
    return { time: this.timeOf(arm), side: this.player.side };
  }

  // ------------------------------------------------------------ colour by value

  /** What the arms shown can be coloured by (src/lenses/spatial_colour.js). */
  colourChoices() {
    if (!this.built) return [];
    const choices = colourChoices(this.arms.map((arm) => arm.run));
    // In one space each run is told by its tone: a colour that carries a quantity would hide which run a part is of.
    if (this.comparing.overlaid) return choices.map((choice) => ({ ...choice, offered: false, why: "in one space each run is told by its tone: drawn side by side, it can colour the picture" }));
    // While a field is shown the picture has one scale, the field's: only a quantity sampled from that field shares it.
    if (!this.fields.id) return choices;
    const shares = (choice) => this.fields.shares(this.arms.map((arm) => arm.run.tracks.get(choice.id)).find(Boolean));
    return choices.map((choice) => (!choice.offered || shares(choice) ? choice : { ...choice, offered: false, why: "a field is shown, and the picture has its one scale: only a quantity sampled from that field shares it" }));
  }

  /** A quantity's members as the arms shown list them (the first arm's that records it), or null for one of one number. */
  membersOf(trackId) {
    return this.arms.map((arm) => arm.run.tracks.get(trackId)).find(Boolean)?.members ?? null;
  }

  /** The member chosen of a quantity that lists members ({ member_id, label }): the one last chosen, else its first; null for one of one number. */
  memberOf(trackId) {
    const members = this.membersOf(trackId);
    if (!members) return null;
    const chosen = this.memberChoice.get(trackId);
    return members.find((member) => member.member_id === chosen) ?? members[0];
  }

  /**
   * Choose a member of a quantity (its id): where that quantity colours the picture, the picture is coloured by the member;
   * a panel open names it first, and is asked for again (the page's `onPanel`), only where a part is chosen: with none,
   * the page drawing its panel again folds the card the choice was made on, on a phone's window.
   */
  setMember(trackId, memberId) {
    this.memberChoice.set(trackId, memberId);
    if (this.selected) this.onPanel?.();
    if (this.colourChoice === trackId) return this.setColour(trackId, memberId);
    this.onChrome?.();
    return Promise.resolve();
  }

  /**
   * Colour the picture by a quantity (its track's id), or by none (null), and for a quantity that lists members, by one
   * of them (its id; the one chosen before, or the first, unless given). Its range is read from every arm shown, so that
   * the arms share one scale, for that member alone; until it is, the picture stays as it was, and the page waits for it
   * (`pending`).
   */
  /** What the page's address says colours the picture (`colour=<track id>[@<member id>]`): taken up as the card's choice is. */
  setColourBy(text) {
    const [id, ...rest] = String(text ?? "").split("@"), member = rest.join("@") || null;
    // Asked before the runs are read: kept, and taken up once they are (build reads the choice).
    if (!this.built) {
      this.colourChoice = id || null;
      if (id && member) this.memberChoice.set(id, member);
      return Promise.resolve();
    }
    return this.setColour(id || null, member);
  }

  setColour(id, memberId = null) {
    const token = ++this.colourToken;
    this.colourChoice = id || null;
    if (this.colourChoice && memberId) this.memberChoice.set(id, memberId);
    if (!this.colourChoice) {
      this.reading = false;
      this.colourRefusal = null;
      if (this.colouring) {
        this.colouring = null;
        this.recolour();
      }
      this.onChrome?.();
      return Promise.resolve();
    }
    this.reading = true;
    this.chromeSoon(); // "being read", after the next frame: the picture waits for no card
    const arms = this.arms, member = this.memberOf(id);
    this.colourRefusal = null;
    // Each arm's range (src/spatial/range.js): of a quantity of one number from the index, of the member chosen its own,
    // at its place in that arm's own list, and past the reader's limit its quantity's, with a note the legend gives; an
    // arm whose quantity does not list the member has none.
    const place = (track) => (member ? (track.members?.findIndex((item) => item.member_id === member.member_id) ?? -1) : 0);
    const none = { count: 0, low: Infinity, high: -Infinity, codes: new Set(), note: null };
    return Promise.all(arms.map((arm) => { const track = arm.run.tracks.get(id), at = track ? place(track) : -1; return at >= 0 ? rangeOf(arm.run, id, { member: at, limit: this.rangeLimit }) : none; })).then((ranges) => {
      if (token !== this.colourToken || arms !== this.arms) return; // another choice, or other arms, came meanwhile
      this.reading = false;
      const track = arms.map((arm) => arm.run.tracks.get(id)).find(Boolean);
      // A range that could not be read is no range: the picture is not coloured on a scale its values may lie outside. A
      // range with ends and a note (a member's, past the reader's limit: its quantity's, which holds the member's values)
      // colours the picture, and the legend gives its note.
      const unread = ranges.map((range, k) => (range.note && !hasEnds(range) ? `${arms[k].label}: ${range.note.replace(/\.$/, "")}` : null)).filter(Boolean);
      if (unread.length) {
        this.colourChoice = null;
        this.colourRefusal = `${track.label} cannot colour the picture here: its range was not read (${unread.join("; ")}).`;
        if (this.colouring) {
          this.colouring = null;
          this.recolour();
        }
      } else {
        this.colouring = { trackId: id, track, member, ranges, scale: this.scaleFor(track, ranges, member) };
        this.recolour();
      }
      this.chromeSoon(); // a read that ended: once, after the next frame
    });
  }

  scaleFor(track, ranges, member = null) {
    return scaleOf(track, ranges, { dark: Boolean(this.stage?.palette?.dark), palette: this.stage?.palette ?? null, arms: this.arms, member });
  }

  /** The scenes made again for the colouring as it now is, with the look that fits it, and the state shown again. */
  recolour() {
    if (!this.built) return;
    this.makeScenes();
    if (this.active) {
      this.dress();
      this.light();
      this.show(true);
    }
    this.stage?.invalidate?.();
  }

  /** The stream stepped along by the timeline's keys: the charted track's, else the first. */
  stepStream() {
    const run = this.arms[0]?.run;
    return run?.tracks.get(this.plot)?.stream ?? [...(run?.streams.keys() ?? [])][0] ?? null;
  }

  /** Whether the runs shown record no shape at all: there is nothing to draw, and the card traces their values (section 13.3). */
  get traced() {
    return Boolean(this.built) && this.arms.length > 0 && this.arms.every((arm) => arm.run.shapes.size === 0);
  }

  /** For the page's word on what it is busy with (src/core/busy.js): the package is being read; a state is on its way. */
  get loading() {
    return !this.built && !this.failed && !this.idle && !this.fetches?.held; // a file waiting for the visitor is said on the card
  }

  get pending() {
    // A run or a range on its way; a body model's level of detail still to be built; a path's places or its colours
    // being read; or the charts' workbench busy.
    return Boolean(this.waiting && !this.fetches?.held) || Boolean(this.reading) || this.bodies.owing || this.paths.busy || this.workbench.busy || this.fields.busy || this.exchanges.busy || this.trails.busy || this.hints.pending || this.checks.pending;
  }

  // ------------------------------------------------------------ the lens's life

  activate() {
    const { stage } = this;
    this.active = true;
    stage.scene.add(this.root);
    stage.rig.limits = { minDistance: this.bodies.closest() ?? CLOSEST, maxDistance: 80, minPolar: 0.05, maxPolar: Math.PI - 0.05 };
    // The sun as the other views left it, given back on leaving: this view lets it cast shadows between the parts.
    const sun = stage.sun;
    if (sun) this.sunBefore ??= { cast: sun.castShadow, position: sun.position.clone(), target: sun.target?.position.clone(), bias: sun.shadow.bias, normalBias: sun.shadow.normalBias, intensity: sun.shadow.intensity, box: ["left", "right", "top", "bottom", "near", "far"].map((key) => sun.shadow.camera[key]) };
    this.dress();
    this.light();
    this.stopLook ??= stage.look?.onChange?.(() => this.active && this.light());
    if (this.built) {
      this.fit();
      this.names();
      this.show(true);
      if (this.autoplay) this.player.play();
      this.checks.start(); // a check the visitor left is begun again where it stopped short
    }
    this.workbench.sync();
  }

  deactivate() {
    const { stage } = this;
    this.autoplay = this.player.playing;
    this.player.pause();
    this.active = false;
    stage.setDrawInto?.(false); // the other views draw the stage's own picture: a preset's drawn into the room is this view's (section 18.28)
    this.checks.stop(); // a visitor who leaves the view stops its checks (the reader's `signal`)
    this.workbench.rest();
    stage.dress?.({ rich: false }); // the other views keep the look they had
    stage.scene.remove(this.root);
    if (this.cloudDraw) stage.beforeDraw?.delete(this.cloudDraw); // drawn again by the first cloud frame on coming back
    if (stage.scene) stage.scene.environment = null;
    const sun = stage.sun, before = this.sunBefore;
    if (sun && before) {
      sun.castShadow = before.cast;
      sun.position.copy(before.position);
      if (before.target) sun.target.position.copy(before.target);
      Object.assign(sun.shadow, { bias: before.bias, normalBias: before.normalBias, intensity: before.intensity });
      ["left", "right", "top", "bottom", "near", "far"].forEach((key, k) => (sun.shadow.camera[key] = before.box[k]));
      sun.shadow.camera.updateProjectionMatrix();
      this.sunBefore = null;
    }
    stage.applyPalette?.();
    this.labels.clear();
  }

  dispose() {
    this.player.removeEventListener("time", this.onTime);
    this.player.removeEventListener("state", this.wake);
    if (this.active) this.deactivate();
    this.checks.dispose();
    // What waited for a fetch of this package's is told it was let go (an abort), and the card's line stops.
    this.fetchLine.dispose();
    this.fetches?.end();
    this.hints.dispose();
    this.workbench.dispose();
    this.comparing.sweep?.dispose();
    this.stopLook?.();
    for (const arm of this.arms) arm.scene?.dispose();
    this.bodies.dispose();
    this.paths.dispose();
    this.fields.dispose();
    this.exchanges.dispose();
    this.trails.dispose();
    this.outline?.dispose();
    if (this.cloudDraw) this.stage?.beforeDraw?.delete(this.cloudDraw);
    this.cloudDepth?.dispose();
  }

  applyPalette() {
    const dark = Boolean(this.stage?.palette?.dark), one = this.comparing.overlaid;
    // A scale's colours are the theme's own: made again for it, and the state painted again.
    if (this.colouring) this.colouring.scale = this.scaleFor(this.colouring.track, this.colouring.ranges, this.colouring.member);
    this.shareScale(); // a field's scale and its drawings in the theme's colours, which a quantity sampled from it shares
    this.bodies.setPalette(this.stage?.palette);
    this.exchanges.setTheme(dark);
    this.trails.setTheme(dark);
    this.paths.setTheme(dark); // then painted again on the scale as it now is, with the scenes
    this.paths.recolour();
    for (const arm of this.arms) {
      arm.scene?.setColours(this.colours(one ? arm.k : null));
      arm.scene?.setTheme(dark);
      arm.scene?.setScale(this.colouring?.scale ?? null);
    }
    if (this.active) {
      this.light();
      this.show(true);
    }
    this.workbench.restyle(); // a chart's colours are written into it: drawn again for the theme
    this.stage?.invalidate?.();
  }

  /** The look asked of the stage while the view is shown (LOOK): without filmic light and contact shade while colour carries a quantity, or a field is shown. */
  dress() {
    const plain = Boolean(this.colouring) || Boolean(this.fields.id);
    this.stage?.dress?.({ ...LOOK, filmic: LOOK.filmic && !plain, contact: LOOK.contact && !plain });
  }

  /**
   * The light: the studio's reflections where the look draws them (else soft plain surroundings), a key light from
   * above that casts soft shadows between the parts themselves, and no floor or surface for any shadow to fall on. With
   * two arms the key has no part across the arms' row, so that no shadow falls from one run onto the other.
   */
  light() {
    const { stage } = this;
    if (!stage?.renderer || !stage.scene) return; // a stand-in stage has no renderer to prepare surroundings with
    const dark = stage.palette?.dark;
    const studio = stage.look?.on?.("reflections") ? (this.studio ??= makeStudio(stage.renderer)) : null;
    this.environment ??= makeEnvironment(stage.renderer);
    stage.scene.environment = studio || this.environment;
    // Less fill than key, so that each form has its light side and its shade.
    stage.scene.environmentIntensity = dark ? 0.7 : 0.78;
    if (stage.sky) stage.sky.intensity = dark ? 0.6 : 0.78;
    const sun = stage.sun;
    if (!sun) return;
    sun.intensity = dark ? 2.5 : 2.4;
    const wide = this.arms.length > 1 && !this.comparing.overlaid, far = 60;
    const toward = new T.Vector3(wide ? 0 : -0.5, 1, 0.55).normalize();
    sun.position.copy(toward).multiplyScalar(far);
    sun.target.position.set(0, 0, 0);
    sun.target.updateMatrixWorld();
    sun.castShadow = true;
    // The light's picture covers every arm with room to spare: each reaches RADIUS from its centre, more as it moves.
    const cover = Math.hypot(wide ? ((this.arms.length - 1) / 2) * GAP + RADIUS * 1.5 : RADIUS * 1.5, RADIUS * 1.5);
    Object.assign(sun.shadow.camera, { left: -cover, right: cover, top: cover, bottom: -cover, near: far - 2 * cover, far: far + 2 * cover });
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.bias = -0.0003;
    sun.shadow.normalBias = 0.015;
    // While colour carries a quantity, a shadow darkens it less, so that a shaded part is not read as another value.
    sun.shadow.intensity = this.colouring ? 0.5 : 0.82;
  }

  /**
   * The opening view: the arms side by side, seen a little from above, as far off as lets them reach across FILL of the
   * room the page's cards leave (its height, or its width where that is the tighter).
   */
  fit() {
    const { stage } = this;
    // The opening view is fitted to the room by its distance and moved there at its size: a preset's picture drawn into the
    // room is let go (section 18.28), and so is it for the address's camera, unless the address says it (`picture=room`).
    stage.setDrawInto?.(false);
    const { left = 0, right = 0, bottom = 0 } = stage.insets || {};
    const tall = Math.max(120, stage.height - bottom), across = Math.max(120, stage.width - left - right);
    const half = Math.tan((stage.camera.fov * Math.PI) / 360), aspect = across / tall;
    const reach = this.arms.length > 1 && !this.comparing.overlaid ? ((this.arms.length - 1) / 2) * GAP + RADIUS : RADIUS;
    const distance = Math.min(stage.rig.limits?.maxDistance ?? 80, Math.max(RADIUS / (FILL * half), reach / (FILL * half * aspect)));
    stage.rig.setView({ target: new T.Vector3(), distance, azimuth: 0, polar: 1.12 });
    this.fitted = { room: this.room(), distance };
    // The address's camera words, at the first fit only: they stand as a visitor's move of the camera does. Its target is
    // in the picture's units; its up, where it gives one, is held until the visitor moves the camera (spatial_presets.js).
    // The camera's bare words draw the picture as they always did; `picture=room` beside them (a link copied while a
    // preset's picture was drawn into the room: spatial_link.js) draws it into the room again (section 18.28).
    if (this.addressView) {
      const { target, up, ...view } = this.addressView;
      stage.rig.setView(target ? { ...view, target: new T.Vector3(...target) } : view);
      if (up) this.hints.camera.holdUp(up);
      if (this.addressInto) stage.setDrawInto?.(true);
      this.addressView = null;
      this.addressInto = false;
    }
    // Where the words that the numbers are invented stand on the screen in this view (the page's view offset for its
    // cards taken in), to be kept there under any camera.
    stage.camera.updateMatrixWorld();
    const screen = this.noteDepth.set(0, this.noteRise(), 0).project(stage.camera);
    this.noteScreen = [screen.x, screen.y];
    this.placeNote();
  }

  /**
   * The words over the picture (that the numbers are invented, that a body is the viewer's model) wrap within the room the
   * page's cards leave, never wider, so that none stands behind a card (VIEWER_AND_PACKAGER.md, section 19.12): set where
   * that room changed, never at a frame otherwise.
   */
  fitNotes() {
    if (!this.stage) return;
    this.noteRoom = this.noteRoomOf();
    const { width = 0, insets = {}, cardsLeft = 0 } = this.stage ?? {}, free = Math.max(200, width - Math.max(insets.left || 0, cardsLeft) - Math.max(insets.right || 0, this.stage?.edges?.right || 0) - 24);
    for (const tag of this.tags ?? []) {
      if (!String(tag.kind ?? "").includes("label-region") || !tag.element) continue;
      Object.assign(tag.element.style, { maxWidth: `${Math.round(free)}px`, whiteSpace: "normal", textAlign: "center" });
      tag.width = tag.element.offsetWidth;
      tag.height = tag.element.offsetHeight;
    }
    this.seen = null; // their height may have changed, and with it where they are held (spatial_body.js, pin)
  }

  /** What the words over the picture are fitted to: the room, and where the cards on the left end (the stage's `cardsLeft`). */
  noteRoomOf() {
    return `${this.room()}/${this.stage?.cardsLeft ?? 0}`;
  }

  /** What the opening view is fitted to: the page's size and what its cards cover. */
  room() {
    const { width, height, insets = {} } = this.stage;
    return [width, height, insets.left || 0, insets.right || 0, insets.bottom || 0].join("/");
  }

  /**
   * Each frame: where the room the cards leave has changed while the camera still stands where it was fitted, the
   * view is fitted again; where the camera or the screen has changed, each arm is told, so that its marks keep their
   * size on the screen and its forms the tessellation their size there needs.
   */
  watch() {
    const stage = this.stage, camera = stage?.camera;
    if (!camera || !this.built) return;
    if (this.fitted && this.fitted.room !== this.room() && Math.abs(stage.rig.distance - this.fitted.distance) < 1e-6 && stage.rig.azimuth === 0 && stage.rig.polar === 1.12 && stage.rig.target.lengthSq() === 0 && camera.up.x === 0 && camera.up.y === 1 && camera.up.z === 0) this.fit();
    if (this.noteRoom !== this.noteRoomOf()) this.fitNotes();
    const now = viewKey(camera, stage, (this.viewNow ??= new Float64Array(VIEW_KEY))), seen = this.seen;
    if (seen && now.every((value, k) => value === seen[k])) return;
    this.seen = Float64Array.from(now);
    for (const arm of this.arms) arm.scene?.setView({ camera, height: stage.height, ratio: stage.renderer?.getPixelRatio?.() }); // drawn pixels to the page's (spatial_body.js, judge)
    this.placeNote();
    // While a body model is drawn the camera may come very near: the picture's words then keep one place of the screen (spatial_body.js, pin).
    if (this.pinned) this.bodies.pin(this.pinned, stage);
    stage.invalidate?.();
  }

  /** How high above the picture's middle the words that the numbers are invented stand in the opening view, in its units. */
  noteRise() {
    return RADIUS * (this.arms.length > 1 && !this.comparing.overlaid ? 1.42 : 1.15);
  }

  /**
   * The words that the numbers are invented at the picture's top under any camera (the opening view's, or one the
   * visitor turned): where they stand on the screen in the opening view (`noteScreen`, found where it is fitted), at the
   * depth of what the camera looks at. In the opening view that is the place they were given.
   */
  placeNote() {
    const camera = this.stage?.camera, rig = this.stage?.rig, screen = this.noteScreen;
    if (!this.noteAt || !screen || !camera || !rig) return;
    camera.updateMatrixWorld();
    const depth = this.noteDepth.copy(rig.target).project(camera).z;
    // Never above the room's head: in a low room (a phone held sideways, or a panel open on one) that place stood under the
    // bar, and the words went from the picture.
    const note = this.tags?.[0], head = clearAtHead(this.labels, this.stage) + (note?.height || 0) + NOTE_LIFT + 2;
    this.noteAt.set(screen[0], Math.min(screen[1], 1 - (2 * head) / this.stage.height), depth).unproject(camera);
  }

  names() {
    this.labels.clear();
    this.tags = [];
    // What the picture says of itself for as long as it shows: that the numbers are invented (rule 6).
    if (this.pkg?.example) {
      this.noteAt = new T.Vector3(0, this.noteRise(), 0); // above the picture, clear of the bar: the timeline stands below it
      const note = this.labels.add({ text: this.pkg.example.says, anchor: this.noteAt, priority: 980, kind: "note label-region label-example", lift: NOTE_LIFT });
      note.boost = 1000;
      this.tags.push(note);
      this.placeNote();
    } else this.noteAt = null;
    // And, where a body model is drawn, that it is an illustration (rule 11): over the picture too, above those words.
    // Both then keep their place on the screen however near the camera comes (spatial_body.js, pin).
    const model = this.bodies.names(this.labels, new T.Vector3(0, this.noteRise(), 0), this.tags[0]);
    if (model) this.tags.push(model);
    this.fitNotes(); // within the room the cards leave, from their first frame
    this.pinned = model ? [...this.tags] : null;
    this.seen = null;
    // Runs with no shape have nothing to draw: the picture says where their values are, and names no arm over nothing.
    if (this.traced) {
      this.tags.push(this.labels.add({ text: `${this.arms.length > 1 ? "These runs record" : "This run records"} no shape to draw: ${this.arms.length > 1 ? "their" : "its"} values are traced on the card.`, anchor: new T.Vector3(0, 0, 0), priority: 960, kind: "note label-region", lift: 0 }));
      return;
    }
    // In one space the arms share the picture's place: the legend names each by its tone, and no name stands over it.
    if (this.arms.length < 2 || this.comparing.overlaid) return;
    for (const arm of this.arms) this.tags.push(this.labels.add({ id: `spatial:${arm.run.id}`, text: arm.label, anchor: new T.Vector3(arm.offset, RADIUS * 1.08, 0), priority: 700, lift: 6 }));
  }

  // ------------------------------------------------------------ the state at the playhead

  /** Where the picture is centred in an arm's world, in the run's length unit: the followed entity's frame, or the middle of the arm's shapes at the start. */
  originOf(arm, time, side) {
    return this.originWith(arm, time, side, this.follow);
  }

  /** The same with a given part kept in the middle (or none): where the picture was centred before a press, for the ease from it. */
  originWith(arm, time, side, follow) {
    // In one space both arms are drawn about one origin: the first arm's, in each arm's own unit, so that the same place
    // of the shared world is the same place of the picture (a part kept in the middle is the first arm's part).
    if (arm.k && this.comparing.overlaid) {
      const first = this.arms[0], factor = this.unitScale(arm), at = this.originWith(first, this.timeOf(first), side, follow);
      return [at[0] / factor, at[1] / factor, at[2] / factor];
    }
    const frameId = follow ? arm.run.entities.get(follow)?.frame_id : null;
    const frame = frameId ? arm.run.frame(frameId, time, side) : null;
    if (frame?.available) return frame.position;
    // A member of a population kept in the middle: where the run records it then (its own frame, or its place on its
    // population's position track); where it has no place then, the picture stays about the arm's middle.
    if (follow && !frameId) return this.memberPlace(arm, follow, time, side) ?? arm.centre;
    return arm.centre;
  }

  /** Where the run records a member of a population at a time, in the world, in the run's length unit; null where it has no place then. */
  memberPlace(arm, id, time, side) {
    const run = arm.run, source = run.entities.get(id) ? null : sourceOf(run, id); // the reader's `has` takes a member's form too
    if (!source || source.none) return null;
    if (source.role === "position" && source.member !== undefined) return run.pose(source.track.id, time, side, { entity: id }).position ?? null; // its population's pose track
    if (source.role === "position") {
      const frame = run.frame(source.track.frames[source.place], time, side);
      return frame.available ? frame.position : null;
    }
    // On the population's position track in the world: its row of the time's every member, read typed.
    const found = run.entitiesAt(source.track.id, time, side), k = found.values ? rowOf(found.numbers, source.member) : -1;
    return k >= 0 && found.valid[k] ? [found.values[3 * k], found.values[3 * k + 1], found.values[3 * k + 2]] : null;
  }

  /** The member of a population chosen on the page, where one is: { arm, member } (the member's id), else null. */
  chosenMember() {
    const named = this.selected ? parseId(this.selected) : null, arm = named ? this.arms.find((item) => item.run.id === named.runId) : null;
    if (!arm || !named.entityId || arm.run.entities.get(named.entityId)) return null; // a declared entity: `has` takes a member's form too
    return [...(arm.run.populations?.values() ?? [])].some((population) => isMemberOf(named.entityId, population.id)) ? { arm, member: named.entityId } : null;
  }

  /**
   * Place every arm at the playhead. Where an arm has not read what its run's own rows need at the time (its tracks and
   * its domains' arrays: what places its bodies, its parts and its members), they are asked for, and no arm is placed
   * until every arm has them: two arms are never shown at two times. What comes for a time the playhead has left is not
   * shown. A field's bricks and an exchange's stretch are asked for by their guests and never hold the bodies (section
   * 18.9): each draws what it holds meanwhile, said so, and the playhead is shown again once its read is done.
   */
  show(jumped = false) {
    if (!this.built || this.arms.some((arm) => !arm.scene)) return;
    this.checks?.asks?.(); // each run's check asked to hold the rows shown first, where the playhead or the field changed (section 18.15)
    const time = this.player.time, side = this.player.side;
    const moved = this.player.playing && !jumped && this.shown.time !== null && this.shown.side === "at" && side === "at" ? { from: this.shown.time, to: time } : null;
    const ready = this.arms.map((arm) => {
      const at = this.timeOf(arm), { needs, keep } = this.touched(arm, at, side);
      // And a field on a grid's bricks (spatial_field.js, FieldGuest.asks) and an exchange's stretch's rows
      // (spatial_exchange.js, ExchangeGuest.asks): asked for there, their resources kept, and never waited for here.
      this.fields.of(arm)?.asks(at, side, keep);
      this.exchanges.of(arm)?.asks(at, side, keep);
      return { arm, at, waits: needs.size > 0, needs: needs.size > 0, keep };
    });
    this.waiting = ready.some((item) => item.waits);
    if (this.waiting) {
      for (const { arm, at, needs } of ready) {
        if (!needs) continue;
        arm.run.prepare(at, { side }).then((found) => {
          if (found.current && this.active && this.player.time === time && this.player.side === side) this.show(true);
        });
      }
      this.readout();
      return;
    }
    for (const { arm, at, keep } of ready) {
      arm.run.store.evict(keep); // playing through a long run holds no more than its budget
      // The stretch of the arm's own run this drawn frame covers: the playhead's, read on the arm's clock.
      if (moved) (this.stretch.from = this.lining.timeOf(arm.k, moved.from)), (this.stretch.to = at);
      this.sharpen(arm, moved && this.stretch);
      arm.scene.place(at, side, this.originOf(arm, at, side));
      if (this.player.playing) this.prefetch(arm.run, at);
    }
    this.shown = { time, side };
    if (this.ease) this.zoomArms(time, side); // the centres moved with the time: the ease is drawn from where they now are
    this.outline?.follow(); // what is outlined moves with what it outlines
    if (this.exchanges.id) this.exchanges.sayTotals(); // a body's card says its total again where the stretch's rows changed
    this.readout();
    this.stage?.invalidate?.();
  }

  /**
   * What an arm's own rows need at a time: every track's resources and the static arrays of each domain's epoch (a
   * surface's: what joins what, its vertices where they stand still), as the reader's touch finds them: { needs, keep }.
   * Asked of the reader at once (RunView.touchAll, the view's third speed round): it touches every track and domain only
   * where the rows a frame needs can have changed since the frame's last call, and keeps what it kept then once each is
   * found still read (one let go meanwhile asks again: a frame is never placed from rows let go). Its rule is the reader's
   * own (touchKey): the same segment of every stream, on a saved row or between two as it stood, the chunks of the rows
   * about the time, every domain's epoch and the side. A run whose reader gives no such call is touched whole.
   */
  touched(arm, at, side) {
    const run = arm.run, needs = new Set(), keep = new Set();
    if (typeof run.touchAll === "function") {
      if (run.touchAll(at, side, needs, keep)) this.touchesSpared = (this.touchesSpared ?? 0) + 1;
      return { needs, keep };
    }
    for (const id of run.tracks.keys()) run.touch(id, at, side, needs, keep);
    for (const domain of run.domains.values()) domain.touch(at, side, needs, keep);
    return { needs, keep };
  }

  /**
   * How sharply each turning frame's marks are drawn: from the angle the recorded phase sweeps over the stretch of the
   * run this drawn frame covers, summed without sign, so that a reversal inside the stretch is not lost (section 13.4).
   * A jump of the playhead is no motion, and neither is a pause: the marks are then sharp. `moved` is the stretch of the
   * arm's own run the frame covers ({ from, to }), or null.
   *
   * Only a frame the arm's scene draws something on is read (ArmScene.wantsSharpness): a shape of its own, or a body
   * model's turning part, unless the model's scene judged at the placing before that no turn of that part can be seen (its
   * body a few pixels on the screen, or wholly off it) and the visitor holds nothing of its body (heldIn). Every other
   * turning frame is left unread for the placing and drawn sharp (ArmScene.skipSharpness); a part found after all to be
   * seen at that placing reads its own then, from the same stretch (`arm.reading`, sharpOf).
   */
  sharpen(arm, moved) {
    const scene = arm.scene, run = arm.run, reading = (arm.reading ??= { from: NaN, to: NaN, moving: false, read: (id) => this.sharpOf(arm, id) });
    reading.moving = Boolean(moved && moved.to > moved.from);
    if (reading.moving) (reading.from = moved.from), (reading.to = moved.to);
    scene.readSharp = reading.read;
    scene.body?.hold(this.heldIn(arm));
    // The run's turning frames, found once for the arm.
    const turned = (arm.turned ??= [...run.frames].filter(([, found]) => found.frame.phase_attachment).map(([id]) => id));
    for (const id of turned) {
      if (scene.wantsSharpness && !scene.wantsSharpness(id)) {
        scene.skipSharpness(id);
        arm.sharpShown?.delete(id); // seen again, it starts where its judgement then stands
      } else scene.setSharpness(id, this.sharpOf(arm, id));
    }
  }

  /**
   * How sharply one turning frame of an arm is drawn over the stretch the arm's reading holds (sharpen): 1 where the frame
   * does not move (a pause, a jump), at once. While the run plays, the judgement is the sharpness of the turns the frame's
   * recorded phase makes in a frame of the page's nominal length (SHARP.frame), at the run's recorded rate over the drawn
   * frame's stretch and the play's speed; and what is drawn moves toward it over the visitor's time (SHARP.fade), from
   * where it stood (`arm.sharpShown`: 1 after a pause, so that the threads fade into their swept forms as play begins; a
   * frame seen again after it was left unread starts at its judgement). Each frame's last reading is kept from the frame
   * before (`arm.phases`): where play goes on, this frame's stretch starts where that one ended, and its first reading is
   * that one's last.
   */
  sharpOf(arm, id) {
    const reading = arm.reading, attachment = arm.run.frames.get(id)?.frame.phase_attachment, shown = (arm.sharpShown ??= new Map());
    if (!reading?.moving || !attachment) {
      shown.set(id, 1);
      return 1;
    }
    const kept = (arm.phases ??= new Map()), span = reading.to - reading.from, speed = Math.abs(this.player?.speed ?? 1) || 1;
    const turns = this.sweptTurns(arm.run, attachment.track_id, reading.from, reading.to, kept.get(id) ?? kept.set(id, { time: NaN, value: NaN, segment: null }).get(id));
    const judged = sharpness(span > 0 ? (turns / span) * speed * SHARP.frame : 0, 1), was = shown.get(id);
    // The visitor's time the drawn frame took: its stretch of the run at the play's speed.
    const eased = was === undefined ? judged : was + (judged - was) * (1 - Math.exp(-span / speed / SHARP.fade)), now = Math.abs(judged - eased) < SHARP.snap ? judged : eased;
    shown.set(id, now);
    return now;
  }

  /**
   * The entities of an arm's run the visitor holds now, as the outline gathers them (outlined): the part chosen (a part of
   * the picture's own chosen holds the part it is drawn on), the part under the pointer, the part kept in the middle, and
   * each entity an entry chosen marks. Gathered anew only where one of those changed; kept in a set made once for the arm.
   */
  heldIn(arm) {
    const held = (arm.held ??= { selected: undefined, hovered: undefined, follow: undefined, ids: new Set() });
    if (held.selected === this.selected && held.hovered === this.hovered && held.follow === this.follow) return held.ids;
    Object.assign(held, { selected: this.selected, hovered: this.hovered, follow: this.follow });
    const ids = held.ids, runId = arm.run.id;
    ids.clear();
    for (const id of [this.selected, this.hovered]) {
      const named = parseId(id), own = named ? null : parseOwnId(id);
      if (named?.runId === runId && named.entityId) ids.add(named.entityId);
      if (own?.runId === runId) ids.add(own.entity);
    }
    if (this.follow) ids.add(this.follow);
    const asked = parseEntryId(this.selected), entry = asked?.runId === runId ? entryOf(arm.run, asked.entryId) : null;
    for (const id of (entry ? markedBy(arm.run, entry) : null) ?? []) ids.add(id);
    return ids;
  }

  /**
   * The turns a phase sweeps over a stretch (from, to], summed without sign: read at the stretch's ends and at each saved
   * sample between them (the reader's `nextTime`), so that a reversal at a saved sample is never lost and nothing is read
   * twice; within one segment only (across a boundary two values are not one motion). Past MOST_SAVED readings (a slow
   * frame, or a fast play of a finely saved run) the rest of the stretch in one step, and in one step too once the sum
   * reaches what draws the part as its swept form alone. `last` holds the last reading ({ time, value, segment, next }),
   * written in place.
   */
  sweptTurns(run, trackId, from, to, last) {
    let time = from, value = last.value, segment = last.segment, next = NaN, turns = 0;
    if (last.time !== from) {
      const first = run.sample(trackId, from);
      (value = first.value ?? NaN), (segment = first.segment ?? null), (next = first.nextTime ?? NaN);
    } else next = last.next ?? NaN;
    for (let k = 0; k < MOST_SAVED && time < to; k += 1) {
      // The next saved sample inside the stretch, or its end: its end at once past MOST_SAVED readings, or once the sum
      // reaches BLUR.single turns, past which the part is drawn as its swept form alone.
      const at = Number.isFinite(next) && next > time && next < to && k < MOST_SAVED - 1 && turns < BLUR.single ? next : to;
      const now = run.sample(trackId, at);
      if (Number.isFinite(value) && now.value !== undefined && now.segment === segment) turns += Math.abs(now.value - value) / TURN;
      (time = at), (value = now.value ?? NaN), (segment = now.segment ?? null), (next = now.nextTime ?? NaN);
    }
    last.time = to;
    last.value = value;
    last.segment = segment;
    last.next = next;
    return turns;
  }

  /** Ask for what the run needs a little ahead of the playhead, so that playing does not wait at a resource's edge. */
  prefetch(run, time) {
    if (this.fetches?.told) return; // files wait on the server's word: nothing ahead of what is needed
    const ahead = Math.min(run.end, time + this.player.speed * 1.5), needs = new Set(), keep = new Set();
    // Asked again only once the time ahead has moved on a quarter of a second of play at the speed shown: touching every
    // track grows with the bodies (2,570 calls at 256 bodies), and the time ahead moves a sixtieth of that a frame.
    const asked = (this.prefetched ??= new WeakMap()).get(run);
    if (asked !== undefined && Math.abs(ahead - asked) < this.player.speed * 0.25) return;
    this.prefetched.set(run, ahead);
    // In a slot of its own ("ahead"), so that asking ahead does not make the next frame touch whole.
    if (typeof run.touchAll === "function") run.touchAll(ahead, "at", needs, keep, "ahead");
    else {
      for (const id of run.tracks.keys()) run.touch(id, ahead, "at", needs, keep);
      for (const domain of run.domains.values()) domain.touch(ahead, "at", needs, keep);
    }
    for (const name of needs) run.store.read(name).catch(() => {});
  }

  /** Fill the card's values at the playhead, where the card stands. */
  readout() {
    this.card.readout();
  }

  update(dt, time, real) {
    if (!this.active) return false;
    this.player.tick(real ?? dt);
    if (this.ease) {
      // An ease of the picture's scale (`seePath`): a step of it at each frame, to its end. `dt` is the frame's step in
      // milliseconds for what glides, never more than a tenth of a second, so that a hitch is no jump.
      this.ease.elapsed += dt;
      if (this.ease.elapsed >= EASE_MS) this.ease = null;
      this.zoomArms();
      this.stage?.invalidate?.();
    }
    this.watch();
    this.cloudFrame();
    return this.player.playing || Boolean(this.waiting && !this.fetches?.held) || Boolean(this.ease);
  }

  /**
   * Cells in a cloud (spatial_cloud.js, VIEWER_AND_PACKAGER.md section 20.3), at each frame a field's volume is drawn:
   * the bodies' envelopes write their depth after their glass, what is thin is drawn after the cloud, and the depth of
   * what the cloud stops at is drawn before the picture, from where the camera stands now, for each volume's march (a
   * model's envelopes stand for its group, whose pieces lie inside them). Where no volume is drawn, all is as before.
   */
  cloudFrame() {
    // Where no field is shown and none was clouded, nothing at all.
    if (!this.fields.guests.size && !this.clouded) return;
    const volumes = (this.cloudVolumes ??= []);
    volumes.length = 0;
    for (const guest of this.fields.guests.values()) {
      const volume = guest.drawings.get("volume");
      if (volume?.mesh.visible) volumes.push(volume);
    }
    const on = volumes.length > 0 && Boolean(this.stage?.renderer);
    if (!on && !this.clouded) return;
    const models = this.arms.map((arm) => arm.scene?.body?.model).filter(Boolean);
    for (const model of models) model.cloud?.(on);
    this.cloudDraw ??= () => this.cloudDepthNow();
    if (!on) {
      this.clouded = false;
      cloudOrder([this.root], false);
      this.stage?.beforeDraw?.delete(this.cloudDraw);
      return;
    }
    this.clouded = true;
    cloudOrder([this.root], true);
    // The depth is drawn just before each picture, from the camera as it then stands: what ticks after this one (a
    // preset's aim) moves the camera after the lens's step, and a depth drawn here would lag it by a frame.
    if (this.stage.beforeDraw) this.stage.beforeDraw.add(this.cloudDraw);
    else this.cloudDepthNow();
  }

  /** The depth of what each volume shown stops at, drawn now (cloudFrame), and given to each. */
  cloudDepthNow() {
    const volumes = [];
    for (const guest of this.fields.guests.values()) {
      const volume = guest.drawings.get("volume");
      if (volume?.mesh.visible) volumes.push(volume);
    }
    if (!volumes.length) return;
    const models = this.arms.map((arm) => arm.scene?.body?.model).filter((model) => model?.cloud);
    this.cloudDepth ??= new CloudDepth(this.stage);
    const texture = this.cloudDepth.draw([this.root], models.flatMap((model) => model.envelopes), models.map((model) => model.root));
    for (const volume of volumes) volume.stops(texture);
  }

  /** Go to a time of the run, paused. Asked before the package is read, it is made once the run is there. */
  seek(time, side = "at") {
    if (!this.built) return void (this.wanted = { time, side });
    this.player.pause();
    this.player.seek(time, side);
  }

  /** Go to a time of one arm's own run, paused: the playhead's time that stands for it, at which the arm is read at that time exactly. */
  seekRun(arm, time, side = "at") {
    this.seek(this.lining.stop(arm.k, time), side);
  }

  /** The page's scale bar: none where nothing is drawn (the trace view). */
  scaleInfo() {
    // While the picture eases from one scale to another the bar gives the scale in effect at the frame.
    return this.built && !this.traced ? { micronsPerUnit: MICRONS[this.unit] / (this.scale * this.zoomNow()), note: this.follow ? "centred on the part kept in the middle" : "" } : null;
  }

  // ------------------------------------------------------------ what can be chosen and read (spatial_inspector.js)

  has(id) {
    return this.inspector.has(id);
  }

  /** The part the page chose. The card follows: it offers to measure from it, or measures to it. */
  setSelection(id) {
    const before = this.selected;
    this.selected = this.has(id) ? id : null;
    if (this.selected !== this.hints.part) this.hints.part = null; // another part chosen, or none: the visitor's from now on
    if (before !== this.selected && this.built) (this.fields.chosenChanged(), this.onChrome?.(), this.onAddress?.()); // Eaten takes the choice up at rest too
    // Every body's trail drawn: the one chosen now stands out among them.
    if (before !== this.selected && this.built && this.trails.mode) for (const arm of this.arms) this.trails.of(arm);
    this.outlined();
  }

  /**
   * The next body, or the one before, among the bodies of the same type as the one chosen (each a declared entity of the
   * same arm, in the run's order), for the page's ] and [ (src/ui/viewer.js): its id, or null where none is chosen. Where
   * the one chosen is kept in the middle, the next is.
   */
  step(direction) {
    const named = this.selected ? parseId(this.selected) : null, arm = named ? this.arms.find((one) => one.run.id === named.runId) : null;
    const entity = arm && named.entityId ? arm.run.entities.get(named.entityId) : null;
    if (!entity) return null;
    const like = arm.run.entitiesOfType(entity.type).map((id) => arm.run.entities.get(id)).filter(Boolean); // the reader's, in the run's order
    if (like.length < 2) return this.selected;
    const next = like[(like.indexOf(entity) + direction + like.length) % like.length];
    if (this.follow === entity.id) this.setFollow(next.id);
    return entityId(arm.run.id, next.id);
  }

  /**
   * A body's tools on its card (the inspector's lead, made only where the page draws it): each of its quantities charted
   * by a press on the workbench, everything saved of it, a second body added to a chart that charts the same quantity
   * of another, and the body before and the next among those of its type, kept in the middle where one is.
   */
  partTools(arm, id) {
    const entity = arm.run.entities.get(id);
    if (!entity || !this.workbench) return [];
    const bench = this.workbench, run = arm.run;
    const items = bench.offered().filter((item) => item.entity_id === id && run.tracks.get(item.track_id));
    const chart = (form) => {
      bench.add(form);
      if (!bench.open) bench.toggle(true);
    };
    const tools = [];
    for (const item of items) tools.push(h("button", { type: "button", class: "pill-button sp-part-chart", dataset: { track: item.track_id }, onclick: () => chart({ kind: item.category ? "strip" : "line", series: [item.series] }) }, `Chart its ${(run.tracks.get(item.track_id).label ?? item.label).toLowerCase()}`));
    // A quantity of it that lists members: the member chosen, as the workbench starts a series of one (its `memberFor`).
    for (const item of bench.offeredMembers().filter((one) => one.entity_id === id && run.tracks.get(one.track_id))) {
      const member = bench.memberFor(item);
      if (!member) continue;
      tools.push(h("button", { type: "button", class: "pill-button sp-part-chart sp-part-member", dataset: { track: item.track_id, member: member.member_id }, onclick: () => chart({ kind: "line", series: [{ ...item.series, member_id: member.member_id }] }) }, `Chart its ${(run.tracks.get(item.track_id).label ?? item.label).toLowerCase()}: ${member.label ?? member.member_id}`));
    }
    if (items.length > 1) tools.push(h("button", { type: "button", class: "pill-button sp-part-everything", onclick: () => chart({ kind: "rows", series: items.map((item) => item.series) }) }, "Chart everything saved of it"));
    // A chart that charts the same quantity of other bodies (a line chart of that track alone): this body added to it.
    bench.charts.forEach((one, k) => {
      if (one.kind !== "line" || !one.series.length) return;
      const track = one.series[0].track_id, mine = items.find((item) => item.track_id === track && !item.category);
      if (!mine || one.series.some((series) => series.track_id !== track || series.worked || series.member_id) || one.series.some((series) => series.entity_id === id)) return;
      tools.push(h("button", { type: "button", class: "pill-button sp-part-add", dataset: { chart: String(k) }, onclick: () => (bench.change(k, { series: [...one.series, mine.series] }), bench.open || bench.toggle(true)) }, `Add ${entity.label} to the chart of ${(run.tracks.get(track).label ?? mine.label).toLowerCase()}`));
    });
    const like = run.entitiesOfType(entity.type).map((id) => run.entities.get(id)).filter(Boolean);
    if (like.length > 1) {
      const go = (direction) => (event) => emit(event.currentTarget, "cells-select", { id: this.step(direction), fly: true });
      tools.push(
        h("button", { type: "button", class: "pill-button sp-part-before", title: "The one before among the bodies of its type ([ or Page Up)", onclick: go(-1) }, "The one before"),
        h("button", { type: "button", class: "pill-button sp-part-next", title: "The next among the bodies of its type (] or Page Down)", onclick: go(1) }, "The next"),
        h("p", { class: "sp-modelled-why" }, `${like.indexOf(entity) + 1} of ${like.length} of its type (${entity.type})`)
      );
    }
    // What it took from the field drawn and gave to it over the stretch, and row by row (spatial_exchange.js).
    const total = this.exchanges.cardFor(arm, id), rows = total ? this.exchanges.chartFor(arm, id, SpatialChart) : null;
    const took = total ? [h("div", { class: "sp-exchange-card", role: "group", "aria-label": `What ${entity.label} took and gave` }, h("h4", {}, "What it took and gave"), total, rows)] : [];
    return [...(tools.length ? [h("div", { class: "sp-modelled-tools", role: "group", "aria-label": `Charts and neighbours of ${entity.label}` }, ...tools)] : []), ...took];
  }

  /** Measure from a part (its id) to whichever part is chosen next, at the playhead; null stops measuring. */
  setMeasure(id) {
    this.measureFrom = id && this.has(id) ? id : null;
    this.onChrome?.();
  }

  /**
   * The measurement from the part measured from to the part chosen, at the playhead (spatial_inspector.js), or null.
   * The two parts are found once for each choice; at each time only their places are read.
   */
  measurement() {
    if (!this.measureFrom || !this.selected || this.selected === this.measureFrom) return null;
    const key = `${this.measureFrom}\n${this.selected}`;
    if (this.measured?.key !== key || this.measured.arms !== this.arms) this.measured = { key, arms: this.arms, a: this.inspector.find(this.measureFrom), b: this.inspector.find(this.selected) };
    return this.inspector.measure(this.measured.a, this.measured.b);
  }

  /**
   * The part under the pointer (the page's id from its own press, src/ui/viewer.js), outlined (spatial_outline.js): only
   * what a press would choose ever lights. Null lets go.
   */
  setHover(id) {
    if ((id || null) === this.hovered) return; // the pointer still over the same part: nothing to find again
    this.hovered = id || null;
    this.outlined();
  }

  /**
   * Outline what is under the pointer and what is chosen, and, where an entry of how the run is modelled is chosen, what
   * it applies to (none for an entry of the whole run). Found again only where one of them changed; nothing is made at a
   * frame.
   */
  outlined() {
    if (!this.stage || !this.built) return;
    this.outline ??= new Outline(this.stage, this.root);
    const asked = parseEntryId(this.selected), arm = asked ? this.arms.find((one) => one.run.id === asked.runId) : null, entry = arm ? entryOf(arm.run, asked.entryId) : null;
    const ids = entry ? markedBy(arm.run, entry) : null;
    if (this.outline.set(this.arms, { hover: this.hovered, chosen: parseId(this.selected) || parseOwnId(this.selected) ? this.selected : null, marked: ids?.size ? { arm, ids } : null })) this.stage.invalidate();
  }

  // What the page asks of every view and this one has no use for.

  setIsolate() {}

  setSpecies() {}

  setAtlas() {}

  goToScale() {}

  focus() {}

  entities() {
    return this.sections().flatMap((section) => section.entities);
  }

  /**
   * Whether the list of parts is asked again with the words typed in it (src/ui/viewer.js): only where a run shown has a
   * population, whose members it finds by their numbers; any other package's list is filtered by the list itself.
   */
  get sectionsByWords() {
    return this.arms.some((arm) => arm.run.populations?.size > 0);
  }

  /** The list of parts (spatial_inspector.js); `query`, the words typed in it, finds a member of a population by its number. */
  sections(query = "") {
    return this.inspector.sections(query);
  }

  describe(id) {
    return this.inspector.describe(id);
  }

  // ------------------------------------------------------------ what the card chooses (spatial_card.js)

  /** What each run shown says of its own completion where it is not complete, in words. */
  completionWords() {
    return this.card.completionWords();
  }

  /** The picks a check refused before they ran, each with its reason. */
  refusedWords() {
    return this.card.refusedWords();
  }

  setPlot(id) {
    this.plot = id;
    this.onChrome?.();
  }

  setFollow(id) {
    this.follow = id || null;
    this.centreRefusal = null; // the visitor's own choice now, whatever the address asked
    this.close = false; // the visitor's own choice of what is kept in the middle: no press of a path's brought the picture to it
    if (this.ease) {
      this.ease = null;
      this.zoomArms();
    }
    this.bodies.followed = null; // the visitor's own choice now, whatever a model had kept in the middle
    if (!this.rescale()) this.show(true);
    if (this.built) this.onAddress?.(); // the address carries it (`centre`: spatial_link.js)
    this.onChrome?.();
  }

  /**
   * The part the page's address keeps in the middle (`centre=<entity id>`, or `centre=origin` for none: spatial_link.js):
   * parked until the runs are built, then taken up over one a body model keeps there; one no run shown declares, or one
   * with no frame of its own, is said on the card and not applied.
   */
  setCentre(word) {
    this.centreAsked = String(word ?? "");
    if (this.built) {
      this.settleCentre();
      if (!this.rescale()) this.show(true);
      this.onChrome?.();
    }
  }

  /** The address's centre taken up, once the arms are built (build: after the body, before the hint). */
  settleCentre() {
    const word = this.centreAsked;
    if (word === undefined) return;
    this.centreAsked = undefined;
    const found = centreFor(word, this.arms);
    this.centreRefusal = found.refusal ?? null;
    if (found.refusal) return;
    this.follow = found.follow;
    this.close = false;
    this.bodies.followed = null; // the address's choice, not a model's
  }

  /** The runs the page's address names (`runs=<id>[,<id>]`: spatial_link.js), told before the package is read. */
  setRuns(words) {
    if (!this.opening) this.runsAsked = parseRuns(words);
  }

  /**
   * The link to the view as it stands (the card's "Copy a link to this view"): its words (spatial_link.js, linkWords),
   * with the viewer's own opening and every choice stated outright; the page makes it a whole address (onLink). Nothing
   * is written into the page's own address.
   */
  link() {
    return linkWords(this);
  }

  // ------------------------------------------------------------ a body drawn with a model (spatial_body.js)

  /**
   * Draw the runs' bodies with one of the viewer's body models (its id, as `bodies.choices()` gives it), or with the
   * runs' own recorded shapes (null, or the address's word `shapes`), which is how a package opens unless its entries
   * name a model and an organism this viewer holds (BodyChoice.opening). A model that does not fit the runs shown is
   * not drawn, and the card says why. Asked before the runs are read (the page's address), it is taken up once they are.
   */
  setBody(id) {
    if (!this.bodies.choose(id || null)) return;
    // In one space a body model is not drawn (spatial_compare.js: overlayable): the arms then stand side by side again,
    // each about its own middle, so the picture is made anew from what was looked at; and back in one space with none.
    if (this.comparing.space === "one" && this.built) this.build(this.arms.map((arm) => arm.surveyed ?? []));
    else this.rescale(true);
    if (this.active) {
      this.stage.rig.limits.minDistance = this.bodies.closest() ?? CLOSEST;
      this.names();
    }
    this.onAddress?.();
    this.onChrome?.();
  }

  /**
   * How the threads of a body model are drawn (section 19.7): "forms" (each in its form, a bundle by rule, the picture's
   * own) or "rigid" (as the run turns them). The models' scenes are made again; the address keeps it in the model's word.
   */
  setThreads(mode) {
    if (!this.bodies.setThreads(mode)) return;
    this.rescale(true);
    this.onAddress?.();
    this.onChrome?.();
  }

  /**
   * The picture's scale as it now should be: fitted to everything the runs' shapes pass through, or, while a body model
   * is drawn and a part it draws is kept in the middle, to the model (spatial_body.js). Where it changed, or with
   * `remake`, the scenes are made again at it and the state is shown again. Returns whether they were.
   */
  rescale(remake = false) {
    if (!this.built) return false;
    const scale = this.scaleNow();
    if (scale === this.scale && !remake) return false;
    this.scale = scale;
    this.recolour();
    return true;
  }

  // ------------------------------------------------------------ the charts' workbench (spatial_workbench.js)

  /**
   * The charts asked for: the workbench opens with them once the runs are read. An address asks with the value of its
   * `charts`; a package's hint would ask with a list of charts in the form, and say that it is a hint (`asks`:
   * spatial_workbench.js, setCharts, which says what comes back).
   */
  setCharts(asked, asks = "address") {
    return this.workbench.setCharts(asked, asks);
  }

  /**
   * The address's word for the opening (`opening=viewer`: the viewer's own opening, whatever the package suggests), and
   * whether the address states the camera (`camera`: azimuth, polar or distance), told by the page as the lens is made;
   * or the card's press for the viewer's own opening once the runs are shown (spatial_hints.js, HintChoice.ask).
   */
  setOpening(word, { camera = null, select = false, picture = null } = {}) {
    // The address's camera ({ azimuth, polar, distance }, each where it is given), told before the runs are built: taken
    // up by the first fit of the opening view, which would otherwise put the opening view in its place (fit). And whether
    // its picture is drawn into the room the cards leave (`picture=room`, read only beside the camera's words: section 18.28).
    if (camera && typeof camera === "object" && !this.built) {
      this.addressView = camera;
      this.addressInto = picture === PICTURE_ROOM;
    }
    return this.hints.ask(word, { camera: Boolean(camera), select: Boolean(select) });
  }

  /**
   * What the page's address carries of this view, each under its own key: the body model the runs' bodies are drawn
   * with (`body`; none: the runs' own recorded shapes) and the charts of the workbench (`charts`; none). The page
   * writes it when the view calls `onAddress`. And `opening=viewer` where the viewer's own opening was asked for.
   */
  address() {
    // Written once by any change: the part the hint chose writes the address at its time from now on, as any part does (onTime).
    this.hints.part = null;
    return this.addressWords();
  }

  /**
   * The words `address` gives, read with no change to what it writes next: the page's own address, and the copied link's
   * (spatial_link.js, linkWords). Beside the choices' own words: the part kept in the middle (`centre`; `origin` where
   * none is and a package's hint would keep one) and the runs shown where no other word gives them (`runs`).
   */
  addressWords() {
    // A package that states comparisons also carries the one shown (`compare`) and the space its arms are drawn in (`space`).
    // The part or the entry chosen (`select`), and the playhead's time (`time`, and `side=before` just before an event).
    const chosen = this.selected ? { select: this.selected, time: String(this.player.time), side: this.player.side === "before" ? "before" : null } : { select: null };
    // What colours the picture (`colour=<track id>`, with "@<member id>" for a quantity that lists members).
    const member = this.colourChoice ? this.memberChoice.get(this.colourChoice) : null, colour = this.colourChoice ? `${this.colourChoice}${member ? `@${member}` : ""}` : null;
    // The part kept in the middle: none written where a body model keeps it by itself (and would again), unless a hint asks
    // for another; `origin` where none is and the hint would keep one.
    const compared = this.pkg && this.comparing.list().length ? this.comparing.address() : {}, asks = this.hints.asksCentre();
    const centre = this.follow ? (this.follow === this.bodies.followed && !asks ? null : this.follow) : asks ? CENTRE_ORIGIN : null;
    return { body: this.bodies.address(), colour, path: this.paths.address(), field: this.fields.address(), exchange: this.exchanges.address(), trails: this.trails.address(), charts: this.workbench.address(), population: this.crowd.address(), ...(this.hints.address() ? { opening: this.hints.address() } : {}), ...compared, centre, runs: runsWord(this, { compare: compared.compare || null, hinted: true }), ...chosen };
  }

  // ------------------------------------------------------------ a population (spatial_population.js)

  /** What the address says of the populations shown (`population=`: "lineage", "of=<quantity>"): taken up at once, kept for runs read later. */
  setPopulation(words) {
    if (!this.crowd.choose(words)) return void this.onChrome?.();
    if (this.built) this.recolour(); // lineage is drawn by the scenes, made again
    this.onAddress?.();
    this.onChrome?.();
  }

  /** Draw a population's lineage, the picture's own lines from a parent's last place to its daughters, or not. */
  setLineage(on) {
    this.setPopulation([on ? "lineage" : null, this.crowd.of ? `of=${this.crowd.of}` : null].filter(Boolean).join(";"));
  }

  /** The quantity of a population the viewer's own histogram is of (its track's id), or none (null). */
  setHistogram(trackId) {
    this.setPopulation([this.crowd.lineage ? "lineage" : null, trackId ? `of=${trackId}` : null].filter(Boolean).join(";"));
  }

  /**
   * A member of a population found by its number, in the first arm that holds it in a table read so far: its page id,
   * or null. The page chooses it (the card emits it, as the list does).
   */
  findMember(number, populationId = null) {
    for (const arm of this.arms) for (const found of this.inspector.membersAsked(arm.run, String(number))) if (!populationId || found.id === entityId(arm.run.id, `${populationId}:${number}`)) return found.id;
    return null;
  }

  // ------------------------------------------------------------ an exchange between bodies and a field (spatial_exchange.js)

  /** Draw an exchange (its id, or the address's words: spatial_exchange.js, parseExchange), or none (null). */
  setExchange(asked) {
    const changed = this.exchanges.choose(asked || null);
    if (!this.built || !changed) return;
    this.exchangeChanged();
  }

  /** The exchange's stretch, length, whose or member (spatial_exchange.js, ExchangeChoice.set). */
  setExchangeWay(change) {
    this.exchanges.set(change);
    this.exchangeChanged();
  }

  exchangeChanged() {
    if (!this.built) return;
    this.lendFields();
    this.onPanel?.();
    this.onAddress?.();
    this.onChrome?.();
    if (this.active) this.show(true);
    this.stage?.invalidate?.();
  }

  /** An exchange's times, rows or scale are read: the playhead's own stretch is placed again (never the read's). */
  exchangeRead() {
    if (!this.built) return;
    this.guestRead();
    this.chromeSoon();
  }

  /**
   * A guest's read has ended (a field's bricks, an exchange's rows): the playhead shown again, now, where nothing plays;
   * while the run plays its next frame shows it (a placing now would be read as no motion, and its parts drawn sharp).
   */
  guestRead() {
    if (!this.built) return;
    if (this.active && !this.player.playing) this.show(true);
    this.stage?.invalidate?.();
  }

  // ------------------------------------------------------------ a field given by a rule (spatial_field.js)

  /**
   * Show a field the runs state (its id, or the address's words: spatial_field.js, parseField), or none (null). A
   * quantity that colours the bodies and is not sampled from that field is let go of: the picture has one scale, the
   * field's. Asked before the runs are read (the page's address), it is taken up once they are.
   */
  setField(asked) {
    const changed = this.fields.choose(asked || null);
    if (!this.built) return;
    if (this.fields.id && this.colouring && !this.fields.shares(this.colouring.track)) {
      const label = this.colouring.track.label;
      this.setColour(null);
      this.colourRefusal = `${label} no longer colours the bodies: a field is shown, and the picture has its one scale, which only a quantity sampled from that field shares.`;
    }
    if (changed) this.fieldChanged();
  }

  /**
   * A choice of the field's changed: with `moved`, only where the slice stands or the level's value (each arm's drawings
   * laid again, nothing made anew), and the card and the address follow only where the visitor let go (`settled`);
   * else the scale too, and the scenes are made again on it.
   */
  fieldChanged({ moved = false, settled = true } = {}) {
    if (!this.built) return;
    if (moved) this.fields.relay();
    else this.recolour(); // which dresses the stage again: without filmic light while a field is shown
    this.stage?.invalidate?.();
    if (!settled) return;
    this.onAddress?.();
    this.onChrome?.();
  }

  /** Draw the field shown as `name` (one of spatial_field.js's DRAWINGS), or not: at least one way stays. */
  setFieldDrawn(name, on) {
    const drawn = new Set(this.fields.drawn);
    if (on) drawn.add(name);
    else drawn.delete(name);
    if (!drawn.size) return;
    this.fields.drawn = drawn;
    this.fieldChanged();
  }

  /** Where the slice crosses its axis (`at`, in the first run's length unit), which axis (0, 1, 2), and its turn in degrees: each where given. */
  moveSlice({ axis, at, turn }, settled = true) {
    const fields = this.fields;
    if (axis !== undefined && axis !== fields.axis) (fields.axis = axis), (fields.at = null); // across another axis, it starts at that axis's middle
    if (at !== undefined) fields.at = at;
    if (turn !== undefined) fields.turn = turn;
    this.fieldChanged({ moved: true, settled });
  }

  /** The level surface's value, in the field's unit. */
  setFieldValue(value, settled = true) {
    if (!Number.isFinite(value)) return;
    this.fields.value = value;
    this.fieldChanged({ moved: true, settled });
  }

  /** The scale's ends, set by the visitor ([least, most]), or the rule's own (null). */
  setFieldEnds(ends) {
    this.fields.ends = ends && Number.isFinite(ends[0]) && Number.isFinite(ends[1]) && ends[1] > ends[0] ? [ends[0], ends[1]] : null;
    this.fieldChanged();
  }

  /** A volume's opacity for each of the run's length units (the picture's own, never an amount). */
  setFieldOpacity(value, settled = true) {
    if (!(Number.isFinite(value) && value > 0)) return;
    this.fields.opacity = value;
    for (const guest of this.fields.guests.values()) (guest.opacity = value), guest.drawings.get("volume")?.lay();
    this.stage?.invalidate?.();
    if (settled) this.onAddress?.(), this.onChrome?.();
  }

  /**
   * The power a volume's water follows its level to (VIEWER_AND_PACKAGER.md, section 20.10): a number from 0 (even, every
   * value as opaque) to 8, the visitor's, or null (the view's own, by how the field starts: the opening rule).
   */
  setFieldPower(value) {
    this.fields.power = Number.isInteger(value) && value >= 0 && value <= 8 ? value : null;
    for (const guest of this.fields.guests.values()) (guest.power = this.fields.power), guest.drawings.get("volume")?.lay();
    this.stage?.invalidate?.();
    this.onAddress?.();
    this.onChrome?.();
  }

  /**
   * How the volume is drawn (VIEWER_AND_PACKAGER.md, sections 20.10 and 20.11): "eaten" (Eaten, as recorded, from the
   * field's exchange) or anything else for water that clears; and Eaten's stretch: `stretch` "all" (the whole run so far)
   * or "last" (the last `length` seconds before the playhead), each left as it was where not given.
   */
  setFieldWay(way, { stretch, length } = {}) {
    const fields = this.fields;
    fields.way = way === "eaten" ? "eaten" : null;
    if (stretch !== undefined) fields.eatStretch = stretch === "all" ? "all" : null;
    if (length !== undefined) fields.eatLength = Number.isFinite(length) && length > 0 ? length : null;
    this.fields.prepare();
    this.show(true);
    this.stage?.invalidate?.();
    this.onAddress?.();
    this.onChrome?.();
  }

  /**
   * How a grid of cells is drawn between the cells' middles (VIEWER_AND_PACKAGER.md, section 19.11): "cells" (each cell its
   * own value, as saved), "smooth" (blended between the cells' middles, the picture's own), or null (the view's own:
   * smoothly). The number a press gives is the reader's own either way.
   */
  setFieldBetween(between) {
    this.fields.between = between === "cells" || between === "smooth" ? between : null;
    for (const guest of this.fields.guests.values()) guest.source.smooth = (this.fields.between ?? "smooth") === "smooth";
    if (this.built) this.show(true);
    this.stage?.invalidate?.();
    this.onAddress?.();
    this.onChrome?.();
  }

  /** The level of a grid read, by its factor (the visitor's), or chosen by the picture's size and the reader's budget (null). */
  setFieldFactor(factor) {
    this.fields.factor = factor;
    this.fieldChanged();
  }

  /** The member drawn of a field that lists members (its id). */
  setFieldMember(memberId) {
    this.fields.member = memberId || null;
    this.fieldChanged();
  }

  /** The body whose path the field's value is charted along, worked out by the viewer (its id), or none (null). */
  setFieldAlong(bodyId) {
    this.fields.along = bodyId || null;
    this.onAddress?.();
    this.onChrome?.();
  }

  /** In one space, whose field is drawn (a run's id). */
  setFieldOf(runId) {
    this.fields.whose = runId;
    this.fieldChanged();
  }

  // ------------------------------------------------------------ a comparison the package states (spatial_compare.js)

  /**
   * Choose one of the comparisons the package states (its id): its two arms are shown by the opening's rule, its runs
   * lined up where it gives aligned_at, and the tracks its change names charted first. Asked before the runs are read
   * (the page's address), it is taken up once they are. One the package does not state is said so on the card.
   */
  setComparison(id) {
    if (!this.opening) return void (this.failed || (this.comparing.asked = id || undefined));
    const ids = this.comparing.choose(id);
    if (ids === null) {
      this.comparing.refusal = `The package states no comparison ${JSON.stringify(id)}.`;
      return void this.onChrome?.();
    }
    this.comparing.fresh = true;
    if (ids.length) this.setArms(ids);
    else this.rest();
    this.onAddress?.();
    this.onChrome?.();
  }

  /** Show another repeat of an arm's case in that arm's place (a run's id): the lining up of the arms is kept. */
  setRepeat(k, runId) {
    if (!this.arms[k] || this.arms[k].run.id === runId) return;
    this.runsRefusal = null; // the visitor's own runs now, whatever the address asked
    this.setArms(this.arms.map((arm, n) => (n === k ? runId : arm.run.id)), { lineup: this.lining.choice?.id ?? null });
    this.onAddress?.(); // the runs shown (`runs`: spatial_link.js)
  }

  /**
   * Draw the two arms side by side ("side") or in one space ("one"), where the comparison chosen says they share their
   * coordinates (spatial_compare.js: overlayable). Colour by value is let go of in one space, where each run is told by
   * its tone. Asked before the runs are read, it is taken up once they are.
   */
  setSpace(mode) {
    const want = mode === "one" ? "one" : "side";
    if (want === this.comparing.space) return;
    this.comparing.space = want;
    if (!this.built) return;
    if (want === "one" && !this.comparing.overlayable().ok) {
      this.comparing.space = "side";
      return void this.onChrome?.();
    }
    if (want === "one" && this.colourChoice) this.setColour(null);
    this.build(this.arms.map((arm) => arm.surveyed ?? []));
    this.onAddress?.();
  }

  // ------------------------------------------------------------ the path a part has taken (spatial_path.js)

  /**
   * The picture's scale as it now should be: fitted to everything (`whole`); or, while a body model is drawn and a
   * part it draws is kept in the middle, to the model (spatial_body.js); or, where a press brought the picture to the
   * body of a path with the run's own shapes drawn (`seePath`), to what those shapes cover at one time.
   */
  scaleNow() {
    const fitted = this.bodies.scaleFor(this.whole, RADIUS);
    if (fitted !== this.whole || !this.close || !this.follow || !(this.moment > 0)) return fitted;
    return Math.max(this.whole, RADIUS / (BODY_ROOM * this.moment));
  }

  /**
   * Where each arm is centred, and the scale at which everything fits (`whole`): what the runs' shapes pass through
   * at the times looked at and, where a path is drawn and read, every one of the path's saved places, with room for
   * the shapes about it. The times looked at are a few; a path's places are all of them. Returns whether it changed.
   */
  reframe() {
    let extent = 0, changed = false;
    const centres = this.arms.map((arm) => arm.centre.slice()), reach = [];
    for (const arm of this.arms) {
      const found = arm.surveyed ?? [], places = this.paths.mode ? this.paths.trails.get(arm.run)?.trail?.places : null;
      if (!found.length) continue;
      const low = [0, 1, 2].map((n) => Math.min(...found.map((item) => item.centre[n] - item.radius))), high = [0, 1, 2].map((n) => Math.max(...found.map((item) => item.centre[n] + item.radius)));
      if (places?.n) for (let n = 0; n < 3; n += 1) (low[n] = Math.min(low[n], places.low[n] - this.moment)), (high[n] = Math.max(high[n], places.high[n] + this.moment));
      const centre = low.map((value, n) => (value + high[n]) / 2);
      let radius = Math.max(...found.map((item) => Math.hypot(item.centre[0] - centre[0], item.centre[1] - centre[1], item.centre[2] - centre[2]) + item.radius));
      if (places?.n) {
        const { xyz, ok, n } = places;
        let far = 0;
        for (let row = 0; row < n; row += 1) if (!ok || ok[row]) far = Math.max(far, Math.hypot(xyz[3 * row] - centre[0], xyz[3 * row + 1] - centre[1], xyz[3 * row + 2] - centre[2]));
        radius = Math.max(radius, far + this.moment);
      }
      arm.centre = centre;
      reach[arm.k] = { centre, radius };
      extent = Math.max(extent, radius);
    }
    // In one space, what both arms pass through together (`together`), about one centre.
    extent = this.together(this.arms.map((arm) => reach[arm.k] ?? null)) ?? extent;
    this.arms.forEach((arm, k) => arm.centre.some((value, n) => Math.abs(value - centres[k][n]) > 1e-9 * Math.max(1, reach[k]?.radius ?? extent)) && (changed = true));
    const whole = extent > 0 ? RADIUS / extent : 1;
    if (Math.abs(whole - this.whole) > 1e-12 * whole) changed = true;
    this.whole = whole;
    return changed;
  }

  /** Where the picture stands on a path: "body" where the path's part is kept in the middle at the body's scale, else "whole". */
  pathView() {
    return this.paths.mode && this.follow === this.paths.entity && this.scale > this.whole ? "body" : "whole";
  }

  /**
   * The card's two presses on a path. "whole": the whole path in the picture, nothing kept in the middle. "body": back
   * to the body, the path's part kept in the middle at the body's scale (a model's, where one is drawn; else what the
   * run's shapes cover at one time). The picture eases from the one to the other: each arm's contents are drawn
   * larger or smaller about its own middle over EASE_MS, since the arms keep their places beside one another, and the
   * scale bar gives the scale in effect at each frame. The end is the ordinary state, with nothing of the ease left.
   */
  seePath(where) {
    if (!this.built || !this.paths.mode || !["whole", "body"].includes(where)) return;
    const time = this.player.time, side = this.player.side, from = { scale: this.scale, follow: this.follow };
    if (where === "whole") (this.follow = null), (this.close = false);
    else (this.follow = this.paths.entity), (this.close = true);
    this.bodies.followed = null; // the visitor's own choice now
    const remade = this.rescale();
    // Still pictures arrive at once (the rig's `instant`), as a flight of the camera does.
    this.ease = this.active && !this.stage?.rig?.instant && (from.scale !== this.scale || from.follow !== this.follow) ? { from, elapsed: 0 } : null;
    if (!remade) this.show(true);
    this.zoomArms(time, side);
    this.onChrome?.();
  }

  /** How far the ease has come, from 0 to 1, slow at both ends. */
  eased() {
    const u = Math.min(1, this.ease.elapsed / EASE_MS);
    return u * u * (3 - 2 * u);
  }

  /** How much larger than its scale the picture is drawn just now: 1 but while it eases from one scale to another. */
  zoomNow() {
    if (!this.ease) return 1;
    const k0 = this.ease.from.scale / this.scale;
    return Math.pow(k0, 1 - this.eased());
  }

  /**
   * Each arm's group as the ease has it now: at the start it shows the picture as it was (the scale and the centre
   * before the press), at the end as it is, and between them it is that picture drawn larger or smaller about one
   * fixed point of the screen. With no ease the groups stand at their arms' own places, at their own size.
   */
  zoomArms(time = this.player.time, side = this.player.side) {
    const k = this.zoomNow(), k0 = this.ease ? this.ease.from.scale / this.scale : 1;
    for (const arm of this.arms) {
      if (!arm.scene) continue;
      const group = arm.scene.group;
      arm.scene.zoom = k;
      group.scale.setScalar(k);
      group.position.set(arm.offset, 0, 0);
      if (!this.ease) continue;
      // Where the picture was centred before the press, from where it is centred now, at the scale before the press.
      const at = this.timeOf(arm), now = this.originOf(arm, at, side), then = this.originWith(arm, at, side, this.ease.from.follow);
      const share = Math.abs(k0 - 1) > 1e-9 ? (k - 1) / (k0 - 1) : 1 - this.eased();
      group.position.set(arm.offset + (now[0] - then[0]) * this.ease.from.scale * share, (now[1] - then[1]) * this.ease.from.scale * share, (now[2] - then[2]) * this.ease.from.scale * share);
    }
    this.seen = null; // sizes on the screen follow the zoom: each arm is told at the next frame
  }

  /**
   * Draw the path of a part through its saved places: `mode` "sofar" (up to the playhead) or "whole" (all of it, the
   * part still to come fainter), of the entity named (none: the part kept in the middle if it has a path, else the
   * first that has), or no path (null). Also takes what an address says, "whole@<entity>". A path that cannot be
   * drawn is not, and the card says why. Asked before the runs are read, it is taken up once they are.
   */
  setPath(mode, entity = null) {
    const asked = typeof mode === "string" && mode.includes("@") ? parsePath(mode) : mode ? { mode, entity } : null;
    if (!this.paths.choose(asked?.mode ?? null, asked?.entity ?? null)) return;
    if (!this.paths.mode) this.close = false; // with no path there is no press that brought the picture to the body
    if (this.reframe() || !this.paths.mode) this.rescale(true);
    else this.trail();
    if (this.active) this.show(true);
    this.stage?.invalidate?.();
    this.onAddress?.();
    this.onChrome?.();
  }

  /**
   * Draw every body's trail of the kind of the part chosen (spatial_trails.js): `mode` "last" (the last stretch before the
   * playhead, as long as the exchange's stretch), "sofar" or "whole"; or none (null). Also takes what an address says,
   * "last@<entity>". Asked before the runs are read, it is taken up once they are.
   */
  setTrails(mode, entity = null) {
    const asked = typeof mode === "string" && mode.includes("@") ? parseTrails(mode) : mode ? { mode, entity } : null;
    if (!this.trails.choose(asked?.mode ?? null, asked?.entity ?? null)) return;
    if (!this.built) return;
    this.trail();
    if (this.active) this.show(true);
    this.stage?.invalidate?.();
    this.onAddress?.();
    this.onChrome?.();
  }

  /** The part chosen, by its id in its run (an entity's or a member's), or null. */
  chosenPart() {
    return this.selected ? (parseId(this.selected)?.entityId ?? null) : null;
  }

  /** Every body's trail's places are read: drawn and coloured, and the card says what they hold. */
  trailsRead() {
    if (!this.built) return;
    this.trail();
    if (this.active) this.show(true);
    this.stage?.invalidate?.();
    this.chromeSoon();
  }

  /** The page laid its cards out again: where the workbench stands at the picture's right, the picture is fitted to the room it leaves. */
  roomChanged() {
    this.workbench.roomChanged();
  }

  // ------------------------------------------------------------ what the page shows round the picture

  chrome() {
    const pkg = this.pkg, experiment = pkg?.experiment ?? {};
    // The package's own terms, as it states them: who may see it, and its licence.
    const terms = pkg?.licence ? [{ name: `The package's own files · ${pkg.visibility === "private" ? "private" : "public"}`, licence: pkg.licence }] : [];
    // "Copy link" in the card's head (spatial_card.js, linkHead): at the right end of the unlisted line where there is one,
    // else of the subjects' line, so that it is in view as the card opens and adds no height above the choices.
    const card = { heading: this.name, organism: this.subjectsWords(), organismEnd: this.unlisted ? null : this.card.linkHead(), stats: [], own: () => [this.unlistedWords(), this.card.own()].filter(Boolean), sources: terms };
    if (this.failed || !this.built) return { card, status: this.failed ? this.failed.words : this.idle ? null : this.status, stamp: experiment.status || "", quiet: true };
    return this.chromeWith(card, experiment, legendOf(this));
  }

  /**
   * On an unlisted experiment's page, what it is, first on its card: opened by its link, not part of the public site; and
   * the package's own visibility and licence as its manifest gives them. Null on any other page.
   */
  /** The subjects' line of the card's head: what the runs are of, by the manifest's labels. */
  subjectsWords() {
    return (this.pkg?.manifest?.subjects ?? []).map((subject) => subject.label).join(" · ");
  }

  unlistedWords() {
    if (!this.unlisted) return null;
    const manifest = this.pkg?.manifest;
    const terms = manifest ? ` Its manifest marks it ${typeof manifest.visibility === "string" ? manifest.visibility : "with no visibility"}, and ${typeof manifest.licence === "string" && manifest.licence.trim() ? `states the licence ${manifest.licence}` : "states no licence"}.` : "";
    // One line in view, first on the card; its whole words a press away under it (docs/HOSTING_AND_API.md, section 11), so
    // that the card's choices stand in the window (VIEWER_AND_PACKAGER.md, section 20.13).
    // "Copy link" stands at the right end of its line (spatial_card.js, linkHead), laid over the line's own room and taking
    // no height of its own.
    const details = h("details", { class: "sp-unlisted", role: "note" }, h("summary", {}, "Unlisted, opened by its link"), h("p", {}, `An unlisted experiment, opened by its link: it is not part of the public site, and nothing on the site leads to it.${terms}`));
    const link = this.card.linkHead();
    return link ? h("div", { class: "sp-unlisted-line" }, details, link) : details;
  }

  /** What the page shows round the picture once it stands: the card, the legend (with a scale, where colour carries a quantity: src/ui/legend.js) and the timeline. */
  chromeWith(card, experiment, legend) {
    return {
      card,
      stamp: experiment.status || "",
      quiet: true, // the timeline stands where the page's hint would
      legend,
      timeline: {
        player: this.player,
        stops: true,
        slack: 0,
        eventWord: "event",
        // Where an epoch of the field shown begins or ends (spatial_field.js): marks of their own, never counted as events.
        marks: this.fields.marks(),
        // Lined up at an event, the playhead keeps the first run's clock: the card and the legend give each run's offset.
        read: (time) => ({ now: `${seconds(time)}${this.player.side === "before" ? ", just before" : ""}`, of: ` of ${seconds(this.player.end - this.player.start)}${this.lining.choice ? ` · ${this.arms[0].label}'s time, the runs lined up` : ""}` }),
      },
    };
  }
}
