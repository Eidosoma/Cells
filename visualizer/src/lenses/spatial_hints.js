// A package's hints, read (revision 2.0, step 7: docs/spatial_replay_v2/PRESENTATION.md, "How the line is kept" and "How
// the view would draw it"; the reader's `pkg.hint()`): how the package asks to be first shown, applied once and marked,
// the visitor's address winning word by word. The seam the lens calls (spatial.js): `read` once the package is open and
// before any arm is shown, `arms` for the runs or the comparison the hint asks for (null: the viewer's own opening),
// `settle` once the arms are built, `pending` while it waits, `dispose`; and `ask`, the address's word for the viewer's
// own opening (`opening=viewer`) or the card's press for it.
//
// The seven rules, as the view holds them:
//   1-4 are the reader's: the document is read apart from every run (`pkg.hint()`), it only points, it is never required,
//       and a breach of its meaning drops it whole with its note. A document dropped, or one that could not be read,
//       opens the package as the viewer opens any, and the card says so with the note (`words`).
//   5   applied once, at the first build of the arms the package opens on, and never again: not after `setArms`, a
//       comparison chosen, a change of the visitor's, or the way back from another view (the lens is kept, and its
//       hint spent). The card says "Opened as the package suggests", with one press to the viewer's own opening, which
//       the address also asks for by `opening=viewer`, so that a link asks for it and a reload keeps it.
//   6   the address comes first, word by word: its `compare` and `runs`, `time` (with `side`), camera (`azimuth`, `polar`,
//       `distance`, `target`, `up`), `colour`, `field` (with the ways it is drawn), `exchange`, `trails`, `select`,
//       `charts` (also `charts=none`, the charts closed) and `centre` (also `centre=origin`, nothing kept in the middle)
//       each keep the hint's own from being applied. What the address asked is read off the lens as the page left it
//       before the package was read (each of its setters parks what it asks), and the camera's words are told by the page
//       (`ask`).
//   7   nothing is hidden: everything the hint applies is applied through the view's own setters, so every run, track,
//       chart and colour stays offered as it is, and no honest mark is touched.
// What one run shown cannot give is left out for that run and said where it would stand: the reader's own functions
// (presentation.js, openingLeft and seriesLeft; drawnLeft, exchangeLeft, trailsLeft and selectLeft for the four) are asked
// of each run actually shown, which with an address's `compare` are not the hint's.
// The four additions of 9 December 2026 (PRESENTATION.md, "Added on 9 December 2026"; the reader's `fields_drawn`,
// `exchange`, `trails_of` and `select`), each applied once in the viewer's one form, as the address and the card's
// controls give it: the field drawn in the ways its entry names (FieldChoice, as `field=<id>;drawn=<ways>`), a word no
// reader knows and a way a run cannot take falling back to the viewer's default and said where the field's line stands;
// what moved, for every body or the one named (ExchangeChoice, as `exchange=<track>;whose=<entity>`), over the viewer's
// own stretch; the trails of every body of the named one's kind (TrailsChoice, as `trails=<mode>@<entity>`), in the
// viewer's own way of drawing them (TRAIL_MODE); the named part's card open (the page's own choice of a part, `onSelect`).
// A stretch of time, a trail's length, a scale's range, an opacity, a level of detail and a slice's place are never a
// hint's. The producer's `says` stands on the card as the package's words, in quotes, never as a finding.
// The lens applies a package's hints only where its maker asks (`on`): the page does (src/ui/viewer.js); a lens made by
// other code (the Node tests of other parts of the view) opens every package as the viewer's own opening.

import { h } from "../ui/dom.js";
import { mountStyles } from "../ui/entry_views.js";
import { drawnLeft, exchangeLeft, openingLeft, selectLeft, seriesLeft, trailsLeft, viewDeclares } from "../spatial/presentation.js";
import { own } from "../spatial/contract.js";
import { sampledFrom } from "../spatial/fields.js";
import { colourChoices } from "./spatial_colour.js";
import { parseField } from "./spatial_field.js";
import { entityId } from "./spatial_ids.js";
import { partLabel } from "./spatial_path.js";
import { seconds } from "./spatial_words.js";
import { PresetCamera, presetsOf } from "./spatial_presets.js";

/** The address's word for the viewer's own opening (`opening=viewer`), as `body=shapes` is for the run's own shapes. */
export const OWN_OPENING = "viewer";
/** The address's words that state the camera (src/ui/viewer.js applies them once the package is read). */
export const CAMERA_WORDS = Object.freeze(["azimuth", "polar", "distance", "target", "up"]);
/** What of a hint each of the address's words keeps from being applied, by the hint's item. */
export const ADDRESS_WORDS = Object.freeze({ runs: ["compare", "runs"], time: ["time", "side"], preset: CAMERA_WORDS, colour: ["colour"], field: ["field"], exchange: ["exchange"], trails: ["trails"], select: ["select"], charts: ["charts"], centre: ["centre"] });
/**
 * How a hint's trails are drawn (`trails_of`): the viewer's own way, never the hint's (a trail's length is not a hint's):
 * the last stretch before the playhead, as long as the exchange's stretch (a quarter of the run unless the visitor sets it).
 */
export const TRAIL_MODE = "last";
/** A way of drawing a field, in the card's words. */
const WAY_WORDS = Object.freeze({ slice: "a slice", level: "a level surface", volume: "a volume" });
/** The page's width at and under which it lays its cards out for a phone, and the bench lies over the picture (spatial_workbench.js, room). */
const NARROW = 760;
const NOUNS = { runs: "the runs", time: "the time", preset: "the camera", centre: "the part kept in the middle", colour: "the colour", field: "the field", exchange: "what moved", trails: "the trails", select: "the part chosen", charts: "the charts" };

/**
 * The charts a hint opens, in the viewer's one form (src/charts/request.js), in the document's order: those it opens
 * (`opened`: the first 8, of at most 8 series each), each with its id, its label, its kind where the table knows it
 * (else none: the viewer's default, which the card says) and its series as named. Never a scale, never a stretch of
 * time: those are the address's and the visitor's (answer 22, items 5 and 6).
 */
export function chartForms(charts) {
  return charts.filter((chart) => chart.opened).map((chart) => ({ chart_id: chart.chart_id, label: chart.label, kind: chart.known ? chart.kind : null, series: chart.series.map((one) => ({ track_id: one.track_id, entity_id: one.entity_id, member_id: one.member_id, worked: one.worked })) }));
}

const listWords = (items) => (items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`);

export class HintChoice {
  /** `view` is the lens; `on` whether its maker asks for the package's hints; `root` and `document`, where its styles go. */
  constructor(view, { on = false, root = null, document = globalThis.document } = {}) {
    this.view = view;
    this.on = on;
    this.found = null; // pkg.hint(), once read
    this.declined = null; // "address" (opening=viewer) or "press" (the card's): the viewer's own opening was asked for
    this.unknown = null; // a word of the address's `opening` this viewer does not read
    this.cameraAsked = false; // the address states the camera (CAMERA_WORDS)
    this.selectAsked = false; // the address chooses a part (`select`): the page chooses it once the runs are read
    this.asked = null; // what the address asked of the view before the hint was read: { compare, time, colour, field, charts, camera }
    this.spent = false; // the hint's one chance: the first build of the arms the package opens on
    this.part = null; // the part the hint chose (its card open), by its page id: it writes no address by itself
    this.applied = null; // what was applied: { runs, time, preset, centre, colour, field, exchange, trails, select, charts } (each its words, or null)
    this.kept = []; // the hint's items the address kept from being applied (ADDRESS_WORDS' keys)
    this.left = []; // what a run shown cannot give: [{ run, says }] (run: its label, or null for the opening as a whole)
    this.listed = []; // what of the charts and the fields is listed and not opened, in words
    this.camera = new PresetCamera(view, () => (this.found?.status === "read" ? this.found.presets : []));
    if (on) mountStyles("spatial-hints", { shadow: HINT_STYLES }, { root, document });
  }

  /** Whether a hint read is there to apply: its maker asks, the reader read it, and the viewer's own opening is not asked for. */
  applies() {
    return Boolean(this.on && this.found?.status === "read" && !this.declined);
  }

  /**
   * The address's word for the opening (`opening`: OWN_OPENING asks for the viewer's own), and whether it states the
   * camera; or the card's press for the viewer's own opening, once the runs are shown. Returns whether it changed anything.
   */
  ask(word, { camera = false, select = false } = {}) {
    if (camera) this.cameraAsked = true;
    if (select) this.selectAsked = true;
    if (!this.on || word === null || word === undefined || word === "") return false;
    if (word !== OWN_OPENING) {
      this.unknown = String(word);
      return false;
    }
    if (this.view.built) return this.ownOpening();
    this.declined = "address";
    return true;
  }

  /** Read the package's hint, once, after the manifest and before any arm is shown; and what the address asked meanwhile. */
  async read() {
    if (!this.on) return;
    const view = this.view, bench = view.workbench;
    this.found = await view.pkg.hint();
    this.asked = { compare: view.comparing.asked !== undefined || Boolean(view.runsAsked), time: Boolean(view.wanted), colour: view.colourChoice !== null, field: Boolean(view.fields.wanted), exchange: Boolean(view.exchanges.wanted), trails: Boolean(view.trails.wanted), select: this.selectAsked || Boolean(view.selected), charts: Boolean(bench.open || bench.charts.length || bench.problems.length || bench.shut), camera: this.cameraAsked, centre: view.centreAsked !== undefined };
  }

  /**
   * The arms the hint asks to open on, where it names runs or a comparison and the address names no comparison: the run
   * ids to show (none where no arm is a run), with the comparison chosen as the view chooses one; null for the viewer's own.
   */
  arms() {
    const view = this.view;
    if (!this.applies() || view.comparing.asked !== undefined || view.runsAsked) return null;
    const opening = this.found.opening, document = view.pkg.presentation.document, named = own(document, "opening") ? document.opening : {};
    if (opening.comparison_id !== null) return view.comparing.choose(opening.comparison_id);
    if (!own(named, "run_ids")) return null;
    view.comparing.id = null; // runs the hint names are no comparison of the package's
    return opening.arms.map((arm) => arm.run_id).filter((id) => id !== null);
  }

  /** The view's record of its opening where the hint chose the arms (as the reader's `opening`, with no comparison of its first). */
  opening() {
    const opening = this.found.opening;
    return { comparison: null, arms: opening.arms.map((arm) => ({ ...arm })), run_id: opening.run_id, unread: false, hinted: true };
  }

  /** The hint's one chance is spent without arms to settle (the opening shows no run). */
  spend() {
    this.spent = true;
    this.noRun = this.applies();
  }

  /** What the address asked, word by word, with what the lens holds as the arms are built (a time kept from a visit elsewhere). */
  given() {
    const view = this.view, asked = this.asked ?? {};
    return { runs: Boolean(asked.compare), time: Boolean(asked.time || view.wanted), preset: Boolean(asked.camera || this.cameraAsked), colour: Boolean(asked.colour || view.colourChoice !== null), field: Boolean(asked.field || view.fields.id || view.fields.refusal), exchange: Boolean(asked.exchange || view.exchanges.id || view.exchanges.refusal), trails: Boolean(asked.trails || view.trails.mode || view.trails.refusal), select: Boolean(asked.select || this.selectAsked || view.selected), charts: Boolean(asked.charts || view.workbench.open || view.workbench.charts.length || view.workbench.shut), centre: Boolean(asked.centre || view.centreAsked !== undefined) };
  }

  /** Whether the hint asks for charts that an address saying nothing of the charts would open: read, not let go, and naming one it opens. */
  asksCharts() {
    return this.applies() && this.found.charts.some((chart) => chart.opened);
  }

  /** Whether the hint asks for a part kept in the middle that an address saying nothing of it would keep there. */
  asksCentre() {
    return this.applies() && this.found.opening.centre_on !== null;
  }

  /**
   * Once the arms are built (spatial.js, build, after the body, the path, the field, the exchange and the trails asked for
   * meanwhile are taken up): what the hint asks of these arms, applied once, item by item, each where the address said
   * nothing of it, through the view's own choices. The time and the colour are taken up by the lines of `build` that
   * follow; the field and the charts are set here; the camera is placed at the first frame drawn (spatial_presets.js).
   */
  settle() {
    if (this.spent) return;
    this.spent = true;
    if (!this.applies()) return;
    const view = this.view, hint = this.found, opening = hint.opening, arms = view.arms, document = view.pkg.presentation.document, given = this.given();
    const applied = { runs: null, time: null, preset: null, centre: null, colour: null, field: null, exchange: null, trails: null, select: null, charts: null }, kept = [], left = [], listed = [];
    const say = (arm, says) => left.push({ run: arm ? arm.label : null, says });
    // What each run shown cannot give of the opening, in the reader's words, for the runs actually shown.
    for (const arm of arms) for (const says of openingLeft(document, arm.run.view)) say(arm, says);
    // The runs or the comparison.
    const named = own(document, "opening") ? document.opening : {};
    if (given.runs && (opening.comparison_id !== null || own(named, "run_ids"))) kept.push("runs");
    else if (opening.comparison_id !== null) applied.runs = `the comparison “${view.comparing.shown()?.comparison.label ?? opening.comparison_id}”`;
    else if (own(named, "run_ids")) {
      const refused = opening.arms.filter((arm) => arm.refused).map((arm) => `${arm.case_id}, a pick a check refused, which is no run`);
      applied.runs = `${arms.length > 1 ? "the runs" : "the run"} ${listWords(arms.map((arm) => `“${arm.label}”`))}${refused.length ? `, beside ${listWords(refused)}` : ""}`;
    }
    // The time and its side: held against one run (the reader's), and applied only where that run is the first shown.
    if (opening.time_s !== null) {
      const at = `${seconds(opening.time_s)}${opening.side === "before" ? ", just before" : ""}`;
      if (given.time) kept.push("time");
      else if (arms[0]?.run.id !== opening.run_id) say(null, `its time, ${at}, is held against the run “${opening.run_id}”, which is not the first run shown: the runs open at their start`);
      else {
        view.seek(opening.time_s, opening.side); // taken up by build, as an address's time is
        applied.time = `at ${at}`;
      }
    }
    // The camera's preset: chosen now, placed at the first frame drawn.
    if (opening.camera_preset_id !== null) {
      const choice = presetsOf(arms, hint.presets).find((item) => item.preset.preset_id === opening.camera_preset_id) ?? null;
      if (given.preset) kept.push("preset");
      else if (choice && this.camera.choose(choice.id, { fly: false, choice })) applied.preset = `the camera from “${choice.preset.label}”`;
    }
    // What is kept in the middle: where a run shown declares it and it has a place of its own (a frame, or a member's place).
    if (opening.centre_on !== null) {
      const id = opening.centre_on, arm = arms.find((one) => viewDeclares(one.run.view, id));
      const entity = arm?.run.entities.get(id);
      if (given.centre) kept.push("centre");
      else if (arm && entity && !entity.frame_id) say(arm, `${entity.label ?? id} has no frame of its own to keep in the middle`);
      else if (arm) {
        view.follow = id;
        view.bodies.followed = null; // the package's choice, not a model's
        applied.centre = `“${partLabel(arm.run, id)}” kept in the middle`;
      }
    }
    // What colours the picture: a quantity, taken up by build as an address's colour is; a field is shown below.
    const colour = opening.colour_by ?? {}, track = own(colour, "track_id") ? arms.map((arm) => arm.run.tracks.get(colour.track_id)).find(Boolean) : null;
    if (own(colour, "track_id")) {
      const choice = colourChoices(arms.map((arm) => arm.run)).find((item) => item.id === colour.track_id);
      if (given.colour) kept.push("colour");
      else if (track && !choice?.offered) say(null, `“${track.label}” cannot colour the picture here${choice?.why ? `: ${choice.why}` : ""}`);
      else if (track) {
        view.colourChoice = colour.track_id;
        if (own(colour, "member_id")) view.memberChoice.set(colour.track_id, colour.member_id);
        applied.colour = `coloured by “${track.label}”${own(colour, "member_id") ? ` (“${track.members?.find((item) => item.member_id === colour.member_id)?.label ?? colour.member_id}”)` : ""}`;
      }
    }
    // The fields shown: the view shows one at a time, the first a run shown gives (the colour's first); the rest are offered.
    const fieldIds = [...(own(colour, "field_id") ? [colour.field_id] : []), ...opening.fields.filter((id) => id !== colour.field_id)];
    if (fieldIds.length) {
      const offered = view.fields.offered(), first = fieldIds.find((id) => offered.some((item) => item.id === id)) ?? null;
      const asked = given.colour && view.colourChoice ? arms.map((arm) => arm.run.tracks.get(view.colourChoice)).find(Boolean) : null;
      if (given.field) kept.push("field");
      else if (first && asked && sampledFrom(asked) !== first) say(null, `the field “${offered.find((item) => item.id === first).label}” is not shown: the address's colour, “${asked.label}”, is not sampled from it, and the picture has one scale`);
      else if (first) {
        // In the ways its entry names (the reader's `drawn`: the ways it knows, or null for the viewer's default), as the
        // address names them (`drawn=`): a way no run shown can take falls back as the address's would (FieldChoice.choose).
        const entry = (opening.fields_drawn ?? []).find((item) => item.field_id === first) ?? null, label = offered.find((item) => item.id === first).label;
        view.fields.choose(parseField(entry?.drawn ? `${first};drawn=${entry.drawn.join("+")}` : first), true);
        if (view.fields.id === first) {
          applied.field = `the field “${label}” shown${entry?.drawn ? ` as ${listWords([...view.fields.drawn].map((way) => WAY_WORDS[way] ?? way))}` : ""}`;
          // What of its ways falls back to the viewer's default, said where the field's line stands, in the reader's words:
          // a word no reader knows (`said`), and a way a run shown cannot take (drawnLeft, asked of the runs shown) where the
          // view's choice left it out for every arm; where the choice keeps it for another arm, that arm's own field line
          // says its fallback (FieldChoice.fallbackOf), and the note is not said twice.
          const notes = entry ? [...entry.said, ...arms.flatMap((arm) => { const found = drawnLeft(entry, arm.run.view); return found && !view.fields.fallbackOf(arm) ? [`Left out for “${arm.label}”: ${found.says}.`] : []; })] : [];
          view.fields.hinted = notes.length ? { id: first, notes } : null;
          for (const said of entry?.said ?? []) listed.push(`The package's field “${label}”: ${said}`);
        }
        for (const id of fieldIds.filter((one) => one !== first && offered.some((item) => item.id === one))) listed.push(`The package also names the field “${offered.find((item) => item.id === id).label}”: the view shows one field at a time, and it is offered under “Field”.`);
      } else if (!offered.length && fieldIds.some((id) => arms.some((arm) => arm.run.fields?.has(id)))) say(null, "the runs shown record no shape, and the view draws no field over their traces");
    }
    // A field shown (the hint's or the address's) gives the picture its one scale: a quantity not sampled from it does not
    // colour the bodies, as a visitor's field lets such a colour go.
    if (applied.colour && view.fields.id && !view.fields.shares(track)) {
      view.colourChoice = null;
      view.memberChoice.delete(colour.track_id);
      applied.colour = null;
      say(null, `“${track.label}” does not colour the bodies: a field is shown, and the picture has its one scale, which only a quantity sampled from that field shares`);
    }
    // What moved between the bodies and a field (the reader's `exchange`): applied where a run shown records it as an exchange
    // of what it names, over the viewer's own stretch; what a run shown cannot give is left out for it (no marks of a track
    // it does not record as an exchange) and said where the exchange's line stands.
    if (opening.exchange) {
      const asked = opening.exchange, notes = [];
      for (const arm of arms) {
        const says = exchangeLeft(asked, arm.run.view);
        if (says) notes.push(`Left out for “${arm.label}”: ${says}.`);
      }
      const takes = arms.some((arm) => exchangeLeft(asked, arm.run.view) === null) && view.exchanges.offered().some((item) => item.id === asked.track_id);
      if (given.exchange) kept.push("exchange");
      else if (takes) {
        view.exchanges.choose({ id: asked.track_id, whose: asked.entity_id }, true);
        if (view.exchanges.id === asked.track_id) {
          const home = arms.find((arm) => view.exchanges.trackOf(arm)), track = home ? view.exchanges.trackOf(home) : null;
          applied.exchange = `what moved, “${track?.label ?? asked.track_id}”, ${asked.entity_id ? `of “${partLabel(home.run, asked.entity_id)}”` : "of every body"}`;
          view.exchanges.hinted = notes.length ? { id: asked.track_id, notes } : null;
        }
      }
    }
    // Every body's trail of the named one's kind (the reader's `trails_of`), its own standing out, in the viewer's own way
    // (TRAIL_MODE): where a run shown declares it with a place in the world; else left out for that run, and said there.
    if (opening.trails_of) {
      const asked = opening.trails_of.entity_id, notes = [];
      for (const arm of arms) {
        const says = trailsLeft(asked, arm.run.view);
        if (says) notes.push(`Left out for “${arm.label}”: ${says}.`);
      }
      if (given.trails) kept.push("trails");
      else if (arms.some((arm) => trailsLeft(asked, arm.run.view) === null)) {
        view.trails.choose(TRAIL_MODE, asked, true);
        if (view.trails.mode && view.trails.entity === asked) {
          const home = arms.find((arm) => trailsLeft(asked, arm.run.view) === null);
          applied.trails = `the trails of every body of the kind of “${partLabel(home.run, asked)}”`;
          view.trails.hinted = notes.length ? { entity: asked, notes } : null;
        }
      }
    }
    // The part whose card is open (the reader's `select`): in the first run shown that declares it, chosen as the page
    // chooses any part (`onSelect`; a lens with no page chooses it itself), never one the run does not have.
    if (opening.select) {
      const asked = opening.select.entity_id, arm = arms.find((one) => selectLeft(asked, one.run.view) === null && view.has(entityId(one.run.id, asked)));
      if (given.select) kept.push("select");
      else if (arm) {
        const id = entityId(arm.run.id, asked);
        this.part = id; // before it is chosen: the time it is chosen at writes no address (spatial.js, onTime)
        if (view.onSelect) view.onSelect(id);
        else view.setSelection(id);
        if (view.selected === id) applied.select = `the card of “${partLabel(arm.run, asked)}” open`;
        else this.part = null;
      }
    }
    // The charts: those it opens, on the workbench in their order; those past the limits, or of a kind the table has not, listed.
    if (hint.charts.length) {
      const bench = view.workbench, forms = chartForms(hint.charts);
      if (given.charts) kept.push("charts");
      else if (forms.length) {
        const read = bench.setCharts(forms, "hint");
        // On a phone's window the bench would lie over the picture and the card the hint has just set: there its charts
        // wait on the bench, a press away (the card's door says how many), as the visitor opens them.
        const narrow = (bench.frame()?.offsetWidth ?? Infinity) <= NARROW;
        if (narrow) bench.open = false;
        applied.charts = read.charts.length ? `${read.charts.length === 1 ? "one chart" : `${read.charts.length} charts`} on the workbench${narrow ? ", a press away on a phone's window" : ""}` : null;
        if (!applied.charts) for (const words of read.breaches) listed.push(words); // never so: the reader held each chart to the one form
      }
      for (const chart of hint.charts) for (const said of chart.said) listed.push(`The package's chart “${chart.label ?? chart.chart_id}”: ${said}`);
      if (applied.charts) for (const chart of hint.charts.filter((one) => one.opened)) for (const arm of arms) for (const series of chart.series) {
        const words = seriesLeft(series, arm.run.view, chart.known ? chart.kind : null);
        if (words) say(arm, `the chart “${chart.label ?? chart.chart_id}”: ${words}`);
      }
    }
    this.applied = applied;
    this.kept = kept;
    this.left = left;
    this.listed = listed;
  }

  /**
   * The viewer's own opening, at the card's press, once the runs are shown: the runs it opens any package on, from their
   * start, the opening view, nothing kept in the middle or colouring the picture, no field, no exchange, no trails, no part
   * chosen, and the card's one chart. The address carries the choice (`opening=viewer`). Returns true.
   */
  ownOpening() {
    const view = this.view, pkg = view.pkg;
    this.declined = "press";
    this.spent = true;
    // The part chosen let go first: while one is chosen the address carries the playhead's time with it (spatial.js, address).
    if (view.selected) (view.onSelect ?? ((none) => view.setSelection(none)))(null);
    this.camera.leave(null);
    view.opening = pkg.opening;
    view.workbench.setCharts([]);
    view.colourRefusal = null;
    if (view.colourChoice) view.setColour(null);
    if (view.fields.id) view.setField(null);
    if (view.exchanges.id) view.setExchange(null);
    if (view.trails.mode) view.setTrails(null);
    const ids = view.comparing.settle(); // the package's own opening: its first comparison's arms, or its first runs
    const same = ids.length === view.arms.length && ids.every((id, k) => view.arms[k].run.id === id);
    view.follow = null;
    view.bodies.followed = null;
    view.close = false;
    if (!ids.length) view.rest();
    else if (!same) {
      view.comparing.fresh = true; // its comparison's changed tracks charted first and its runs lined up, as it opens
      view.setArms(ids);
      view.seek(view.player.start, "at"); // taken up once the new arms are built
    } else {
      view.setFollow(null);
      view.seek(view.player.start, "at");
      if (view.active && view.stage) view.fit();
    }
    view.onAddress?.();
    view.onChrome?.();
    return true;
  }

  /** What the address carries of the opening: the word for the viewer's own, where it was asked for of a package with hints; else none. */
  address() {
    return this.on && this.declined && this.found?.status !== "none" ? OWN_OPENING : null;
  }

  /** Whether something the hint asked for is still on its way: the camera's place, before the first frame drawn. */
  get pending() {
    return this.camera.pending;
  }

  /**
   * The card's words (plain, for the card and for tests): { status, head, says, kept, left, listed, note, problems,
   * own, unknown }, or null where the package names no document (or the lens's maker asks for none).
   */
  words() {
    const found = this.found, view = this.view;
    if (!this.on || !found || found.status === "none") return null;
    const unknown = this.unknown ? `The address's opening=${this.unknown} is no word this viewer reads (it reads opening=${OWN_OPENING}, the viewer's own opening).` : null;
    const plain = { status: found.status, head: null, says: null, kept: null, left: [], listed: [], note: null, problems: [], own: false, unknown };
    if (found.status === "unread") {
      const problems = (view.pkg?.problems ?? []).filter((item) => item.file === found.file || String(item.field ?? "").startsWith("presentation")).map((item) => ({ code: item.code, says: item.says }));
      return { ...plain, head: `The package names a document of how it is first shown${found.file ? ` (${found.file})` : ""}, which could not be read: it opens as the viewer opens any package.`, problems };
    }
    if (found.status === "dropped") return { ...plain, head: `The package's document of how it is first shown (${found.file}) was dropped whole, for what is wrong in it: it opens as the viewer opens any package.`, note: { code: found.note.code, says: found.note.says } };
    const says = found.says ? `“${found.says}”` : null;
    if (this.declined === "address") return { ...plain, head: `The package suggests how it is first shown. The address asks for the viewer's own opening (opening=${OWN_OPENING}): it opens as the viewer opens any package.`, says };
    if (this.declined === "press") return { ...plain, head: "Opened as the viewer opens any package, as asked: the package's suggestion is not applied again.", says };
    const applied = this.applied ? Object.values(this.applied).filter(Boolean) : [];
    if (this.noRun) return { ...plain, head: "The package suggests an opening in which no arm is a run: it opens on no run, and the runs are chosen on the card.", says };
    const head = !this.applied ? null : applied.length ? `Opened as the package suggests: ${listWords(applied)}.` : "The package suggests how it is first shown, and nothing of it could be applied to the runs shown.";
    const kept = this.kept.length ? `The address chose ${listWords(this.kept.map((key) => NOUNS[key]))} itself: the package's ${this.kept.length > 1 ? "are" : "is"} not applied.` : null;
    const byRun = new Map();
    for (const item of this.left) byRun.set(item.run, [...(byRun.get(item.run) ?? []), item.says]);
    const left = [...byRun].map(([run, all]) => (run ? `Left out for “${run}”: ${all.join("; ")}.` : `Not applied: ${all.join("; ")}.`));
    return { ...plain, head, says, kept, left, listed: [...this.listed], own: Boolean(this.applied) };
  }

  /**
   * The card's section: what the hint did and why, the producer's words as the package's, the press, and the camera's
   * presets. With `camera` false the presets and the camera's line are left to the card, which offers them among the
   * visitor's choices ("Look from", spatial_card.js) and says the camera's line in view under them.
   */
  section({ camera = true } = {}) {
    const words = this.words();
    if (!words) return null;
    const view = this.view, offered = camera && words.status === "read" ? this.camera.offered() : [];
    const line = (cls, text) => (text ? h("p", { class: cls, role: "status" }, text) : null);
    const presetWords = camera ? this.camera.words() : null;
    return h(
      "section",
      { class: "sp-hints", "aria-label": "How the package is first shown", dataset: { status: words.status, declined: this.declined ?? "" } },
      line(`sp-standing sp-hint-head${words.status === "read" ? "" : " sp-hint-not"}`, words.head),
      words.says ? h("p", { class: "sp-hint-says" }, h("span", { class: "sp-hint-whose" }, "The package's own words on its opening: "), h("q", {}, words.says.slice(1, -1))) : null,
      line("sp-standing sp-hint-kept", words.kept),
      ...words.left.map((text) => line("sp-standing sp-hint-left", text)),
      ...words.listed.map((text) => line("sp-standing sp-hint-listed", text)),
      words.note ? h("p", { class: "sp-refused sp-hint-note", role: "status" }, h("code", {}, words.note.code), ` ${words.note.says}`) : null,
      words.problems.length ? h("ul", { class: "sp-problems sp-hint-problems" }, ...words.problems.slice(0, 6).map((item) => h("li", {}, h("code", {}, item.code), ` ${item.says}`))) : null,
      line("sp-refused sp-hint-unknown", words.unknown),
      words.own ? h("button", { type: "button", class: "pill-button sp-hint-own", title: "The runs the viewer opens any package on, from their start, as the viewer's own opening shows them", onclick: () => view.setOpening(OWN_OPENING) }, "The viewer's own opening") : null,
      offered.length
        ? h(
            "div",
            { class: "sp-hint-presets", role: "group", "aria-label": "Look from" },
            h("span", { class: "sp-hint-presets-head" }, "Look from"),
            ...offered.map((item) => h("button", { type: "button", class: "pill-button sp-hint-preset", dataset: { preset: item.id }, "aria-pressed": String(this.camera.chosen?.id === item.id), onclick: () => this.choosePreset(item.id) }, item.label))
          )
        : null,
      offered.length ? line("sp-standing sp-hint-camera", presetWords) : null
    );
  }

  /**
   * The card's press on a preset: the camera flies there (at once with reduced motion). A preset given in the world's
   * frame shows the place it was made to show: a part kept in the middle is let go first (else the preset would become a
   * way and a distance about that part, and "the whole chamber" show half of it), and the card says so
   * (VIEWER_AND_PACKAGER.md, section 19.11). One given in a frame of its own keeps the part, as it moves with it.
   */
  choosePreset(id) {
    if (this.camera.chosen?.id === id) return;
    const item = this.camera.offered().find((one) => one.id === id), release = Boolean(item && item.preset.frame_id === "world" && this.view.follow);
    if (release) this.view.setFollow(null);
    this.camera.choose(id, { fly: true });
    if (release && !this.view.follow) this.camera.released = true;
    this.view.onChrome?.();
  }

  dispose() {
    this.camera.dispose();
  }
}

export const HINT_STYLES = `
.sp-hints{display:grid;gap:5px;border-left:2px solid var(--accent);padding-left:7px}
.sp-hint-head{color:var(--fg)}
.sp-hint-not{border:0;padding:0}
.sp-hint-says{margin:0;font-size:12px;line-height:1.4;overflow-wrap:anywhere}
.sp-hint-whose{color:var(--muted)}
.sp-hint-says q{font-style:italic}
.sp-hint-own,.sp-hint-preset{font-size:12px;padding:3px 10px;justify-self:start}
.sp-hint-presets{display:flex;flex-wrap:wrap;gap:5px;align-items:center}
.sp-hint-presets-head{color:var(--muted);font-size:11px}
.sp-hint-preset[aria-pressed="true"]{background:color-mix(in srgb,var(--fg) 12%,transparent)}
.sp-hint-left,.sp-hint-listed,.sp-hint-kept,.sp-hint-camera{overflow-wrap:anywhere}
`;
