// How the spatial replay's view shows a comparison a package states (docs/spatial_replay_v2/COMPARISONS.md, "How the
// view would draw it" and "What the view must never draw"; revision 2.0, step 2, on the lane's branch).
//
//   ComparisonChoice  the comparison chosen and what follows from it, held by the lens (`view.comparing`) and read by
//                     the card and the legend: the arms by the opening's one rule (src/spatial/comparisons.js), the
//                     repeat shown in space of each arm's case, whether the arms are drawn in one space, the runs each
//                     chart reads (every repeat, in its case's tone, at most LIMITS.charted), the difference worked out
//                     of two tracks that correspond, a sweep's chart, the change's events marked on the timeline, and
//                     the address's words (`compare=`, `space=`)
//   Shown             what each kind adds, one class for each kind in KINDS by its word: ControlShown (what was
//                     changed, its parameter's two values, its events and tracks), SweepShown (a quantity against the
//                     parameter at the playhead), ModelsShown (each run's model in its own view's words, `same`,
//                     `pairs`). A later kind is one class and one line of KINDS
//   section(card)     the card's section of a comparison, made anew at each build of the card
//   SweepChart        the sweep's chart on the card: made once for a choice, its marks placed at each move of the
//                     playhead with no element made (src/charts/compare.js: sweepPlace)
//
// The colour rule is the card's: the first arm's tone and the second arm's (--sp-arm-0, --sp-arm-1), each the tone of
// that arm's case wherever it is drawn: its column of values, its lines on a chart (every repeat), its marks on a sweep
// and, in one space, its shapes. Nothing here claims what the package does not say: the comparison's words are the
// package's, quoted; what the viewer works out is said to be the viewer's; a refused pick is named with its reason and
// never drawn as a run; a mean, a band or a spread of repeats is never worked out.

import { h, svg } from "../ui/dom.js";
import { NAMES } from "../spatial/contract.js";
import { casesOf, comparisonsOf, modelWordsOf, pairedTrack, parameterOf, valueOf } from "../spatial/comparisons.js";
import { LIMITS, differenceOf, differenceScene, sampleNow, sweepModel, sweepPlace } from "../charts/compare.js";
import { THEMES, elementOf, group } from "../charts/scene.js";
import { extentOf } from "../spatial/series.js";
import { domOf } from "./spatial_chart.js";
import { charts, number, seconds } from "./spatial_words.js";

/**
 * The contract's known SI units of length (the name table's `length_units`), each as the power of ten of a metre it is:
 * lengths are brought to one unit between these only, by a power of ten, so that a thousand is exactly a thousand.
 */
export const LENGTH_POWERS = Object.freeze(Object.fromEntries(NAMES.length_units.filter((unit) => Object.hasOwn({ m: 0, mm: -3, um: -6, nm: -9 }, unit)).map((unit) => [unit, { m: 0, mm: -3, um: -6, nm: -9 }[unit]])));

/** How many of `to` one `from` is, between known SI units of length; null where either is not one (an overlay then falls back to side by side). */
export function lengthFactor(from, to) {
  return Object.hasOwn(LENGTH_POWERS, from) && Object.hasOwn(LENGTH_POWERS, to) ? 10 ** (LENGTH_POWERS[from] - LENGTH_POWERS[to]) : null;
}

/** The words of a kind, as the card names it after a comparison's label. */
const KIND_WORDS = Object.freeze({ control: "a control", sweep: "a sweep" });
const COUNT_WORDS = Object.freeze(["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]);
/**
 * A comparison's kind in words. Of models, how many the package states for it: two are shown at a time, whichever the
 * card's two choices of runs name, so a comparison of three says three (14 December 2026: it said "two models" of
 * three).
 */
export function kindWords(comparison) {
  if (comparison?.kind !== "models") return KIND_WORDS[comparison?.kind] ?? String(comparison?.kind);
  const count = Array.isArray(comparison.cases) ? new Set(comparison.cases).size : 2;
  return `${count > 2 ? (COUNT_WORDS[count] ?? String(count)) : "two"} models`;
}
const quoted = (words) => `“${String(words).replace(/\s+$/, "")}”`;
/** A parameter's value in words: a number as the view writes numbers, words as they are, true or false. */
const valueWords = (value) => (typeof value === "number" ? number(value) : typeof value === "boolean" ? String(value) : String(value));
const unitWords = (unit) => (unit && unit !== NAMES.no_unit ? ` ${unit}` : "");

// ------------------------------------------------------------ what each kind adds

/** What every kind shares: the comparison's own words, and its two arms. */
class Shown {
  static kind = "";

  constructor(choice, item) {
    this.choice = choice;
    this.comparison = item.comparison;
    this.arms = item.arms;
  }

  get id() {
    return this.comparison.comparison_id;
  }

  /** Its name on the card's list: its label, the package's words, with its kind. */
  heading() {
    return `${this.comparison.label} · ${kindWords(this.comparison)}`;
  }

  /** Each arm in words: its run, or a refused pick with its reason, never as an empty run. */
  armWords() {
    return this.arms.map((arm) => this.choice.caseWords(arm.case_id));
  }

  /** The kind's own lines for the card: [{ cls, text }]. */
  lines() {
    return [];
  }

  /** The track charted first, or null: the card's chart is then the view's own first. */
  first() {
    return null;
  }

  /** Which arm is worked out less which, for a difference: [less, from] in the arms' order, or null where the kind works none out. */
  differenced() {
    return null;
  }
}

/** One case is the control of the others: what was changed, in the package's words, with its parameter, events and tracks. */
class ControlShown extends Shown {
  static kind = "control";

  /** The changes of the arm that is not the control (the second): those the package states of its case. */
  changes() {
    const changed = this.arms[1]?.case_id;
    return (Array.isArray(this.comparison.changes) ? this.comparison.changes : []).filter((change) => change?.case_id === changed);
  }

  lines() {
    const choice = this.choice, control = this.comparison.control, out = [];
    out.push({ cls: "sp-compare-arms", text: `The control: ${choice.caseWords(control)}. Beside it: ${choice.caseWords(this.arms[1].case_id)}.` });
    for (const change of this.changes()) {
      out.push({ cls: "sp-change-says", text: `What was changed in ${choice.caseName(change.case_id)}, in the package's words: ${quoted(change.says)}` });
      if (typeof change.parameter_id === "string") {
        const declared = parameterOf(choice.pkg.manifest, change.parameter_id), cases = choice.cases();
        const here = valueOf(cases, change.case_id, change.parameter_id), there = valueOf(cases, control, change.parameter_id);
        out.push({ cls: "sp-change-parameter", text: `${declared?.label ?? change.parameter_id}: ${here.has ? valueWords(here.value) : "not given"}${unitWords(declared?.unit)} here, ${there.has ? valueWords(there.value) : "not given"}${unitWords(declared?.unit)} in the control${declared?.unit === NAMES.no_unit ? " (no unit)" : ""}.` });
      }
      const events = choice.changeEvents(change);
      if (events.length) out.push({ cls: "sp-change-events", text: `Its ${events.length === 1 ? "event" : "events"}, marked on the timeline: ${events.map((event) => `${event.label || event.kind} at ${seconds(event.time)}`).join("; ")}, of ${choice.caseName(change.case_id)}'s run.` });
      const tracks = choice.changeTracks(change);
      if (tracks.length) out.push({ cls: "sp-change-tracks", text: `What holds it, charted first: ${tracks.map((track) => track.label).join(", ")}.` });
    }
    out.push({ cls: "sp-compare-claims", text: "What was changed is the package's statement: the view repeats it, and concludes nothing from it." });
    return out;
  }

  first() {
    for (const change of this.changes()) for (const track of this.choice.changeTracks(change)) if (charts(track)) return track.id;
    return null;
  }

  differenced() {
    return [0, 1]; // the later case less the control, which is the first arm
  }
}

/** Each case is a point of one or two parameters: a quantity is charted against them at the playhead (SweepChart). */
class SweepShown extends Shown {
  static kind = "sweep";

  lines() {
    const ids = Array.isArray(this.comparison.parameter_ids) ? this.comparison.parameter_ids : [];
    const named = ids.map((id) => parameterOf(this.choice.pkg.manifest, id)).map((item, k) => (item ? `${item.label}${unitWords(item.unit) ? ` (${item.unit})` : ""}` : ids[k]));
    const points = (this.comparison.cases ?? []).map((caseId) => `${this.choice.caseName(caseId)} at ${ids.map((id) => {
      const found = valueOf(this.choice.cases(), caseId, id);
      return found.has ? valueWords(found.value) : "?";
    }).join(", ")}${this.choice.cases().get(caseId)?.runs.length ? "" : " (refused)"}`);
    return [{ cls: "sp-compare-arms", text: `Over ${named.join(" and ")}: ${points.join("; ")}. In space, its first two points: ${this.armWords().join(", and ")}.` }];
  }
}

/** Two models of one thing: each run's model named from its own view, what they were given alike, and what is charted against what. */
class ModelsShown extends Shown {
  static kind = "models";

  lines() {
    const choice = this.choice, out = [];
    for (const arm of this.arms) {
      const run = arm.run_id ? choice.view.runs.find((item) => item.id === arm.run_id) : null;
      const words = run ? modelWordsOf(run.view) : [];
      out.push({ cls: "sp-model", text: run ? `${run.label}: its own view says of its model ${words.length ? words.map(quoted).join("; ") : "nothing that applies to the whole run"}.` : choice.caseWords(arm.case_id) });
    }
    out.push({ cls: "sp-model-same", text: `What they were given alike, in the package's words: ${quoted(this.comparison.same)}` });
    const pairs = Array.isArray(this.comparison.pairs?.tracks) ? this.comparison.pairs.tracks : [];
    const [a, b] = this.arms.map((arm) => arm.case_id);
    const charted = pairs.filter((pair) => pair && pair[a] && pair[b]).map((pair) => `${pair[a]} with ${pair[b]}`);
    out.push({ cls: "sp-model-pairs", text: charted.length ? `Charted against each other, as the package pairs them: ${charted.join("; ")}. Any other track is charted against the track of the same id.` : "The package pairs no tracks: a track is charted against the track of the same id." });
    return out;
  }

  differenced() {
    return [0, 1]; // the second model less the first: the lane's choice, said beside every difference
  }
}

/** The kinds, by their word in the manifest. */
export const KINDS = Object.freeze({ control: ControlShown, sweep: SweepShown, models: ModelsShown });

// ------------------------------------------------------------ the choice

export class ComparisonChoice {
  /** `view` is the lens: what is shown is set on it (setArms, setLineup, setPlot), and the card reads this. */
  constructor(view) {
    this.view = view;
    this.id = null; // the comparison chosen, by its id, or null where the package states none
    this.asked = undefined; // a comparison the address asked for before the runs were read
    this.space = "side"; // "side": side by side; "one": in one space, where the comparison says same_world
    this.refusal = null; // why what the address asked for is not shown, in words
    this.from = new Map(); // the first repeat charted of each case, where a case has more than LIMITS.charted
    this.sweepFrom = 0;
    this.sweepTrack = null; // the quantity a sweep charts, by its track's id
    this.made = null; // { pkg, cases, list }: read once from the manifest
    this.differences = new Map(); // "<arms>\n<track>\n<shifts>" -> a promise of a difference
  }

  get pkg() {
    return this.view.pkg;
  }

  /** The package's cases, and the comparisons it states that can be read as one: read once. */
  read() {
    if (this.made?.pkg !== this.pkg) {
      const pkg = this.pkg;
      this.made = { pkg, cases: pkg ? casesOf(pkg.runs, pkg.refused) : new Map(), list: pkg?.manifest ? comparisonsOf(pkg.manifest, pkg.runs, pkg.refused) : [] };
    }
    return this.made;
  }

  cases() {
    return this.read().cases;
  }

  /** The comparisons, each { comparison, arms }, in the manifest's order. */
  list() {
    return this.read().list;
  }

  /** What the comparison chosen adds (its kind's class), or null. */
  shown() {
    const item = this.list().find((one) => one.comparison.comparison_id === this.id);
    if (!item) return null;
    if (this.cachedShown?.item !== item) this.cachedShown = { item, shown: new KINDS[item.comparison.kind](this, item) };
    return this.cachedShown.shown;
  }

  /** A case in a few words: its first run's label and the case's id, or a refused pick with its reason. */
  caseName(caseId) {
    const found = this.cases().get(caseId);
    return found?.runs.length ? `${found.runs[0].label} (${caseId})` : caseId;
  }

  caseWords(caseId) {
    const found = this.cases().get(caseId);
    if (!found) return caseId;
    if (found.runs.length) return `${quoted(found.runs[0].label)} (${caseId}${found.runs.length > 1 ? `, ${found.runs.length} repeats` : ""})`;
    const pick = found.picks[0], said = (this.view.refusals ?? []).find((item) => item.run_id === pick?.run_id);
    return `${caseId}, a pick a check refused before it ran${said?.reason ? ` (${said.reason.replace(/\.$/, "")})` : ""}: it is no run, and nothing of it is shown`;
  }

  /** The case of a run shown. */
  caseOf(run) {
    return run?.entry?.case_id ?? null;
  }

  /** Whether the runs shown in space are the chosen comparison's two arms, in order (any repeat of each case). */
  fits() {
    const shown = this.shown(), arms = this.view.arms;
    return Boolean(shown) && arms.length === 2 && shown.arms.every((arm, k) => !arm.refused && this.caseOf(arms[k].run) === arm.case_id);
  }

  /** The runs of an arm's case, its repeats, in the manifest's order (RunViews). */
  repeatsOf(k) {
    const caseId = this.caseOf(this.view.arms[k]?.run), found = this.cases().get(caseId);
    return found ? found.runs.map((entry) => this.view.runs.find((run) => run.id === entry.run_id)).filter(Boolean) : [];
  }

  // ---------------------------------------------------------- choosing

  /**
   * The runs to show as the package opens: those of the comparison the address asked for, where the package states
   * it; else the opening's (src/spatial/comparisons.js). Returns the run ids (none where neither arm is a run).
   */
  settle() {
    const opening = this.pkg.opening;
    if (this.asked !== undefined) {
      const asked = this.asked;
      this.asked = undefined;
      const item = this.list().find((one) => one.comparison.comparison_id === asked);
      if (item) return this.choose(asked);
      this.refusal = `The address asks for the comparison ${quoted(asked)}, which this package does not state${this.list().length ? `: it states ${this.list().map((one) => quoted(one.comparison.comparison_id)).join(", ")}` : ""}. It opens as it always does.`;
    }
    this.id = opening.comparison?.comparison_id ?? null;
    return opening.arms.map((arm) => arm.run_id).filter((id) => id !== null);
  }

  /** Choose a comparison by its id: its arms by the opening's rule. Returns the run ids to show (none where neither arm is a run), or null where it is not stated. */
  choose(id) {
    const item = this.list().find((one) => one.comparison.comparison_id === id);
    if (!item) return null;
    this.id = id;
    this.refusal = null;
    this.sweepFrom = 0;
    this.sweepTrack = null;
    return item.arms.map((arm) => arm.run_id).filter((runId) => runId !== null);
  }

  /** The lineup the comparison asks for, as `lineupsOf` names it (`<kind>#<n + 1>`), where it gives `aligned_at` and the arms fit; else null. */
  lineup() {
    const aligned = this.shown()?.comparison.aligned_at;
    return aligned && this.fits() ? `${aligned.event_kind}#${aligned.n + 1}` : null;
  }

  /** What the address carries: the comparison chosen (`compare`), and the arms drawn in one space (`space=one`). */
  address() {
    // Each is set where there is one and taken away where there is none (src/ui/viewer.js: writeAddress).
    return { compare: this.id ?? "", space: this.space === "one" ? "one" : "" };
  }

  // ---------------------------------------------------------- one space

  /**
   * Whether the arms shown may be drawn in one space: { ok, why, factor }. Only where the comparison chosen says
   * `same_world: true` and the arms shown are its arms (answer 16), with lengths in known SI units of the contract's
   * table, brought to the first arm's (`factor`: how many of its units one of the second arm's is); and with the runs'
   * own shapes, not a body model. Else side by side, and `why` says why.
   */
  overlayable() {
    const shown = this.shown(), arms = this.view.arms;
    if (!shown) return { ok: false, why: "No comparison is chosen: the runs are drawn side by side." };
    if (shown.comparison.same_world !== true) return { ok: false, why: "The package does not say that these runs share their coordinates: they are drawn side by side." };
    if (!this.fits()) return { ok: false, why: "The runs shown are not this comparison's two arms: they are drawn side by side." };
    const [a, b] = arms.map((arm) => arm.run.view.coordinates.length_unit), factor = lengthFactor(b, a);
    if (factor === null) return { ok: false, why: `The runs give their lengths in ${a} and in ${b}, which are not both known SI units of length: they are drawn side by side.` };
    if (this.view.bodies?.id) return { ok: false, why: "In one space the runs are drawn with their own shapes: with a body model they are drawn side by side." };
    return { ok: true, why: null, factor, units: [a, b] };
  }

  /** Whether the arms are drawn in one space now. */
  get overlaid() {
    return this.space === "one" && this.overlayable().ok;
  }

  // ---------------------------------------------------------- what was changed

  /** The events a change names, of the run shown of its case: [{ ...event, arm }] (exact ones, at their own times). */
  changeEvents(change) {
    const ids = Array.isArray(change?.event_ids) ? change.event_ids : [];
    const arm = this.view.arms.find((item) => this.caseOf(item.run) === change?.case_id);
    return arm ? arm.run.events.filter((event) => ids.includes(event.event_id) && event.time !== null).map((event) => ({ ...event, arm })) : [];
  }

  /** The tracks a change names that the run shown of its case records. */
  changeTracks(change) {
    const ids = Array.isArray(change?.track_ids) ? change.track_ids : [];
    const arm = this.view.arms.find((item) => this.caseOf(item.run) === change?.case_id);
    return arm ? ids.map((id) => arm.run.tracks.get(id)).filter(Boolean) : [];
  }

  /**
   * The timeline's run (src/spatial/playhead.js: timelineRun) with the change's events marked: each event of the arm
   * that has it, at its time on the playhead, `marked`, with the change's words in what the stop says. Returns it.
   */
  mark(timeline) {
    const shown = this.shown();
    if (!(shown instanceof ControlShown) || !this.fits()) return timeline;
    for (const change of shown.changes()) {
      for (const event of this.changeEvents(change)) {
        const at = this.view.lining.playheadOf(event.arm.k, event.time);
        const found = timeline.events.find((item) => item.id === event.event_id && item.time === at);
        if (found) Object.assign(found, { marked: true, says: `${found.label}: in ${event.arm.label}, a change the package names: ${String(change.says).replace(/\.+$/, "")}` });
      }
    }
    return timeline;
  }

  // ---------------------------------------------------------- what a chart reads

  /** The shift of a run's own times onto the playhead's clock: the lineup's, for a run that is no arm by its own event of the same kind and number; null where it has none. */
  shiftOf(run) {
    const lining = this.view.lining;
    if (!lining.choice) return 0;
    const arm = this.view.arms.findIndex((item) => item.run === run);
    if (arm >= 0) return lining.playheadOf(arm, 0);
    // As the lineup puts an arm's time on the playhead's (src/spatial/lineup.js: playheadOf), by this run's own event.
    const mine = run.events.filter((event) => event.kind === lining.choice.kind && event.timing.kind === "exact")[lining.choice.n];
    return mine ? 0 - mine.time + lining.events[0] : null;
  }

  /**
   * The runs a chart of the card reads for a track: every repeat of each arm's case, in that arm's tone, the run shown
   * in space first, at most LIMITS.charted together ({ parts, said }). Each part is { run, tone, trackId, shift }:
   * `trackId` the track that corresponds in that run (the comparison's pairs; else the same id), `shift` its own times
   * put on the playhead's. A run that cannot be lined up, or does not record the track, is left out and named in `said`.
   * Where both arms are of one case, or with one arm, the runs shown alone.
   */
  chartRuns(trackId) {
    const view = this.view, arms = view.arms, said = [], parts = [];
    const one = arms.length < 2 || this.caseOf(arms[0].run) === this.caseOf(arms[1]?.run);
    const firstCase = this.caseOf(arms[0]?.run), comparison = this.fits() ? this.shown().comparison : null;
    arms.forEach((arm, k) => {
      const caseId = this.caseOf(arm.run), own = comparison ? pairedTrack(comparison, trackId, firstCase, caseId) : trackId;
      const repeats = one ? [arm.run] : [arm.run, ...this.repeatsOf(k).filter((run) => run !== arm.run)];
      const from = one ? 0 : Math.min(this.from.get(caseId) ?? 0, Math.max(0, repeats.length - 1));
      const room = Math.floor(LIMITS.charted / arms.length), chosen = repeats.length > room ? [arm.run, ...repeats.slice(1).slice(from, from + room - 1)] : repeats;
      if (repeats.length > room) said.push(`${arm.label}'s case has ${repeats.length} repeats: ${chosen.length} are charted (the one in space, and the others ${from + 1} to ${from + chosen.length - 1} of ${repeats.length - 1}), ${LIMITS.charted} runs at most on one chart.`);
      for (const run of chosen) {
        const shift = this.shiftOf(run);
        // The run shown in space is always charted, as before: where it did not save the track, the chart says so.
        if (run === arm.run) {
          parts.push({ run, tone: k, trackId: own ?? trackId, shift, shown: true });
          continue;
        }
        if (own === null || !run.tracks.has(own)) {
          said.push(`${run.label}: this run does not record it.`);
          continue;
        }
        // One scale is one unit: a repeat that gives it in another unit, word for word, is not drawn on it.
        const unit = run.tracks.get(own).unit ?? "1", first = arms[0].run.tracks.get(trackId)?.unit ?? unit;
        if (unit !== first) {
          said.push(`${run.label}: it gives it in ${unit}, not ${first}, and one chart has one scale.`);
          continue;
        }
        if (shift === null) {
          said.push(`${run.label}: it has no ${view.lining.choice.kind} event of that number, so it is not lined up and not charted.`);
          continue;
        }
        parts.push({ run, tone: k, trackId: own, shift, shown: run === arm.run });
      }
    });
    if (!one && parts.length > arms.length) said.unshift(`Every repeat is a line of its own in its case's tone; the run shown in space is the wider. Nothing is worked out across repeats.`);
    return { parts, said };
  }

  /** Chart the next repeats of a case, where it has more than a chart holds. */
  pageRepeats(caseId) {
    const k = this.view.arms.findIndex((arm) => this.caseOf(arm.run) === caseId), repeats = k >= 0 ? this.repeatsOf(k).length : 0, room = Math.floor(LIMITS.charted / Math.max(1, this.view.arms.length)) - 1;
    const next = (this.from.get(caseId) ?? 0) + room;
    this.from.set(caseId, next >= repeats - 1 ? 0 : next);
  }

  /**
   * The difference of a track between the arms, where the comparison chosen works one out and the arms shown are its
   * arms: { less, from, a, b, words } with `a` and `b` as differenceOf takes them, or { why } where there is none.
   */
  differenceFor(trackId) {
    const shown = this.shown(), order = shown?.differenced();
    if (!order) return { why: null };
    if (!this.fits()) return { why: "The runs shown are not this comparison's two arms: no difference is worked out." };
    const arms = this.view.arms, [less, from] = [arms[order[0]], arms[order[1]]];
    const lessTrack = trackId, fromTrack = pairedTrack(shown.comparison, trackId, this.caseOf(less.run), this.caseOf(from.run));
    if (fromTrack === null || !from.run.tracks.has(fromTrack)) return { why: `${from.label} records no track that corresponds to it, so no difference is worked out.` };
    return { less, from, a: { run: less.run, trackId: lessTrack, entity: 0, shift: this.view.lining.playheadOf(less.k, 0) }, b: { run: from.run, trackId: fromTrack, entity: 0, shift: this.view.lining.playheadOf(from.k, 0) } };
  }

  /** The difference worked out (a promise), once for the arms, the tracks and the lineup. */
  difference(found) {
    const key = `${found.a.run.id}\n${found.b.run.id}\n${found.a.trackId}\n${found.b.trackId}\n${found.a.shift}\n${found.b.shift}`;
    if (!this.differences.has(key)) this.differences.set(key, differenceOf({ a: found.a, b: found.b, series: this.view.series }));
    return this.differences.get(key);
  }

  /**
   * The card's chart of the difference of a track between the arms, under the card's own chart: an element, or null
   * where the comparison works none out. Drawn when the difference is worked out; its cursor follows the playhead.
   */
  differenceChart(track, card) {
    const found = this.differenceFor(track.id);
    if (!found.less) return found.why ? h("p", { class: "sp-chart-said sp-difference-why" }, found.why) : null;
    const chart = new DifferenceChart(this, track, found);
    card.moving.push(chart);
    return chart.element;
  }

  /** Let go of what was read for arms no longer shown. */
  clear() {
    this.differences.clear();
  }

  // ---------------------------------------------------------- the card

  /** The card's section of the comparison: its list, its words and its kind's own; null where the package states none. */
  section(card) {
    const view = this.view, list = this.list(), shown = this.shown();
    if (!list.length && !this.refusal) return null;
    const parts = [];
    if (list.length) {
      parts.push(h("label", { class: "sp-choice sp-compare-choice" }, h("span", {}, "Comparison"), h("select", { class: "run-select", "aria-label": "Comparison", onchange: (event) => view.setComparison(event.target.value) }, ...(shown ? [] : [h("option", { value: "", selected: true }, "Choose one")]), ...list.map((item) => h("option", { value: item.comparison.comparison_id, selected: item.comparison.comparison_id === this.id }, new KINDS[item.comparison.kind](this, item).heading())))));
    }
    if (this.refusal) parts.push(h("p", { class: "sp-refused sp-compare-refused", role: "status" }, this.refusal));
    if (shown) {
      parts.push(h("p", { class: "sp-compare-says" }, `The package says: ${quoted(shown.comparison.says)}`));
      if (view.built && !this.fits()) parts.push(h("p", { class: "sp-refused sp-compare-unfit", role: "status" }, `The runs shown are your own choice, not this comparison's two arms (${shown.armWords().join(", and ")}): what it says is not drawn on them.`));
      for (const line of shown.lines()) parts.push(h("p", { class: `sp-compare-line ${line.cls}` }, line.text));
      if (view.built) parts.push(this.repeatControls(), this.spaceControl());
      if (shown instanceof SweepShown && view.built) parts.push(this.sweepChart(card));
    }
    return h("section", { class: "sp-compare", "aria-label": "Comparison" }, ...parts);
  }

  /** For each arm whose case has repeats: which one stands in space, the others a press away. */
  repeatControls() {
    const view = this.view;
    const rows = view.arms.map((arm, k) => {
      const repeats = this.repeatsOf(k);
      if (repeats.length < 2) return null;
      const name = (run) => (run.entry.replicate !== undefined ? `Repeat ${run.entry.replicate}` : run.label);
      return h(
        "div",
        { class: "sp-repeats", role: "group", "aria-label": `${arm.label}: its case's repeats` },
        h("span", { class: `sp-repeats-head sp-arm-${k}` }, `${this.caseOf(arm.run)}: ${repeats.length} repeats, one in space at a time`),
        ...repeats.map((run) => h("button", { type: "button", class: "pill-button sp-repeat", "aria-pressed": String(run === arm.run), title: run.label, onclick: () => view.setRepeat(k, run.id) }, name(run))),
        repeats.length > Math.floor(LIMITS.charted / view.arms.length) ? h("button", { type: "button", class: "pill-button sp-repeats-next", onclick: () => (this.pageRepeats(this.caseOf(arm.run)), view.onChrome?.()) }, "Chart the next repeats") : null
      );
    });
    return rows.filter(Boolean);
  }

  /** Side by side, or in one space where the package says the runs share their coordinates; or why not. */
  spaceControl() {
    const view = this.view, can = this.overlayable();
    if (!can.ok) return h("p", { class: "sp-compare-space-why" }, can.why);
    const option = (mode, words) => h("button", { type: "button", class: "pill-button sp-space", "aria-pressed": String((this.space === "one") === (mode === "one")), onclick: () => view.setSpace(mode) }, words);
    return [
      h("div", { class: "sp-space-choice", role: "group", "aria-label": "How the two runs are drawn" }, option("side", "Side by side"), option("one", "In one space")),
      this.space === "one" ? h("p", { class: "sp-compare-space-why" }, `The package says that these runs share their coordinates (same_world): both are drawn about one origin, each in its own tone${can.factor !== 1 ? `, the second run's lengths brought from ${can.units[1]} to ${can.units[0]}` : ""}. A press picks from either.`) : null,
    ];
  }

  /** The sweep's chart, made once for its choice and moved at each move of the playhead. */
  sweepChart(card) {
    const shown = this.shown();
    if (!this.sweep || this.sweep.id !== shown.id || this.sweep.track !== this.sweepTrack || this.sweep.from !== this.sweepFrom || this.sweep.pkg !== this.pkg || this.sweep.dark !== Boolean(this.view.stage?.palette?.dark) || this.sweep.lined !== (this.view.lining.choice?.id ?? null)) {
      this.sweep?.dispose();
      this.sweep = new SweepChart(this, shown);
    }
    card.moving.push(this.sweep);
    return this.sweep.element;
  }
}

/**
 * A sweep's chart on the card: a quantity, chosen among the tracks of one number the sweep's runs record, against the
 * parameter at the playhead's time, a mark for each run at its own value under its own policy (src/charts/compare.js).
 * Its elements are made once; `move(time)` places its marks, and reads what a run needs at that time where it has not
 * been read. No element is made at a move: each mark's place is worked out anew, and written where it changed.
 */
class SweepChart {
  constructor(choice, shown) {
    const view = choice.view, pkg = choice.pkg, comparison = shown.comparison;
    this.choice = choice;
    this.id = shown.id;
    this.pkg = pkg;
    this.from = choice.sweepFrom;
    this.dark = Boolean(view.stage?.palette?.dark);
    this.lined = view.lining.choice?.id ?? null;
    this.model = sweepModel({ comparison, manifest: pkg.manifest, cases: choice.cases(), refusals: view.refusals ?? [], from: choice.sweepFrom });
    const charted = this.model.points.filter((point) => point.charted && !point.refused).map((point) => view.runs.find((run) => run.id === point.run_id)).filter(Boolean);
    this.runs = charted;
    // The quantities offered: each track of one number the first run charted records.
    const offered = [...(charted[0]?.tracks.values() ?? [])].filter(charts).filter((track) => !track.categories && !track.members);
    this.track = choice.sweepTrack && offered.some((track) => track.id === choice.sweepTrack) ? choice.sweepTrack : (offered.find((track) => track.kind === "quantity")?.id ?? offered[0]?.id ?? null);
    choice.sweepTrack = this.track;
    const quantity = offered.find((track) => track.id === this.track);
    this.values = new Map();
    this.pending = new Set();
    this.range = null;
    const W = 300, H = 120, theme = THEMES[this.dark ? "dark" : "light"];
    this.size = { W, H };
    this.theme = theme;
    this.pic = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": quantity ? `${quantity.label} against ${this.model.parameters.map((item) => item.label).join(" and ")} at the playhead` : "No quantity to chart" });
    this.frame = svg("g", { class: "sp-sweep-frame" });
    this.pic.append(this.frame);
    // One element for each point charted, placed at each move: a mark, a ring (no value then), or a cross (refused).
    this.marks = this.model.points.filter((point) => point.charted).map((point) => {
      const tone = this.toneOf(point);
      const element = point.refused ? svg("path", { class: "sp-sweep-refused", d: "", stroke: "currentColor", "stroke-width": 1.6, fill: "none" }) : svg("circle", { class: `sp-sweep-mark${tone !== null ? ` sp-arm-${tone}` : ""}`, r: 3.2, cx: -10, cy: -10 });
      const title = svg("title", {}, `${point.label}${point.refused ? `: refused before it ran (${point.refused.replace(/\.$/, "")})` : ""}`);
      element.append(title);
      this.pic.append(element);
      return { point, element, title };
    });
    this.said = h("p", { class: "sp-chart-said sp-sweep-said" });
    const params = this.model.parameters.map((item) => `${item.label}${unitWords(item.unit) ? ` (${item.unit})` : ""}`).join(" and ");
    const refused = this.model.points.filter((point) => point.refused);
    const notes = [
      `Each mark is one run's own value at the playhead's time, by its own track's policy; repeats of a case stand at one place${this.model.two ? ", side by side, and a mark's fill is the value, on the viewer's own scale of tones (the legend below it)" : ""}. A ring is a run with no value at that time, which is said in its title.`,
      ...refused.map((point) => `${point.run_id}, at ${point.at.map(valueWords).join(", ")}: a pick a check refused before it ran (${point.refused.replace(/\.$/, "")}). It keeps its place, as a cross, and nothing of it is a value.`),
      this.model.total > LIMITS.charted ? `${this.model.charted} of the sweep's ${this.model.total} runs are charted (${this.model.from + 1} to ${this.model.from + this.model.charted}), ${LIMITS.charted} at most on one chart.` : null,
    ].filter(Boolean);
    const select = offered.length ? h("label", { class: "sp-choice sp-sweep-track" }, h("span", {}, "Chart against the parameter"), h("select", { class: "run-select", "aria-label": "Chart against the parameter", onchange: (event) => ((choice.sweepTrack = event.target.value), view.onChrome?.()) }, ...offered.map((track) => h("option", { value: track.id, selected: track.id === this.track }, `${track.label}${unitWords(track.unit) ? ` (${track.unit})` : ""}`)))) : h("p", { class: "sp-standing" }, "The sweep's runs record no quantity of one number to chart against the parameter.");
    this.head = h("figcaption", {}, quantity ? `${quantity.label}${unitWords(quantity.unit) ? ` (${quantity.unit})` : ""} against ${params}, at the playhead` : params);
    this.axis = h("div", { class: "sp-sweep-axis" }, h("span", { class: "sp-sweep-low" }, ""), h("span", {}, params), h("span", { class: "sp-sweep-high" }, ""));
    this.element = h(
      "figure",
      { class: "sp-chart sp-sweep" },
      select,
      this.head,
      this.pic,
      this.axis,
      this.model.total > LIMITS.charted ? h("button", { type: "button", class: "pill-button sp-sweep-next", onclick: () => ((choice.sweepFrom = this.model.from + LIMITS.charted >= this.model.total ? 0 : this.model.from + LIMITS.charted), view.onChrome?.()) }, "Chart the next runs") : null,
      ...notes.map((words) => h("p", { class: "sp-chart-said" }, words)),
      this.said
    );
    this.quantity = quantity;
    // The scale up: the range of the saved samples of the quantity over the runs charted, read whole once.
    if (quantity) {
      Promise.all(charted.map((run) => (run.tracks.has(this.track) ? view.series.read(run, this.track, 0) : null))).then((all) => {
        const extents = all.filter(Boolean).map(extentOf).filter((extent) => extent.count > 0);
        this.range = extents.length ? { low: Math.min(...extents.map((extent) => extent.low)), high: Math.max(...extents.map((extent) => extent.high)) } : { low: 0, high: 0 };
        this.drawFrame();
        this.move(view.player.time);
      });
    }
  }

  /** The tone of a point's mark: its arm's, where its case is an arm's; none otherwise (the page's ink). */
  toneOf(point) {
    const view = this.choice.view, k = view.arms.findIndex((arm) => this.choice.caseOf(arm.run) === point.case_id);
    return k >= 0 ? k : null;
  }

  /** The chart's frame: its hairlines and its numbers, once the scale is known. */
  drawFrame() {
    const { W, H } = this.size, placed = sweepPlace(this.model, new Map(), { width: W, height: H, low: this.range.low, high: this.range.high });
    const ax = placed.across, ay = placed.up, items = [];
    for (const k of [0, 1]) {
      const y = k ? H - 8 : 8;
      items.push({ kind: "line", x1: 0, y1: y, x2: W, y2: y, stroke: this.theme.line, width: 1, cls: "ch-grid" });
    }
    this.frame.replaceChildren(domOf(elementOf(group(0, 0, items))));
    const unit = this.quantity && unitWords(this.quantity.unit) ? ` ${this.quantity.unit}` : "";
    this.axis.querySelector(".sp-sweep-low").textContent = `${number(ax.low)}`;
    this.axis.querySelector(".sp-sweep-high").textContent = `${number(ax.high)}`;
    this.head.title = this.model.two ? `Up: ${this.model.parameters[1].label}, ${number(ay.low)} to ${number(ay.high)}` : `Up: ${number(this.range.low)} to ${number(this.range.high)}${unit}`;
  }

  /** Place the marks for the playhead's time: each run read at its own time (lined up, by its own offset), on the playhead's side. */
  move(time) {
    if (!this.range || !this.quantity) return;
    const view = this.choice.view, side = view.player.side, { W, H } = this.size;
    let waiting = 0;
    for (const run of this.runs) {
      if (!run.tracks.has(this.track)) {
        this.values.set(run.id, { why: "this run does not record it" });
        continue;
      }
      const shift = this.choice.shiftOf(run);
      if (shift === null) {
        this.values.set(run.id, { why: "it has no event to be lined up at" });
        continue;
      }
      const found = sampleNow(run, this.track, time - shift, side);
      if (found.status === "loading") {
        waiting += 1;
        this.values.set(run.id, { why: "being read" });
        for (const name of found.needs) {
          if (this.pending.has(`${run.id}\n${name}`)) continue;
          this.pending.add(`${run.id}\n${name}`);
          run.store.read(name).catch(() => {}).finally(() => {
            this.pending.delete(`${run.id}\n${name}`);
            if (!this.disposed) this.move(view.player.time);
          });
        }
      } else this.values.set(run.id, found.value !== undefined && found.status !== "unavailable" ? { value: found.value } : { why: found.reason || "no value at this time" });
    }
    // Each mark's place worked out anew (a small list, src/charts/compare.js: sweepPlace); an element's attribute or its
    // words written only where they changed, and no element made.
    const placed = sweepPlace(this.model, this.values, { width: W, height: H, low: this.range.low, high: this.range.high, dark: this.dark });
    const put = (element, name, value) => element.getAttribute(name) !== value && element.setAttribute(name, value);
    for (const [n, mark] of placed.marks.entries()) {
      const item = this.marks[n];
      if (mark.kind === "refused") {
        put(item.element, "d", `M${(mark.x - 4).toFixed(1)} ${(mark.y - 4).toFixed(1)}L${(mark.x + 4).toFixed(1)} ${(mark.y + 4).toFixed(1)}M${(mark.x - 4).toFixed(1)} ${(mark.y + 4).toFixed(1)}L${(mark.x + 4).toFixed(1)} ${(mark.y - 4).toFixed(1)}`);
        continue;
      }
      put(item.element, "cx", mark.x.toFixed(1));
      put(item.element, "cy", mark.y.toFixed(1));
      if (item.element.classList.contains("sp-sweep-none") !== (mark.kind === "none")) item.element.classList.toggle("sp-sweep-none", mark.kind === "none");
      if (this.model.two) put(item.element, "fill", mark.fill ?? "none");
      put(item.element, "data-value", mark.value === null ? "" : String(mark.value));
      const words = `${mark.point.label}: ${mark.kind === "value" ? `${number(mark.value)}${unitWords(this.quantity.unit)}` : mark.why ?? "no value at this time"}`;
      if (item.title.textContent !== words) item.title.textContent = words;
    }
    const said = waiting ? `${waiting} of the runs charted are being read.` : "";
    if (this.said.textContent !== said) this.said.textContent = said;
  }

  dispose() {
    this.disposed = true;
  }
}

/**
 * The difference of a track between two arms on the card (src/charts/compare.js: differenceOf, differenceScene): the
 * second arm's less the first's, at each point the rule gives, worked out by the viewer and labelled so, each point a
 * mark and a blended one a ring, nothing joined; the fixed offset stated where the runs are lined up.
 */
class DifferenceChart {
  constructor(choice, track, found) {
    const view = choice.view, W = 220, H = 64, PAD = 4, player = view.player;
    const start = player.start, end = player.end, x = (time) => PAD + ((W - 2 * PAD) * (time - start)) / (end - start || 1);
    this.x = x;
    const names = `${found.from.label} less ${found.less.label}`;
    const caption = h("figcaption", {}, `Worked out by the viewer: ${names}, ${track.label}`);
    const pic = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${track.label}: ${names}, worked out by the viewer` });
    this.cursor = svg("line", { class: "sp-cursor", x1: x(player.time), x2: x(player.time), y1: 2, y2: H - 2 });
    const said = h("p", { class: "sp-chart-said sp-difference-said" }, "Being worked out.");
    const offset = found.b.shift - found.a.shift;
    const lined = view.lining.choice ? ` The runs are lined up: ${found.from.label}'s times are moved by a fixed offset of ${offset > 0 ? "+" : ""}${seconds(offset)} onto the playhead's, and nothing is stretched.` : " Each run is read at the playhead's own time: equal time from each run's start.";
    const order = choice.shown()?.comparison.kind === "models" ? " Which model is taken from which is the viewer's choice: the second arm less the first." : " The later case less the control.";
    choice.difference(found).then((diff) => {
      if (diff.refused) {
        caption.textContent = `No difference is worked out of ${track.label}: ${diff.refused}`;
        said.textContent = "";
        return;
      }
      const theme = THEMES[view.stage?.palette?.dark ? "dark" : "light"];
      const drawn = differenceScene(diff, { width: W - 2 * PAD, height: H, from: start, to: end > start ? end : start + 1, tone: "currentColor", surface: theme.surface, ink: "currentColor" });
      pic.insertBefore(domOf(elementOf(group(PAD, 0, drawn.items))), this.cursor);
      const unit = diff.unit && diff.unit !== NAMES.no_unit ? ` ${diff.unit}` : "";
      caption.textContent = `Worked out by the viewer: ${names}, ${track.label}${drawn.low === null ? "" : ` · ${number(drawn.low)} to ${number(drawn.high)}${unit}`}`;
      said.textContent = `${diff.n ? `${diff.n} ${diff.n === 1 ? "point" : "points"}: ${diff.plain} where both runs saved a sample at one time (a filled mark), ${diff.mixed} where only one did, blended with the other run's value by its own track's policy there (a ring).` : "No point: the two runs have no time at which both give a value."} No point where either run has no value. Nothing is joined, and nothing is recorded: it is the viewer's.${order}${lined}`;
    });
    pic.append(this.cursor);
    this.element = h("figure", { class: "sp-chart sp-difference" }, caption, pic, said);
  }

  move(time) {
    this.cursor.setAttribute("x1", this.x(time));
    this.cursor.setAttribute("x2", this.x(time));
  }
}

export const COMPARE_STYLES = `
.sp-compare{display:grid;gap:6px;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:6px 0}
.sp-compare-line,.sp-compare-says,.sp-compare-space-why{margin:0;line-height:1.4;font-size:12px}
.sp-compare-says{color:var(--fg)}
.sp-compare-claims,.sp-compare-space-why{color:var(--muted);font-size:11px}
.sp-change-says{border-left:2px solid #c2478f;padding-left:7px}
.sp-repeats,.sp-space-choice{display:flex;flex-wrap:wrap;gap:5px;align-items:center}
.sp-repeats-head{font-size:11px;font-weight:650;flex-basis:100%}
.sp-repeats-head.sp-arm-0{color:var(--sp-arm-0)}.sp-repeats-head.sp-arm-1{color:var(--sp-arm-1)}
.sp-repeat,.sp-space,.sp-repeats-next,.sp-sweep-next{font-size:12px;padding:3px 10px}
.sp-repeat[aria-pressed="true"],.sp-space[aria-pressed="true"]{background:color-mix(in srgb,var(--fg) 12%,transparent)}
.sp-sweep svg{height:120px;cursor:default}
.sp-sweep-mark{fill:currentColor;color:var(--fg)}.sp-sweep-mark.sp-arm-0{color:var(--sp-arm-0)}.sp-sweep-mark.sp-arm-1{color:var(--sp-arm-1)}
.sp-sweep-mark.sp-sweep-none{fill:var(--bg-raised);stroke:currentColor;stroke-width:1.4}
.sp-sweep-refused{color:var(--fg)}
.sp-sweep-axis{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
.sp-chart-said{margin:0;font-size:11px;line-height:1.4;color:var(--muted)}
.sp-difference .sp-diff-mark{fill:currentColor}.sp-difference .sp-diff-ring{fill:var(--bg-raised);stroke:currentColor;stroke-width:1.3}
.sp-difference figcaption{color:var(--fg)}
.sp-difference .sp-zero{stroke:currentColor;opacity:.35}
.sp-line.sp-repeat-line{stroke-width:1;opacity:.75}
.swatch-sp-arm-0{background:var(--accent);border-radius:50%}.swatch-sp-arm-1{background:#c5771f;border-radius:50%}
cells-timeline .tl-stop.is-marked::before{background:#c2478f;width:4px;left:4px}
cells-timeline .tl-tick.is-marked{stroke:#c2478f;stroke-width:2}
`;
