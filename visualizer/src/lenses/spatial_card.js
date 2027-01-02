// The card of the spatial replay's view (src/lenses/spatial.js; docs/spatial_replay_v2/SPECIFICATION.md, section
// 13.2): the experiment's question and standing, what each run shown says of its completion, the runs to show, the
// colour by value, the values at the playhead, a chart with the door of the charts' workbench, the steps and what they
// stop at, the events, and the part kept in the middle.
//
// The page builds the card again whenever the view asks (`onChrome`), so the card holds no choice of its own: every
// choice lives on the view and the card reads it. What follows the playhead between two builds (its values, its
// chart's cursor, its word that the state is the one just before an event) is filled by `readout`.
//
// A new section is one method that returns its element (or null where it has nothing to show), put in its place in
// `own`'s list: a choice among the choices (`choices`), long words in a fold of their own (`fold`), and what must stay
// in view beside them (VIEWER_AND_PACKAGER.md, section 20.12). The card's open folds are its only state of its own.

import { emit, h } from "../ui/dom.js";
import { MEMBERS_LONG, charts, eventName, lineupWords, number, seconds, valueWords } from "./spatial_words.js";
import { MOST_TURN } from "./spatial_field.js";
import { sampledFrom, sampledName } from "../spatial/fields.js";
import { SpatialChart } from "./spatial_chart.js";
import { hasEnds } from "../spatial/range.js";
import { partLabel, sourceOf } from "./spatial_path.js";
import { MEMBER_LIMIT, memberBytes, memberFits } from "../charts/members.js";
import { recordedAlong, workedAlong } from "./spatial_field_path.js";
import { parseId } from "./spatial_ids.js";
import { entryCardId, eventEntries, listOf, sourceWords } from "./spatial_modelled.js";
import { exchangesWith } from "./spatial_exchange.js";
import { EATEN } from "./spatial_eaten.js";
import { LINK_LEAVES } from "./spatial_link.js";
import { PHONE_PAGE } from "../core/border.js";

/** The reader's budget for a field shown, in MiB (spatial_field_grid.js, BUDGET). */
const BUDGET_MIB = 256;
/** A table of more values than this is written at most four times a second while the run plays (readout). */
export const MANY_VALUES = 16;
/** A choice stands on one line on a wide card where its words and its longest value are no longer than this, in letters (choices). */
const INLINE_CHARS = 30;

/** What a population calls its members, in the plural and in small letters: "Body" gives "bodies". */
export const pluralOf = (label) => (/[^aeiou]y$/i.test(label) ? `${label.slice(0, -1)}ies` : /(s|x|ch|sh)$/i.test(label) ? `${label}es` : `${label}s`).toLowerCase();

/**
 * What of a package's hint fell back to the viewer's default or was left out for a run shown (spatial_hints.js: a field's
 * ways, what moved, the trails), in the reader's words, where that choice's line stands on the card: a line each, or none.
 */
const hintNotes = (hinted, cls) => (hinted?.notes ?? []).map((words) => h("p", { class: `sp-standing sp-hint-line ${cls}`, role: "status" }, `The package's opening: ${words}`));

/**
 * Words said in an element of the card that follows the playhead: nothing where it says them already, else in place, in the
 * text it holds. A new text put in instead would have the browser look through everything the card holds again for the
 * page's rules that ask it (`:has`): 2 to 3 ms a drawn frame on the card of a run of 256 bodies.
 */
function sayIn(element, words) {
  if (element.textContent === words) return;
  const text = element.firstChild;
  if (text?.nodeType === 3 && text === element.lastChild) text.textContent = words;
  else element.textContent = words;
}

/**
 * The side on which a run has state at the end of a stretch: "at" where a segment of one of its streams holds that time
 * (it ends there inclusively, or goes on), else "before", where its segments end there with the state just before it.
 */
export function endSide(run, time) {
  for (const stream of run.streams.values()) for (const segment of stream.segments) if (segment.start <= time && (time < segment.end || (time === segment.end && segment.endInclusive))) return "at";
  return "before";
}

export class SpatialCard {
  /** `view` is the lens: what the card shows is read from it, and what is chosen on the card is set on it. */
  constructor(view) {
    this.view = view;
    this.cells = []; // { track, cells }: the table's cells, filled by readout
    this.charts = []; // the charts shown: the one chosen, or every trace where the runs record no shape
    this.moving = []; // what else follows the playhead: a comparison's difference and a sweep's chart (spatial_compare.js)
    this.sideNote = null;
    this.measureLine = null;
    this.nowLine = null;
    this.folds = new Set(); // the folds the visitor opened (fold): kept across the card's builds
    this.touched = new Set(); // the folds the visitor opened or closed: none is opened by itself again (fold)
    this.crowdChoices = []; // a population's choices, among the card's (populationControl)
    this.fieldWords = []; // the field's lines at the playhead and along a path, in its fold (fieldControl)
    this.choiceWords = []; // what the choices say, in view under them (choices)
    this.linked = null; // the last link to the view copied: { href, copied, time } (linkControl)
  }

  /**
   * The card's own part, made anew: the page puts it under the card's heading. The visitor's choices stand first,
   * together (`.sp-choices`), each a select with its words, or a checkbox where it is yes or no; the long words are
   * folded below them (`fold`), closed at first, each fold kept open or closed across the card's builds. What must stay
   * in view is never folded: a refused pick, a run that stopped or failed, a check under way or one that refused, a
   * fetch waited for, the opening's and the package's warnings, the camera's line, the experiment's standing (where a
   * demonstration says its numbers are invented), the line of a model that it is an illustration, and the unlisted
   * line the lens puts first (spatial.js, unlistedWords).
   */
  own() {
    const view = this.view, experiment = view.pkg?.experiment ?? {};
    this.moving = [];
    if (view.idle) {
      // No run is open: the runs to choose first, then the package's words, folded, and why nothing is shown.
      const judged = experiment.judgement?.judged ? `Judged: ${experiment.judgement.answer}` : "Not judged";
      const compare = this.comparisonParts();
      return h(
        "div",
        { class: "sp-controls" },
        ...this.refusedWords().map((words) => h("p", { class: "sp-refused", role: "status" }, words)),
        h("p", { class: "sp-refused sp-idle", role: "status" }, view.idle.words),
        this.choices(compare.choices, this.armChoice()),
        this.choiceWords.length ? h("div", { class: "sp-choice-words" }, ...this.choiceWords) : null,
        h("p", { class: "sp-standing sp-experiment-standing" }, `${experiment.status} · ${judged}`),
        view.idle.problems.length ? h("ul", { class: "sp-problems" }, ...view.idle.problems.slice(0, 12).map((problem) => h("li", {}, h("code", {}, problem.code), ` ${problem.says}`))) : null,
        ...this.openingFolds(experiment, view.hints?.section?.({ camera: false }) ?? null),
        this.fold("comparison", "The comparison", compare.words)
      );
    }
    if (view.failed) {
      return h(
        "div",
        { class: "sp-controls" },
        experiment.question ? h("p", { class: "sp-question" }, experiment.question) : null,
        h("p", { class: "sp-failed", role: "status" }, view.failed.words),
        view.failed.problems.length ? h("ul", { class: "sp-problems" }, ...view.failed.problems.slice(0, 12).map((problem) => h("li", {}, h("code", {}, problem.code), ` ${problem.says}`))) : null
      );
    }
    if (!view.built) return h("div", { class: "sp-controls" }, h("p", { class: "sp-standing" }, "Reading the experiment."), view.fetchLine?.line() ?? null);
    const judged = experiment.judgement?.judged ? `Judged: ${experiment.judgement.answer}` : "Not judged";
    this.sideNote = h("p", { class: "sp-side", role: "status", hidden: view.player.side !== "before" }, "Shown just before the event: the state the run had up to that time.");
    queueMicrotask(() => this.readout()); // its cells are filled once it stands
    // Each run's whole check (spatial_checks.js): being checked, with its progress written in place, or a run it refused
    // with the reader's codes, under the standing; a check ended sound below the values. Never said to be sound before
    // its check has ended.
    const checked = view.checks?.cardLines?.() ?? { top: [], foot: [] };
    // Made before the choices are put together: each sets what its fold below holds (the field's lines at the playhead,
    // a population's words, a comparison's words).
    const compare = this.comparisonParts(), field = this.fieldControl(), crowd = this.populationControl();
    const events = (view.player.run.events?.length ?? 0) + (view.player.run.intervals?.length ?? 0);
    // Where nothing is drawn, the traces are the view: in view under the choices (made before the values' fold's chart).
    const traces = view.traced ? this.traces() : null;
    return h(
      "div",
      { class: "sp-controls" },
      // What must be seen before anything is chosen, and is there only when something is wrong or waited for.
      ...this.completionRows(),
      view.fetchLine?.line() ?? null, // a fetch of the package's waited for, with its press (spatial_fetch.js)
      ...this.refusedWords().map((words) => h("p", { class: "sp-refused", role: "status" }, words)),
      ...view.openingWords().map((words) => h("p", { class: "sp-standing sp-opening", role: "status" }, words)),
      // The visitor's choices, in the order they are reached for most.
      this.choices(
        compare.choices,
        this.armChoice(),
        this.lineupChoice(),
        this.lookFrom(),
        field,
        this.colourControl(),
        this.drawnAs(),
        this.trailsControl(),
        this.exchangeControl(),
        this.pathControl(),
        this.followChoice(),
        this.crowdChoices,
        this.addressRefusals()
      ),
      // In view under the choices, so that the choices stand still whatever these say (a check that ends, a refusal that
      // comes): the traces where nothing is drawn, what the choices say (choices), the experiment's standing, each run's
      // check under way or one that refused under it (section 18.2), where the camera looks from, that the state shown is
      // the one just before an event, and measuring from a part chosen.
      traces,
      this.choiceWords.length ? h("div", { class: "sp-choice-words" }, ...this.choiceWords) : null,
      h("p", { class: "sp-standing sp-experiment-standing" }, `${experiment.status} · ${judged}`),
      ...checked.top,
      this.cameraWords(),
      this.linkControl(),
      this.sideNote,
      this.measureSection(),
      // The long words, folded: how the package asked to be first shown, and what of it was applied, left or kept by the
      // address (spatial_hints.js), in view instead where it could not be read or was dropped.
      ...this.openingFolds(experiment, view.hints?.section?.({ camera: false }) ?? null),
      this.fold("comparison", "The comparison", compare.words),
      this.fold("values", "Values at the time shown", this.table(), this.charting()),
      this.fold("field", "The field at the time shown", this.fieldWords),
      this.fold("population", crowd?.getAttribute("aria-label") ?? "The population", crowd),
      this.fold("events", `Events of the run (${events})`, this.events()),
      this.fold("check", "The run's check", checked.foot),
      // What the runs model and what made the package.
      this.fold("models", view.arms.length > 1 ? "What the runs model" : "What the run models", this.modelledControl())
    );
  }

  /**
   * A fold of the card's long words, by its id: a `details` closed at first, or as the visitor left it at the card's
   * last build; null where it would hold nothing. Opened, the values in it are written at once (readout).
   */
  fold(id, summary, ...content) {
    const { auto = false } = content[0] && !content[0].nodeType && !Array.isArray(content[0]) && typeof content[0] === "object" ? content.shift() : {};
    const items = content.flat(Infinity).filter(Boolean);
    if (!items.length) return null;
    // Opened by itself where what it holds was set (`auto`), until the visitor opens or closes it.
    if (auto && !this.touched.has(id)) this.folds.add(id);
    return h(
      "details",
      {
        class: `sp-fold sp-fold-${id}`,
        dataset: { fold: id },
        open: this.folds.has(id),
        ontoggle: (event) => {
          const open = event.currentTarget.open;
          if (open === this.folds.has(id)) return;
          this.touched.add(id);
          if (open) this.folds.add(id);
          else this.folds.delete(id);
          if (open) this.readout();
        },
      },
      h("summary", {}, summary),
      h("div", { class: "sp-fold-body" }, ...items)
    );
  }

  /**
   * The visitor's choices, together: each choice on one line where its words and its longest value it can take fit
   * there on a wide card (`sp-inline`), else its value under its words, the card's full width, so that the value taken
   * reads whole. On a phone every value stands under its words, and the card takes the phone's width (CHOICE_STYLES).
   */
  choices(...items) {
    // Marked for the column's foot (viewer.js, liftCards: nothing held there covers a choice).
    const group = h("div", { class: "sp-choices", role: "group", "aria-label": "What is shown", dataset: { choices: "" } }, ...items);
    // What the choices say (a refusal, the line that a model is an illustration, what the trails and the exchange hold, a
    // fallback, a level surface's why): in view just under the choices (own), so that every choice stands closer together
    // and none moves when one of these comes or goes.
    this.choiceWords = [...(group.children ?? [])].filter((child) => child.tagName === "P");
    for (const words of this.choiceWords) words.remove();
    for (const label of group.querySelectorAll?.("label.sp-choice") ?? []) {
      const select = label.querySelector("select"), words = label.firstElementChild?.textContent ?? "";
      if (!select) continue;
      const longest = Math.max(0, ...[...select.options].filter((option) => !option.disabled || option.selected).map((option) => (option.label || option.textContent).length));
      if (words.length + longest <= INLINE_CHARS) label.classList.add("sp-inline");
    }
    return group;
  }

  /**
   * The experiment's question, and how the package asked to be first shown, each folded; the latter in view instead
   * where its document could not be read or was dropped, or the address names an opening this viewer does not read.
   */
  openingFolds(experiment, hinted) {
    const words = this.view.hints?.words?.() ?? null, warned = Boolean(hinted && (words?.status !== "read" || words?.unknown));
    return [
      warned ? hinted : null,
      // The experiment's whole name (the card's head holds it to two lines: CHOICE_STYLES) and its question.
      this.fold("question", "The experiment and its question", this.view.name ? h("p", { class: "sp-title-whole" }, this.view.name) : null, this.subjectsWhole(), experiment.question ? h("p", { class: "sp-question" }, experiment.question) : null),
      warned ? null : this.fold("opening", "How the package opened", hinted),
    ];
  }

  /** The subjects' whole words, where the head holds their line to one row beside "Copy link" (linkHead). */
  subjectsWhole() {
    const view = this.view, words = view.subjectsWords?.();
    return words && !view.unlisted && view.onLink && view.built ? h("p", { class: "sp-subjects-whole" }, words) : null;
  }

  /**
   * The comparison's section (spatial_compare.js), parted: its choice, the visitor's choices of its repeats and of one
   * space, and its lines that say a pick is refused or that the runs shown are not its arms, among the choices; its own
   * words, its lines and a sweep's chart, folded.
   */
  comparisonParts() {
    const section = this.view.comparing.section(this);
    if (!section) return { choices: [], words: [] };
    const choices = [...section.children].filter((child) => child.matches?.(".sp-compare-choice, .sp-refused, .sp-repeats, .sp-space-choice"));
    for (const child of choices) child.remove();
    return { choices, words: section.children.length ? [section] : [] };
  }

  /** "Look from": the camera's places the package suggests, chosen as a press on one chose it (spatial_hints.js, choosePreset). */
  lookFrom() {
    const hints = this.view.hints;
    if (!hints?.words || hints.words()?.status !== "read") return null;
    const offered = hints.camera.offered(), chosen = hints.camera.chosen?.id ?? "";
    if (!offered.length) return null;
    const option = (item) => h("option", { value: item.id, selected: chosen === item.id, dataset: { preset: item.id }, label: item.preset.label, title: item.label }, item.label);
    return h(
      "label",
      { class: "sp-choice sp-look-from" },
      h("span", {}, "Look from"),
      h(
        "select",
        { class: "run-select", "aria-label": "Look from", onchange: (event) => event.target.value && hints.choosePreset(event.target.value) },
        chosen ? null : h("option", { value: "", selected: true, disabled: true, title: "Where the camera stands: no place the package suggests is chosen" }, "As it stands"),
        // Beside another run, each run's places in a group of its own, each shown by the preset's own label (its `label`), so
        // that the value taken reads whole; its words name the run too, as the offer does (presetsOf).
        ...(this.view.arms.length > 1
          ? this.view.arms.map((arm) => {
              const own = offered.filter((item) => item.arm === arm);
              return own.length ? h("optgroup", { label: arm.label }, ...own.map(option)) : null;
            })
          : offered.map(option))
      )
    );
  }

  /**
   * What the address asked of the view and could not be given (spatial_link.js): a part to keep in the middle that no run
   * shown declares, or that has no frame of its own, and runs the package has not; in view under the choices, until the
   * visitor chooses there.
   */
  addressRefusals() {
    const view = this.view;
    return [view.centreRefusal, view.runsRefusal].filter(Boolean).map((words) => h("p", { class: "sp-refused sp-address-refused", role: "status" }, words));
  }

  /**
   * "Copy link" (its whole words, "Copy a link to this view", its title and its name): the link to the view as it stands,
   * in the card's head, in view as the card opens (VIEWER_AND_PACKAGER.md, section 18.27): at the right end of the
   * unlisted line where there is one (spatial.js, unlistedWords), else of the subjects' line (src/ui/viewer.js, card's
   * `organismEnd`), which then holds its words to one row, their whole a press away in the first fold and as the line's
   * title; with neither, alone in the subjects' line's place. It adds no height above or among the choices. Null where the
   * page gives the view no address (a folder of this machine's has none), or before the runs are built.
   */
  linkHead() {
    const view = this.view;
    if (!view.onLink || !view.built) return null;
    return h("button", { type: "button", class: "pill-button sp-link-copy", title: "Copy a link to this view", "aria-label": "Copy a link to this view", onclick: () => this.copyLink() }, "Copy link");
  }

  /**
   * What a press of "Copy link" did, under the choices once it is pressed (linkHead, copyLink): copied or not, the link's
   * text to copy by hand (the page's address with the viewer's own opening and every choice stated outright, the time,
   * opened paused there, and the camera as it stands: spatial_link.js, linkWords; src/ui/viewer.js, linkAddress), and what
   * it cannot carry, folded under it. Nothing is written into the page's own address.
   */
  linkControl() {
    const view = this.view, linked = this.linked;
    this.linkSaid = null;
    if (!view.onLink || !linked) return null;
    const said = linked.copied === true ? "Copied" : linked.copied === false ? "Not copied: the page may not write to the clipboard here. Copy it from here" : "Copying";
    this.linkSaid = h(
      "div",
      { class: "sp-link", role: "status" },
      h("p", { class: "sp-standing sp-link-said" }, `${said}: a link to the view as it stood at ${seconds(linked.time)}, which opens these runs at that time, paused, the camera where it stood and every choice of the card, with nothing of the package's own suggestion.`),
      h("code", { class: "sp-link-href" }, linked.href),
      h("details", { class: "sp-link-leaves" }, h("summary", {}, "What the link does not carry"), h("ul", {}, ...LINK_LEAVES.map((item) => h("li", {}, item))))
    );
    return this.linkSaid;
  }

  /** Make the link to the view as it stands, and copy it; what the press did is brought into the column's view (linkControl). */
  copyLink() {
    const view = this.view, href = view.onLink?.();
    if (!href) return;
    const linked = (this.linked = { href, copied: null, time: view.player.time });
    const said = (copied) => {
      if (this.linked !== linked) return;
      linked.copied = copied;
      view.onChrome?.();
    };
    view.onChrome?.();
    // Where what the press did stands out of the window (under the choices, the column at its head), the column is brought
    // to it, its middle, clear of what is held at the column's foot.
    const shown = this.linkSaid, box = shown?.getBoundingClientRect?.(), tall = shown?.ownerDocument?.defaultView?.innerHeight ?? Infinity;
    if (box && (box.top < 0 || box.bottom > tall * 0.6)) shown.scrollIntoView({ block: "center" });
    try {
      const writing = globalThis.navigator?.clipboard?.writeText?.(href);
      if (writing?.then) writing.then(() => said(true), () => said(false));
      else said(false);
    } catch {
      said(false);
    }
  }

  /** Where the camera looks from, and what of it the visitor should know (a part let go for it), in view under the choices. */
  cameraWords() {
    const hints = this.view.hints;
    if (!hints?.words || hints.words()?.status !== "read" || !hints.camera.offered().length) return null;
    const said = hints.camera.words();
    return said ? h("p", { class: "sp-standing sp-hint-camera", role: "status" }, said) : null;
  }

  /**
   * Which runs are shown, where the package has more than two, or where no run is open: the first, and the one beside
   * it, or none. Any run may be put beside any other. A pick a check refused is no run, and is not offered as one: it
   * keeps its place in the card's words with its reason (refusedWords), in the comparison's lists of its cases and on a
   * sweep's axis (COMPARISONS.md, "What the view must never draw").
   */
  armChoice() {
    const view = this.view;
    if (view.runs.length <= 2 && !view.idle) return null;
    const choose = (k, id) => {
      const ids = view.arms.map((arm) => arm.run.id);
      ids[k] = id;
      const kept = ids.filter((item, n, all) => item && all.indexOf(item) === n);
      if (!kept.length) return;
      view.runsRefusal = null; // the visitor's own runs now, whatever the address asked
      view.setArms(kept);
      view.onAddress?.(); // the runs shown (`runs`: spatial_link.js)
    };
    return h(
      "div",
      { class: "sp-arms" },
      ...[0, 1].map((k) =>
        h(
          "label",
          { class: "sp-choice" },
          h("span", {}, k ? "Beside it" : "Run"),
          h(
            "select",
            { class: "run-select", "aria-label": k ? "Beside it" : "Run", onchange: (event) => choose(k, event.target.value) },
            ...(k ? [h("option", { value: "", selected: !view.arms[1] }, "Nothing")] : view.arms[0] ? [] : [h("option", { value: "", selected: true, disabled: true }, "Choose a run to show")]),
            ...view.runs.map((item) => h("option", { value: item.id, selected: view.arms[k]?.run === item }, item.label))
          )
        )
      )
    );
  }

  /**
   * Lining the two runs up at an event (section 13.3), offered only where both have an exact event of one kind; where
   * there are several of it, each is offered, the first of each run with the first, and so on. Chosen, the card says
   * the offset of each run and its basis, and where each run is read at the playhead.
   */
  lineupChoice() {
    const view = this.view, choices = view.lineups(), chosen = view.lining.choice?.id ?? "";
    this.nowLine = null;
    if (!choices.length) return null;
    const nth = (n) => ["first", "second", "third", "fourth", "fifth"][n] ?? `number ${n + 1}`;
    const option = (choice) => h("option", { value: choice.id, selected: chosen === choice.id }, `${[...new Set(choice.events.map(eventName))].join(" / ")}${choice.of > 1 ? `, the ${nth(choice.n)} of its kind` : ""} (${choice.events.map((event) => seconds(event.time)).join(" and ")})`);
    const words = lineupWords(view.lining, view.arms);
    if (words) this.nowLine = h("p", { class: "sp-lineup-now", role: "status" });
    return [
      h("label", { class: "sp-choice sp-lineup" }, h("span", {}, "Line the runs up"), h("select", { class: "run-select", "aria-label": "Line the runs up", onchange: (event) => view.setLineup(event.target.value || null) }, h("option", { value: "", selected: !chosen }, "At equal time from each run's start"), ...choices.map(option))),
      words ? h("p", { class: "sp-lineup-words" }, words) : null,
      this.nowLine,
    ];
  }

  /**
   * "Drawn as": the runs' own recorded shapes, as every package opens, or one of the viewer's body models that fits
   * the runs shown (src/lenses/spatial_body.js; decision 15). A model that does not fit is listed, not offered, with
   * the reason; one asked for by the page's address that does not fit says so under the control. Runs with no body at
   * all are given no control, and only the words of a model the address asked for in vain.
   */
  drawnAs() {
    const view = this.view, choices = view.bodies.choices();
    const refused = view.bodies.refusal ? h("p", { class: "sp-refused", role: "status" }, view.bodies.refusal) : null;
    if (!choices.length) return refused;
    // Each model by its species' short name, as the legend's key names it, so that the value taken reads whole on the
    // card; its whole name is the option's title, and the legend's note says it.
    const short = (choice) => view.bodies.all?.().find((one) => one.id === choice.id)?.params?.species?.label ?? choice.label;
    return [h(
      "label",
      { class: "sp-choice sp-drawn" },
      h("span", {}, "Drawn as"),
      h(
        "select",
        { class: "run-select", "aria-label": "Drawn as", onchange: (event) => view.setBody(event.target.value || null) },
        h("option", { value: "", selected: !view.bodies.id }, `The run's own recorded shapes`),
        ...choices.map((choice) => h("option", { value: choice.id, selected: view.bodies.id === choice.id, disabled: !choice.offered, title: choice.why ? `This run cannot be drawn with it: ${choice.why}.` : `The viewer's model of ${choice.label}: an illustration of the form, not recorded by the run` }, `The viewer's model of ${short(choice)}${choice.offered ? "" : ": does not fit this run"}`))
      )
    ), this.threadsControl(), view.bodies.id ? h("p", { class: "sp-drawn-says" }, "An illustration, moved by the run's recorded pose and angles. The legend says what is the run's.") : null, refused];
  }

  /**
   * "Threads", while a model is drawn (section 19.7): as their motors turn (each thread in its form, a bundle by rule: the
   * picture's own, the standard where the species' file gives the forms) or rigid, as the run turns them (the one helix of
   * before). Where the file gives no forms, the card says so and offers nothing.
   */
  threadsControl() {
    const view = this.view, threads = view.bodies.threadsOf?.();
    if (!threads) return null;
    if (!threads.given) return h("p", { class: "sp-threads-says" }, `Threads: rigid: ${threads.why}.`);
    return h(
      "label",
      { class: "sp-choice sp-threads" },
      h("span", {}, "Threads"),
      h(
        "select",
        { class: "run-select", "aria-label": "Threads", onchange: (event) => view.setThreads(event.target.value) },
        h("option", { value: "forms", selected: threads.mode === "forms", title: "Each thread in the form its motor's recorded turning calls for, and the threads whose motors turn the way the species swims in a bundle behind the body: the picture's own, from the species' file" }, "As their motors turn"),
        h("option", { value: "rigid", selected: threads.mode === "rigid", title: "Each thread the one rigid helix of before, turned by its part's recorded angle" }, "Rigid")
      )
    );
  }

  /**
   * "Path": the path of a part through the run's saved places (src/lenses/spatial_path.js): none, as every package
   * opens; so far, up to the playhead; or whole. Where more than one part has a recorded place in the world, whose.
   * A path asked for by the page's address that cannot be drawn says so under the control.
   */
  pathControl() {
    const view = this.view, paths = view.paths, entities = paths.entities();
    const refused = paths.refusal ? h("p", { class: "sp-refused", role: "status" }, paths.refusal) : null;
    if (!entities.length || view.traced) return refused;
    const label = entities.find((entity) => entity.id === paths.entity)?.label ?? "";
    // What could not be read of a path (its places, or the values of the quantity that would colour it), in words.
    const unread = paths.notes().map((words) => h("p", { class: "sp-refused sp-path-unread", role: "status" }, words));
    return [
      h(
        "label",
        { class: "sp-choice sp-path" },
        h("span", {}, "Path"),
        h(
          "select",
          { class: "run-select", "aria-label": "Path", "aria-busy": paths.busy ? "true" : null, onchange: (event) => view.setPath(event.target.value || null, paths.entity) },
          h("option", { value: "", selected: !paths.mode }, "None"),
          h("option", { value: "sofar", selected: paths.mode === "sofar", title: "The saved places up to the playhead, joined" }, "So far"),
          h("option", { value: "whole", selected: paths.mode === "whole", title: "Every saved place, joined: the part still to come fainter" }, "Whole")
        )
      ),
      paths.mode && entities.length > 1
        ? h("label", { class: "sp-choice sp-path-of" }, h("span", {}, "Path of"), h("select", { class: "run-select", "aria-label": "Path of", onchange: (event) => view.setPath(paths.mode, event.target.value) }, ...entities.map((entity) => h("option", { value: entity.id, selected: paths.entity === entity.id }, entity.label))))
        : null,
      paths.mode ? h("p", { class: "sp-drawn-says sp-path-says" }, `The saved places of ${label}, joined straight from each to the next. The legend says how it is read.`) : null,
      // Two presses: the whole path in the picture, and back to the body. The one the picture stands at is marked.
      paths.mode
        ? h(
            "div",
            { class: "sp-path-views", role: "group", "aria-label": "Where the picture stands on the path" },
            h("button", { class: "pill-button sp-path-whole", type: "button", "aria-pressed": String(view.pathView() === "whole"), onclick: () => view.seePath("whole") }, "See the whole path"),
            h("button", { class: "pill-button sp-path-body", type: "button", "aria-pressed": String(view.pathView() === "body"), onclick: () => view.seePath("body") }, "Back to the body")
          )
        : null,
      ...unread,
      refused,
    ];
  }

  /**
   * "Colour by": nothing (the picture's own tones), or a quantity the runs shown record on drawn parts or on a drawn
   * curve's points. One that cannot colour the picture is listed, not offered, with the reason (rule 5). A quantity that
   * lists members colours the picture by one of them at a time: chosen, a second control offers its members by label.
   */
  colourControl() {
    const view = this.view, choices = view.colourChoices();
    if (!choices.length) return null;
    const words = (choice) => `${choice.label}${choice.unit ? ` (${choice.unit})` : ""}${choice.offered ? "" : `: ${choice.why}`}`;
    const refused = view.colourRefusal ? h("p", { class: "sp-refused", role: "status" }, view.colourRefusal) : null;
    const members = view.colourChoice ? choices.find((choice) => choice.id === view.colourChoice)?.members : null;
    return [h(
      "label",
      { class: "sp-choice sp-colour" },
      h("span", {}, "Colour by"),
      h(
        "select",
        { class: "run-select", "aria-label": "Colour by", "aria-busy": view.reading ? "true" : null, onchange: (event) => (view.setColour(event.target.value), view.onAddress?.()) },
        h("option", { value: "", selected: !view.colourChoice }, "Nothing"),
        ...choices.map((choice) => h("option", { value: choice.id, selected: view.colourChoice === choice.id, disabled: !choice.offered, title: choice.why || choice.label }, words(choice)))
      )
    ), members ? this.memberChoice(view.colourChoice, "Colour by the member", "sp-colour-member") : null, refused];
  }

  /**
   * "Field", beside "Colour by": a field the runs give by a rule (src/lenses/spatial_field.js), by its label with its
   * unit, or none, as every package opens. Shown, the card says what each arm's field is at the playhead (its epoch,
   * its rule's form and numbers, its origin: filled by `readout`), how it is drawn (a slice, a level surface, or both),
   * where the slice stands and how it is turned, the level surface's value, the scale's ends (the rule's own, or set by
   * hand, as a chart's), and in one space whose field is drawn.
   */
  /**
   * Every body's trail of the kind of the part chosen (spatial_trails.js): none, the last stretch before the playhead (as
   * long as the exchange's stretch), so far, or the whole run's; and what they hold, in words.
   */
  trailsControl() {
    const view = this.view, trails = view.trails, chosen = view.chosenPart() ?? trails.entity;
    const refused = trails.refusal ? h("p", { class: "sp-refused", role: "status" }, trails.refusal) : null;
    if (view.traced || (!chosen && !trails.mode)) return refused;
    const run = view.arms[0]?.run, label = chosen && run ? partLabel(run, chosen) : "";
    const select = h(
      "select",
      { class: "run-select", "aria-label": "Trails", "aria-busy": trails.busy ? "true" : null, onchange: (event) => view.setTrails(event.target.value || null, chosen) },
      h("option", { value: "", selected: !trails.mode }, "None"),
      h("option", { value: "last", selected: trails.mode === "last", title: "Every body's saved places over the last stretch before the playhead, joined" }, `The last ${number(trails.lengthOf())} s`),
      h("option", { value: "sofar", selected: trails.mode === "sofar", title: "Every body's saved places up to the playhead, joined" }, "So far"),
      h("option", { value: "whole", selected: trails.mode === "whole", title: "Every body's saved places over the whole run, joined" }, "The whole run")
    );
    const words = trails.words();
    return [refused, h("label", { class: "sp-choice sp-trails", title: "Every body's trail of the kind of the part chosen" }, h("span", {}, `Trails${label ? ` (${label})` : ""}`), select), ...hintNotes(trails.hinted, "sp-hint-trails"), words ? h("p", { class: "sp-drawn-says sp-trails-says", role: "status" }, words) : null];
  }

  /**
   * What the bodies took from a field and gave to it (spatial_exchange.js): which exchange, over which stretch (the whole
   * run so far, or the last stretch before the playhead, its length in seconds), whose (every body together, or one body's
   * own share), the member of a field that lists members, and what the marks show now, in words.
   */
  exchangeControl() {
    const view = this.view, ex = view.exchanges, offered = ex.offered();
    const refused = ex.refusal ? h("p", { class: "sp-refused", role: "status" }, ex.refusal) : null;
    // Offered where no shape is drawn too (a medium and what bodies with no place took from it): the marks are drawn.
    if (!offered.length) return refused;
    const chosen = offered.find((item) => item.id === ex.id) ?? null;
    const out = [
      refused,
      h(
        "label",
        { class: "sp-choice sp-exchange" },
        h("span", {}, "What moved"),
        h("select", { class: "run-select", "aria-label": "What moved", "aria-busy": ex.busy ? "true" : null, onchange: (event) => view.setExchange(event.target.value || null) }, h("option", { value: "", selected: !chosen }, "Nothing"), ...offered.map((item) => h("option", { value: item.id, selected: item.id === ex.id }, item.label)))
      ),
    ];
    if (!chosen) return out;
    out.push(...hintNotes(ex.hinted?.id === ex.id ? ex.hinted : null, "sp-hint-exchange"));
    // Its stretch, whose and its member: a small fold under the choice, as the field's settings (fieldControl), opened by
    // itself where the address (or the visitor, before) set one of them.
    const settings = [];
    settings.push(h("label", { class: "sp-choice sp-exchange-stretch" }, h("span", {}, "Over"), h("select", { class: "run-select", "aria-label": "Over", onchange: (event) => view.setExchangeWay({ stretch: event.target.value }) }, h("option", { value: "sofar", selected: ex.stretch === "sofar" }, "The whole run so far"), h("option", { value: "last", selected: ex.stretch === "last", title: "The last stretch before the playhead" }, "The last stretch"))));
    if (ex.stretch === "last") settings.push(h("label", { class: "sp-choice sp-exchange-last" }, h("span", {}, "Its length, s"), h("input", { class: "sp-exchange-length", type: "number", min: "0", step: "any", value: String(ex.lengthOf()), "aria-label": "The stretch's length in seconds", onchange: (event) => Number(event.target.value) > 0 && view.setExchangeWay({ length: Number(event.target.value) }) })));
    // Whose: every body together, or one body's own share: each body listed where there are few, else the one chosen.
    const home = view.arms.find((arm) => ex.trackOf(arm))?.run ?? view.arms[0]?.run, named = view.selected ? parseId(view.selected) : null;
    const picked = named?.entityId && ex.trackOf(view.arms.find((arm) => arm.run.id === named.runId) ?? {}) && exchangesWith(ex.trackOf(view.arms.find((arm) => arm.run.id === named.runId)), named.entityId) ? named.entityId : null;
    const listed = chosen.bodies && chosen.bodies.length <= 64 ? chosen.bodies : [...new Set([ex.whose, picked].filter(Boolean))];
    const whose = h("select", { class: "run-select", "aria-label": "Whose", onchange: (event) => view.setExchangeWay({ whose: event.target.value || null }) }, h("option", { value: "", selected: !ex.whose }, "Every body together"), ...listed.map((id) => h("option", { value: id, selected: ex.whose === id }, `${partLabel(home, id)}: its own share`)));
    settings.push(h("label", { class: "sp-choice sp-exchange-whose" }, h("span", {}, "Whose"), whose));
    const members = home?.fields.get(chosen.field)?.quantity?.members ?? [];
    if (members.length) settings.push(h("label", { class: "sp-choice sp-exchange-member" }, h("span", {}, "Member"), h("select", { class: "run-select", "aria-label": "Member moved", onchange: (event) => view.setExchangeWay({ member: event.target.value }) }, ...members.map((member, k) => h("option", { value: member.member_id, selected: ex.member ? ex.member === member.member_id : k === 0 }, member.label ?? member.member_id)))));
    out.push(this.fold("exchange-settings", "Its stretch and whose", { auto: ex.stretch === "last" || Boolean(ex.whose) || Boolean(ex.member) }, ...settings));
    // What the marks show now: its text itself is handed on, so that it is written in place as the marks change (sayTotals), as
    // sayIn writes the card's other words, at each frame while a run plays.
    const now = document.createTextNode(ex.nowWords());
    ex.nowElement = now;
    out.push(h("p", { class: "sp-exchange-now", role: "status" }, now));
    return out;
  }

  fieldControl() {
    const view = this.view, fields = view.fields, offered = fields.offered();
    this.fieldLines = [];
    this.fieldCharts = []; // the field along a body's path: its chart's cursor moved with the others'
    this.fieldWords = []; // the field's fold (own): nothing where no field is shown
    const refused = fields.refusal ? h("p", { class: "sp-refused sp-field-refused", role: "status" }, fields.refusal) : null;
    if (!offered.length) return refused;
    const unitWords = (unit) => (unit && unit !== "1" ? unit : "no unit");
    const choose = h(
      "label",
      { class: "sp-choice sp-field" },
      h("span", {}, "Field"),
      h(
        "select",
        { class: "run-select", "aria-label": "Field", onchange: (event) => view.setField(event.target.value || null) },
        h("option", { value: "", selected: !fields.id }, "None"),
        ...offered.map((item) => h("option", { value: item.id, selected: fields.id === item.id, title: `Given ${item.arms.some((field) => field?.epochs.some((epoch) => epoch.grid)) ? (item.arms.some((field) => field?.epochs.some((epoch) => epoch.rule)) ? "by a rule and on a grid" : "on a grid") : "by a rule"} in ${item.arms.filter(Boolean).length === view.arms.length ? (view.arms.length > 1 ? "both runs" : "the run") : view.arms.filter((arm, k) => item.arms[k]).map((arm) => arm.label).join(", ")}` }, `${item.label} (${unitWords(item.unit)})`))
      )
    );
    if (!fields.id) return [choose, refused];
    const item = offered.find((one) => one.id === fields.id), unit = view.arms[0]?.run.view.coordinates.length_unit ?? "";
    const gridded = fields.gridded(), first = view.arms.map((arm) => fields.fieldOf(arm)).find(Boolean);
    // What each arm's field is at the playhead: filled by readout, as the time moves through its epochs.
    this.fieldLines = view.arms.map((arm) => ({ arm, line: h("p", { class: "sp-field-now", role: "status" }), level: h("p", { class: "sp-field-now sp-field-level-why", role: "status", hidden: true }) }));
    // Each way a checkbox, since the ways are drawn together as the visitor chooses; the last way drawn cannot be let go
    // (the field is drawn one way at least: setFieldDrawn keeps it), so its box is not offered to be cleared.
    const pressed = (name, label) => {
      const on = fields.drawn.has(name), last = on && fields.drawn.size === 1;
      return h("label", { class: "sp-check-choice", title: last ? "The field is drawn one way at least: choose another way to let this one go" : null }, h("input", { type: "checkbox", class: `sp-field-${name}`, checked: on, disabled: last, onchange: (event) => view.setFieldDrawn(name, event.target.checked) }), h("span", {}, label));
    };
    const slider = (label, cls, { min, max, step, value, words, set }) => {
      const output = h("output", {}, words(value));
      return h(
        "label",
        { class: `sp-field-slider ${cls}` },
        h("span", {}, label),
        h("input", { type: "range", min: String(min), max: String(max), step: String(step), value: String(value), "aria-label": label, oninput: (event) => ((output.textContent = words(Number(event.target.value))), set(Number(event.target.value), false)), onchange: (event) => set(Number(event.target.value), true) }),
        output
      );
    };
    const span = fields.span(), at = fields.sliceAt(), axis = ["x", "y", "z"][fields.axis];
    const slice = fields.drawn.has("slice") && span
      ? [
          h("label", { class: "sp-choice sp-field-across" }, h("span", {}, "Across"), h("select", { class: "run-select", "aria-label": "Slice across", onchange: (event) => view.moveSlice({ axis: Number(event.target.value) }) }, ...["x", "y", "z"].map((name, n) => h("option", { value: String(n), selected: fields.axis === n }, `${name}: a plane square across ${name}`)))),
          slider("Place", "sp-field-at", { min: span[0], max: span[1], step: (span[1] - span[0]) / 400 || 1, value: Math.min(span[1], Math.max(span[0], at)), words: (value) => `${axis} = ${number(value)} ${unit}`, set: (value, settled) => view.moveSlice({ at: value }, settled) }),
          slider("Turn", "sp-field-turn", { min: -MOST_TURN, max: MOST_TURN, step: 1, value: fields.turn, words: (value) => `${value}°`, set: (value, settled) => view.moveSlice({ turn: value }, settled) }),
        ]
      : [];
    const ends = hasEnds(fields.found) ? [fields.found.low, fields.found.high] : null, scale = fields.ends ?? ends;
    const level = fields.drawn.has("level") && scale
      ? [slider("Level", "sp-field-value", { min: scale[0], max: scale[1], step: (scale[1] - scale[0]) / 400 || 1, value: Math.min(scale[1], Math.max(scale[0], fields.value ?? fields.middle())), words: (value) => `${number(value)}${item.unit && item.unit !== "1" ? ` ${item.unit}` : ""}`, set: (value, settled) => view.setFieldValue(value, settled) }), ...this.fieldLines.map(({ level: line }) => line)]
      : [];
    // The scale's ends: the rule's own over the region in sight, or two numbers set by hand, as a chart's scale is set.
    const setEnds = (box) => view.setFieldEnds([Number(box.querySelector(".sp-field-least").value), Number(box.querySelector(".sp-field-most").value)]);
    const endsBox = h(
      "div",
      { class: "sp-field-ends" },
      h("label", {}, h("span", {}, "Scale "), h("select", { class: "run-select", "aria-label": "Scale of the field", onchange: (event) => view.setFieldEnds(event.target.value === "set" && ends ? [ends[0], ends[1] > ends[0] ? ends[1] : ends[0] + 1] : null) }, h("option", { value: "", selected: !fields.ends, title: gridded ? "From the saved values at level 0" : "From the rule's own numbers" }, gridded ? "Saved values at level 0" : "From the rule's own numbers"), h("option", { value: "set", selected: Boolean(fields.ends) }, "Set by hand"))),
      ...(fields.ends
        ? [
            h("label", {}, h("span", {}, "Least "), h("input", { class: "sp-field-least", type: "number", step: "any", value: String(fields.ends[0]), "aria-label": "Least of the field's scale", onchange: (event) => setEnds(event.target.closest(".sp-field-ends")) })),
            h("label", {}, h("span", {}, "Greatest "), h("input", { class: "sp-field-most", type: "number", step: "any", value: String(fields.ends[1]), "aria-label": "Greatest of the field's scale", onchange: (event) => setEnds(event.target.closest(".sp-field-ends")) })),
          ]
        : [])
    );
    // A field on a grid: a volume's opacity (the picture's own, the visitor's), the level read (by size and budget, or the
    // visitor's), and the member drawn of a field that lists members.
    // Its range about the view's own opacity (two over the box's thinnest side): as it was where that is a thousandth or
    // more of the run's length unit; below, from a twentieth of it to fifty times, in twentieths (a chamber of microns in nm).
    const own = gridded && fields.drawn.has("volume") ? fields.opacityFor(first) : 0.1, fine = own < 0.002;
    const opacity = gridded && fields.drawn.has("volume") ? [slider("Opacity", "sp-field-opacity", { min: fine ? own / 20 : 0.001, max: fine ? own * 50 : 0.5, step: fine ? own / 20 : 0.001, value: fields.opacity ?? own, words: (value) => `${number(value)} each ${unit}: the picture's own`, set: (value, settled) => view.setFieldOpacity(value, settled) })] : [];
    // The water's power (section 20.10): how opaque it is by its level, the view's own by how the field starts (the opening
    // rule: full, as a ramp or as a patch, once its first saved row is read), or the visitor's.
    const opening = view.arms.map((arm) => fields.of(arm)?.opening).find((one) => one?.status === "read") ?? null;
    const starts = { full: "full", ramp: "as a ramp", patch: "as a patch", nothing: "at nothing" }[opening?.starts] ?? null;
    const eating = fields.way === "eaten" && fields.eatenOffered();
    const power = gridded && fields.drawn.has("volume") && !eating
      ? h("label", { class: "sp-choice sp-field-power" }, h("span", {}, "Water"), h("select", { class: "run-select", "aria-label": "How opaque the water is by its level", onchange: (event) => view.setFieldPower(event.target.value === "" ? null : Number(event.target.value)) }, h("option", { value: "", selected: fields.power === null, title: `By how the field starts: the view's own${starts ? ` (it starts ${starts})` : ""}` }, `The view's own${starts ? `, ${starts}` : ""}`), ...[4, 2, 1, 0].map((p) => h("option", { value: String(p), selected: fields.power === p, title: p === 0 ? "Even: every value as opaque" : `As its level to the power ${p}` }, p === 0 ? "Even" : `Level to the power ${p}`))))
      : null;
    // How the volume is drawn (sections 20.10, 20.11): water that clears, or Eaten, as recorded, where the run records the
    // field's exchange; Eaten's stretch: the last seconds before the playhead (its length the visitor's), or the whole run so far.
    const way = gridded && fields.drawn.has("volume") && fields.eatenOffered()
      ? h("label", { class: "sp-choice sp-field-way" }, h("span", {}, "Volume"), h("select", { class: "run-select", "aria-label": "How the volume is drawn", onchange: (event) => view.setFieldWay(event.target.value) }, h("option", { value: "water", selected: !eating, title: "Water that clears: the field's level" }, "Water that clears"), h("option", { value: "eaten", selected: eating, title: "Eaten, as recorded: the bodies' uptake" }, "Eaten, as recorded")))
      : null;
    const stretch = eating
      ? h(
          "div",
          { class: "sp-field-stretch" },
          h("label", { class: "sp-choice" }, h("span", {}, "Over"), h("select", { class: "run-select", "aria-label": "Eaten over", onchange: (event) => view.setFieldWay("eaten", { stretch: event.target.value }) }, h("option", { value: "last", selected: fields.eatStretch !== "all", title: "The last seconds before the playhead" }, "The last seconds"), h("option", { value: "all", selected: fields.eatStretch === "all" }, "The whole run so far"))),
          fields.eatStretch !== "all" ? h("label", { class: "sp-choice" }, h("span", {}, "Seconds"), h("input", { class: "sp-field-last", type: "number", min: "0.1", step: "any", value: String(fields.eatLength ?? EATEN.length), "aria-label": "The last seconds", onchange: (event) => view.setFieldWay("eaten", { length: Number(event.target.value) }) })) : null
        )
      : null;
    const factors = gridded ? [...new Set(view.arms.flatMap((arm) => fields.of(arm)?.source.factors ?? []))] : [];
    const levelRead = factors.length > 1 ? h("label", { class: "sp-choice sp-field-factor" }, h("span", {}, "Level read"), h("select", { class: "run-select", "aria-label": "Level read", onchange: (event) => view.setFieldFactor(event.target.value ? Number(event.target.value) : null) }, h("option", { value: "", selected: fields.factor === null, title: "By the picture's size and the reader's budget" }, "By size and budget"), ...factors.map((factor, k) => h("option", { value: String(factor), selected: fields.factor === factor }, k ? `Level ${k}: the packager's, factor ${factor}` : "Level 0: as saved")))) : null;
    const members = first?.quantity?.members ?? [];
    const member = members.length ? h("label", { class: "sp-choice sp-field-member" }, h("span", {}, "Member"), h("select", { class: "run-select", "aria-label": "Member of the field", onchange: (event) => view.setFieldMember(event.target.value) }, ...members.map((one, k) => h("option", { value: one.member_id, selected: (fields.member ?? members[0].member_id) === one.member_id }, one.label ?? one.member_id)))) : null;
    const along = gridded ? this.fieldAlong(first) : null;
    // A grid of cells drawn as a slice or a volume: how between the cells' middles (section 19.11), the picture's own
    // smooth way or each cell its own value, as saved; a press gives the reader's own value either way.
    const celled = gridded && (fields.drawn.has("slice") || fields.drawn.has("volume")) && view.arms.some((arm) => fields.fieldOf(arm)?.epochs.some((epoch) => epoch.grid?.values_at === "cell"));
    const between = celled ? h("label", { class: "sp-choice sp-field-between" }, h("span", {}, "Between cells"), h("select", { class: "run-select", "aria-label": "Between cells", onchange: (event) => view.setFieldBetween(event.target.value) }, h("option", { value: "smooth", selected: (fields.between ?? "smooth") === "smooth", title: "Smoothly between the cells' middles: the picture's own" }, "Smooth: the picture's own"), h("option", { value: "cells", selected: fields.between === "cells", title: "Each cell its own value, as saved" }, "Each cell as saved"))) : null;
    // In one space one run's field is drawn at a time: whose.
    const stating = view.arms.filter((arm) => arm.run.fields?.has(fields.id));
    const whose = view.comparing?.overlaid && stating.length > 1 ? h("label", { class: "sp-choice sp-field-of" }, h("span", {}, "Field of"), h("select", { class: "run-select", "aria-label": "Field of", onchange: (event) => view.setFieldOf(event.target.value) }, ...stating.map((arm) => h("option", { value: arm.run.id, selected: fields.ofRun() === arm.run.id }, arm.label)))) : null;
    // What each arm's field is at the playhead, and the field along a body's path: the field's fold (own), below the choices.
    this.fieldWords = [...this.fieldLines.flatMap(({ arm, line }) => [...(view.arms.length > 1 ? [h("p", { class: `sp-field-now sp-arm-${arm.k}` }, arm.label)] : []), line]), along];
    return [
      choose,
      ...hintNotes(fields.hinted?.id === fields.id ? fields.hinted : null, "sp-hint-field"),
      // An arm whose field cannot take a way chosen draws the viewer's default for it, said here in the reader's words.
      ...view.arms.map((arm) => {
        const fallback = fields.fallbackOf(arm);
        return fallback ? h("p", { class: "sp-standing sp-field-fallback", role: "status" }, `${view.arms.length > 1 ? `In “${arm.label}”, t` : "T"}${fallback.slice(1)}.`) : null;
      }),
      h("div", { class: "sp-field-drawn sp-ways", role: "group", "aria-label": "How the field is drawn" }, pressed("slice", "Slice"), pressed("level", "Level surface"), gridded && fields.volumeOffered() ? pressed("volume", "Volume") : null),
      member,
      ...slice,
      ...level,
      way,
      // Eaten's stretch, and the field's finer settings, each in a small fold under its choice, closed at first and opened
      // by itself where the address (or the visitor, before) set one of them, so that a link shows what it set.
      this.fold("field-eaten", "Eaten's stretch", { auto: fields.eatStretch === "all" || fields.eatLength !== null }, stretch),
      this.fold("field-settings", "The field's settings", { auto: fields.opacity !== null || fields.power !== null || fields.between !== null || fields.factor !== null || fields.ends !== null }, ...opacity, power, between, levelRead, endsBox),
      whose,
      refused,
    ];
  }

  /**
   * A field on a grid along a chosen body's path (spatial_field_path.js): where the run recorded what the body met (a
   * quantity sampled from the field that lists it), a press charts that on the workbench, as recorded; where it did not,
   * a press works it out here, at the field's saved times, from the field at level 0 and the body's recorded places, as a
   * chart of the card's own under the field, said to be the viewer's working out, never among the recorded series.
   */
  fieldAlong(field) {
    const view = this.view, fields = view.fields, named = view.selected ? parseId(view.selected) : null;
    const arm = named ? view.arms.find((one) => one.run.id === named.runId) : null, entity = arm && named.entityId ? arm.run.entities.get(named.entityId) : null;
    const chosen = fields.along ? view.arms.map((one) => ({ arm: one, entity: one.run.entities.get(fields.along) })).find((item) => item.entity) : null;
    const box = h("div", { class: "sp-field-along" });
    if (entity && fields.of(arm) && !view.inspector.find(view.selected)?.place?.(view.readAt(arm).time, "at")?.none) {
      const recorded = recordedAlong(arm.run, field.field_id, entity.id);
      box.append(
        recorded
          ? h("button", { type: "button", class: "pill-button sp-field-along-recorded", onclick: () => (view.workbench.add({ kind: "line", series: [{ track_id: recorded.id, entity_id: entity.id, member_id: null, worked: null }] }), view.workbench.open || view.workbench.toggle(true)) }, `Chart ${recorded.label.toLowerCase()} for ${entity.label}, as recorded`)
          : h("button", { type: "button", class: "pill-button sp-field-along-worked", "aria-pressed": String(fields.along === entity.id), onclick: () => view.setFieldAlong(fields.along === entity.id ? null : entity.id) }, `The field along ${entity.label}'s path: worked out by the viewer`)
      );
    }
    const kept = chosen ? recordedAlong(chosen.arm.run, field.field_id, chosen.entity.id) : null;
    if (kept) box.append(h("p", { class: "sp-field-now sp-field-along-says", role: "status" }, `The run records what ${chosen.entity.label} met (${kept.label}): it is charted as recorded, and nothing is worked out for it.`));
    else if (chosen) {
      const { arm: home, entity: body } = chosen, unit = field.quantity?.unit ?? "1";
      const worked = (fields.alongRead ??= new Map()), key = `${home.run.id}|${field.field_id}|${body.id}|${fields.member}`;
      if (!worked.has(key)) worked.set(key, workedAlong(view, home, field, body.id));
      const members = field.quantity?.members ?? [], one = members.length ? (members.find((item) => item.member_id === fields.member) ?? members[0]) : null, named = one ? `${field.label} (${one.label ?? one.member_id})` : field.label;
      const notes = [`Worked out by the viewer, not recorded: ${named} at level 0 at ${body.label}'s recorded place, at each of the field's saved times, with no value between them.`];
      const track = { id: `field-along:${field.field_id}`, label: `${named} along ${body.label}'s path`, unit, categories: null, members: null, declared: { quantity: { meaning: notes[0] } } };
      const series = { read: () => worked.get(key).then((found) => found.series ?? { runId: home.run.id, trackId: track.id, entity: body.id, place: -1, n: 0, t: new Float64Array(0), v: new Float64Array(0), ok: null, segs: new Int32Array([0]), limits: new Uint8Array(0), policies: [], held: false, sampleOnly: true, note: found.why }) };
      const chart = new SpatialChart({ track, runs: [home.run], series, player: view.player, seek: (time) => view.seek(time), notes, dark: Boolean(view.stage?.palette?.dark) });
      const said = h("p", { class: "sp-field-now sp-field-along-says", role: "status", hidden: true });
      worked.get(key).then((found) => {
        if (found.stopped === null || found.stopped === undefined) return;
        said.textContent = `Not worked out from ${number(found.stopped)} s on: the bricks its places need there would pass the reader's budget of ${BUDGET_MIB} MiB.`;
        said.hidden = false;
      });
      this.fieldCharts.push(chart);
      box.append(h("figure", { class: "sp-field-along-chart", "aria-label": `${track.label}: worked out by the viewer, not recorded` }, chart.element, said));
    }
    return box.childNodes.length ? box : null;
  }

  /**
   * What the runs shown model (MODELLED_PARTS.md, "Three ways to reach it, and a list"): each physical approximation by
   * its label (else its id), with what it applies to in words and counts in each run shown (an entry one run alone states
   * is said to be its alone, never the other's; a run whose label of an id differs says its own); a press opens its card
   * and marks in the scene what it applies to. Two runs of a comparison of the kind `models` are listed as the reader
   * pairs them (spatial_inspector.js, pairingFor). And what made the package, as the reader reads the manifest's
   * `provenance.source` (ReplayPackage.source), where it has one of the recorder's three forms.
   */
  modelledControl() {
    const view = this.view, pairing = view.inspector?.pairingFor?.() ?? null, list = listOf(view.arms, pairing), made = sourceWords(view.pkg?.source?.() ?? null);
    if (!list.length && !made) return null;
    const two = view.arms.length > 1;
    const items = list.map(({ id, name, sides, names, words }) => {
      const first = sides.find((side) => side.entry);
      const said = sides.map((side, k) => (two ? `${side.arm.label}: ${words[k] ? `${names[k] !== name ? `“${names[k]}”, ` : ""}${words[k]}` : "states none of this id"}` : words[k])).join(" · ");
      return h("li", { dataset: { entry: id } }, h("button", { type: "button", class: "link-button sp-models-open", dataset: { target: entryCardId(first.arm.run.id, id) }, onclick: (event) => emit(event.currentTarget, "cells-select", { id: entryCardId(first.arm.run.id, id) }) }, name), h("span", { class: "sp-models-words" }, ` · ${said}`));
    });
    return h(
      "section",
      { class: "sp-models", "aria-label": "What the run models", dataset: pairing ? { paired: pairing.comparison } : {} },
      list.length ? h("p", { class: "sp-models-head" }, two ? `What the runs model, in their own words${pairing ? `, as the reader pairs them for “${pairing.comparison}”` : ""}: a press opens one, and marks what it applies to` : "What the run models, in its own words: a press opens one, and marks what it applies to") : null,
      list.length ? h("ul", { class: "sp-models-list" }, ...items) : null,
      made ? h("p", { class: "sp-standing sp-made-from", dataset: { form: made.form } }, made.words) : null
    );
  }

  /**
   * A population drawn (spatial_population.js; POPULATIONS.md, "How the view would draw it"): what it is and how its
   * members are drawn; the viewer's own count of its members alive at the playhead, from the run's saved lives, said to be
   * the viewer's and of the members the run saved (and what the run says of how it recorded them, where it says so);
   * finding a member by its number; the member chosen, kept in the middle or charted by its id; the viewer's own least,
   * most and histogram of one of its quantities at the saved time shown, drawn apart from anything recorded; and lineage,
   * off unless asked, the picture's own lines. The numbers that follow the playhead are filled by `readout`.
   */
  populationControl() {
    const view = this.view, crowd = view.crowd, shown = crowd.shown();
    this.crowdLines = [];
    this.histograms = [];
    this.recordedLines = [];
    this.distributions = [];
    this.lineageLine = null;
    this.crowdChoices = [];
    if (!shown.length) return null;
    // One block for each population shown, by its id (the first arm's words): what it is and how it is drawn, the viewer's
    // count in each arm, what the run records over it beside that count, and finding a member by its number.
    const firsts = [];
    for (const item of shown) if (!firsts.some((one) => one.population.id === item.population.id)) firsts.push(item);
    const blocks = firsts.flatMap((first) => this.populationBlock(first, shown.filter((item) => item.population.id === first.population.id)));
    // The member chosen: kept in the middle, charted by its id (the workbench, `track@<member>` in the address), where
    // reading one member's series fits what a chart of one member reads (src/charts/members.js, memberFits).
    const chosen = view.chosenMember(), quantities = crowd.quantities();
    const ofIt = chosen ? quantities.filter((item) => chosen.arm.run.tracks.get(item.id)?.population && chosen.member.startsWith(`${item.population}:`)) : [];
    const fits = ofIt.filter((item) => memberFits(chosen.arm.run, item.id)), past = ofIt.filter((item) => !fits.includes(item));
    const member = chosen
      ? h(
          "div",
          { class: "sp-crowd-chosen", role: "group", "aria-label": "The member chosen" },
          h("p", {}, `${view.describe(view.selected)?.label ?? chosen.member} chosen (${chosen.member}).`),
          // Kept in the middle where the run records a place of it (a large sheet's cell has none of its own: its face's corners are its sheet's).
          sourceOf(chosen.arm.run, chosen.member).none ? null : h("button", { type: "button", class: "pill-button sp-crowd-follow", "aria-pressed": String(view.follow === chosen.member), onclick: () => view.setFollow(view.follow === chosen.member ? null : chosen.member) }, "Keep it in the middle"),
          ...fits.map((item) => h("button", { type: "button", class: "pill-button sp-crowd-chart", onclick: () => this.chartMember(item.id, chosen.member) }, `Chart its ${item.label.toLowerCase()}`)),
          past.length ? h("p", { class: "sp-crowd-thinned" }, `Not charted here: ${past.map((item) => item.label.toLowerCase()).join(", ")}, of which one ${(chosen.arm.run.populations?.get(chosen.member.split(":")[0])?.of.label ?? "member").toLowerCase()}'s series is one place of every row of ${(memberBytes(chosen.arm.run, past[0].id) / 1e6).toFixed(1)} MB of the run's resources, past the ${MEMBER_LIMIT / 1048576} MiB a chart of one member reads.`) : null
        )
      : null;
    // The viewer's own histogram of a quantity at the saved time shown: chosen here, drawn apart, filled by readout.
    const of = quantities.some((item) => item.id === crowd.of) ? crowd.of : null;
    const choose = quantities.length
      ? h(
          "label",
          { class: "sp-choice sp-crowd-of" },
          h("span", {}, "The viewer's own histogram of"),
          h("select", { class: "run-select", "aria-label": "The viewer's own histogram of", onchange: (event) => view.setHistogram(event.target.value || null) }, h("option", { value: "", selected: !of }, "None"), ...quantities.map((item) => h("option", { value: item.id, selected: of === item.id }, `${item.label}${item.unit ? ` (${item.unit})` : ""}`)))
        )
      : null;
    this.histograms = of
      ? view.arms.filter((arm) => arm.run.tracks.get(of)?.population).map((arm) => {
          const bars = Array.from({ length: 12 }, () => h("span", { class: "sp-crowd-bar" }));
          return { arm, of, words: h("figcaption", { role: "status" }), bars, figure: null };
        })
      : [];
    for (const item of this.histograms) item.figure = h("figure", { class: "sp-crowd-histogram", "aria-label": "The viewer's own histogram: worked out by the viewer, not recorded" }, item.words, h("div", { class: "sp-crowd-bars", "aria-hidden": "true" }, ...item.bars));
    // The viewer's own histograms and the run's recorded distributions stand side by side, each said for what it is.
    const figures = this.histograms.length || this.distributions.length ? h("div", { class: "sp-crowd-figures" }, ...this.histograms.map((item) => item.figure), ...this.distributions.map((item) => item.figure)) : null;
    // Lineage: the picture's own lines, off as every package opens, where a population is drawn by its own shapes.
    const crowds = shown.some((item) => item.as === "shapes");
    this.lineageLine = crowd.lineage && crowds ? h("p", { class: "sp-crowd-lineage-says", role: "status" }) : null;
    // Yes or no: a checkbox beside its words.
    const lineage = crowds ? h("label", { class: "sp-check-choice sp-crowd-lineage-choice", title: "Lines from where a parent was last recorded to where each of its daughters is: the picture's own, not recorded" }, h("input", { type: "checkbox", class: "sp-crowd-lineage", checked: crowd.lineage, onchange: () => view.setLineage(!crowd.lineage) }), h("span", {}, "Lineage: the picture's own lines")) : null;
    const unread = crowd.words ? h("p", { class: "sp-refused", role: "status" }, crowd.words) : null;
    const first = firsts[0];
    // Its choices stand among the card's choices (own); its words, the member chosen and the histograms, in its fold.
    this.crowdChoices = [choose, lineage, this.lineageLine, unread];
    return h("section", { class: "sp-crowd", "aria-label": `${first.entity?.label ?? first.population.id}: ${firsts.length > 1 ? "the populations" : "the population"}` }, ...blocks, member, figures);
  }

  /**
   * One population's block (populationControl): what it is and how its members are drawn; the viewer's count in each arm
   * (filled by readout); what the run records over it (its summaries, POPULATIONS.md, "Summaries"), each said as what it
   * is: its statistic, what it is a statistic of, where, and its origin, with its value at the time shown beside the
   * viewer's own count, recorded by the run and never merged with it (a recorded distribution stands beside the
   * viewer's own histogram); what the run says of how it recorded them; and finding a member by its number.
   */
  populationBlock(first, items) {
    const view = this.view, crowd = view.crowd, population = first.population, one = population.of.label, plural = pluralOf(one), sheet = first.shapes.map((shape) => first.arm.run.entities.get(shape.entity_id)?.label ?? shape.entity_id).join(", ");
    const kinds = [...new Set(items.flatMap((item) => item.shapes.map((shape) => `${shape.kind.replace("_", " ")}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`)))].join(", ");
    const drawn = first.as === "faces" ? `drawn as the faces of ${sheet}, each the face its table puts it at` : first.as === "junctions" ? `drawn on ${sheet}: each as a band on the edge its two cells share, or as its seam where the run states one; one with an end that is a declared part and no cell of the sheet, and no seam, is listed and not drawn` : `drawn as a ${kinds}`;
    const head = h("p", { class: "sp-crowd-head" }, `${first.entity?.label ?? population.id}${first.entity && crowd.shown().filter((item) => item.entity === first.entity && item.arm === first.arm).length > 1 ? ` (${population.id})` : ""}: ${plural}, each “${one}” and its number, ${drawn}, one for each ${one.toLowerCase()} the run records at the time shown.`);
    // The viewer's count at the playhead, in each arm: filled by readout.
    const lines = items.map((item) => ({ ...item, line: h("p", { class: "sp-crowd-count", role: "status" }), last: null }));
    this.crowdLines.push(...lines);
    // What the run records over it: one line for each statistic of one number, its value filled by readout beside the
    // viewer's count; one figure for each distribution, beside the viewer's own histogram (populationControl).
    const recorded = [], said = [];
    for (const { arm } of items) {
      for (const track of crowd.summaries(arm.run, population)) {
        const prefix = view.arms.length > 1 ? `${arm.label}: ` : "";
        said.push(h("p", { class: "sp-crowd-summary" }, `${prefix}${track.label}: recorded by the run, ${this.summaryWords(arm.run, track)} · ${track.declared.origin.kind}${track.declared.origin.says ? ` (${track.declared.origin.says.replace(/\.$/, "")})` : ""}.`));
        if (track.summary.statistic === "distribution") {
          const bins = (track.members ?? []).map(() => h("span", { class: "sp-recorded-bar" })), words = h("figcaption", { role: "status" }), list = h("p", { class: "sp-recorded-bins", role: "status" });
          const figure = h("figure", { class: "sp-recorded-distribution", "aria-label": `${track.label}: recorded by the run, not worked out by the viewer` }, words, h("div", { class: "sp-recorded-bars", "aria-hidden": "true" }, ...bins), list);
          this.distributions.push({ arm, track, bins, words, list, figure });
        } else recorded.push({ arm, track, line: h("p", { class: "sp-crowd-recorded", role: "status" }) });
      }
    }
    this.recordedLines.push(...recorded);
    const thinned = items.flatMap(({ arm }) => crowd.thinned(arm.run, population).map((words) => h("p", { class: "sp-crowd-thinned" }, `${view.arms.length > 1 ? `${arm.label}: ` : ""}How the run says it recorded them: “${words.replace(/\.$/, "")}”. The viewer's count is of the ${plural} it saved.`)));
    // Finding a member by its number: the page chooses it, as a press in the picture or the list does.
    const found = h("p", { class: "sp-crowd-found", role: "status", hidden: true });
    const box = h("input", { class: "sp-crowd-number", type: "number", min: "0", step: "1", inputmode: "numeric", "aria-label": `Find a ${one.toLowerCase()} by its number${new Set(crowd.shown().map((item) => item.population.id)).size > 1 ? ` (${population.id})` : ""}` });
    const find = () => {
      const number = Number(box.value), id = box.value !== "" && Number.isInteger(number) && number >= 0 ? view.findMember(number, population.id) : null;
      found.hidden = Boolean(id);
      found.textContent = id ? "" : box.value === "" || !Number.isInteger(number) || number < 0 ? `A ${one.toLowerCase()}'s number is a whole number, 0 or more.` : `No ${one} ${number} in the tables of the population read so far.`;
      if (id) emit(box, "cells-select", { id, fly: true });
    };
    const finder = h("div", { class: "sp-crowd-find", role: "search" }, h("label", {}, h("span", {}, `Find a ${one.toLowerCase()} by its number `), box), h("button", { type: "button", class: "sp-crowd-go", onclick: find }, "Find"));
    box.addEventListener("keydown", (event) => event.key === "Enter" && find());
    return [head, ...lines.map(({ line }) => line), ...recorded.map(({ line }) => line), ...said, ...thinned, finder, found];
  }

  /**
   * What a quantity recorded over a population is (POPULATIONS.md, "Summaries"), in words, from its `summary` as the run
   * states it (the reader's `track.summary`): its statistic, what it is a statistic of, and where (a box with its frame,
   * or those in a state, by its named value).
   */
  summaryWords(run, track) {
    const summary = track.summary, population = run.populations?.get(summary.population_id), plural = population ? pluralOf(population.of.label) : `members of “${summary.population_id}”`;
    const of = summary.of_track_id ? `“${run.tracks.get(summary.of_track_id)?.label ?? summary.of_track_id}”` : null;
    const what = {
      count: `the count of the ${plural}`,
      sum: `the sum of ${of} over the ${plural}`,
      mean: `the mean of ${of} over the ${plural}`,
      least: `the least of ${of} over the ${plural}`,
      most: `the most of ${of} over the ${plural}`,
      quantile: `the ${number(summary.q)} quantile of ${of} over the ${plural}`,
      distribution: `the distribution of ${of} over the ${plural}, in ${track.members?.length ?? 0} bins, each from its low edge up to and not including its high edge, in the order the run records them`,
    }[summary.statistic] ?? `a statistic “${summary.statistic}” of the ${plural}`;
    const where = summary.where, unit = run.view.coordinates?.length_unit ?? "";
    if (where?.kind === "box") return `${what} in a box from (${where.low.map(number).join(", ")}) to (${where.high.map(number).join(", ")}) ${unit} in the frame “${where.frame_id}”`;
    if (where?.kind === "category") {
      const state = run.tracks.get(where.track_id), word = state?.declared.quantity?.categories?.[String(where.value)] ?? `category ${where.value}`;
      return `${what} whose “${state?.label ?? where.track_id}” is “${word}”`;
    }
    return what;
  }

  /** A bin of a recorded distribution in words, as the half-open bin it is: "[1, 2) nm", from its low edge up to and not including its high edge. */
  binWords(member, unit) {
    return `[${number(member.low)}, ${number(member.high)})${unit ? ` ${unit}` : ""}`;
  }

  /** Chart a member's quantity by its id on the workbench (`track@<member>`), opened where it is closed. */
  chartMember(trackId, memberId) {
    const bench = this.view.workbench;
    bench.add({ kind: "line", series: [{ track_id: trackId, entity_id: memberId, member_id: null, worked: null }] });
    if (!bench.open) bench.toggle(true);
  }

  /** A choice of one member of a quantity that lists members, by label: the lens's choice for that quantity (setMember). */
  memberChoice(trackId, words, className) {
    const view = this.view, members = view.membersOf(trackId), chosen = view.memberOf(trackId)?.member_id;
    return h(
      "label",
      { class: `sp-choice ${className}` },
      h("span", {}, words),
      h("select", { class: "run-select", "aria-label": words, "aria-busy": view.reading ? "true" : null, onchange: (event) => (view.setMember(trackId, event.target.value), view.onAddress?.()) }, ...members.map((member) => h("option", { value: member.member_id, selected: member.member_id === chosen }, member.label)))
    );
  }

  /**
   * The rows of the values at the playhead, in order: each track any arm records (the first arm's in its order, then any
   * other's), the tracks of an entity of instance kind context (a sheet as a whole, its totals) gathered under a row of
   * its own name where the first of them comes: [{ track } | { group, entity }].
   */
  rows() {
    const arms = this.view.arms, tracks = [], seen = new Set();
    for (const arm of arms) for (const track of arm.run.tracks.values()) if (!seen.has(track.id) && seen.add(track.id)) tracks.push(track);
    const whole = (track) => (track.entities?.length === 1 ? (arms.map((arm) => arm.run.entities.get(track.entities[0])).find((entity) => entity?.instance_kind === "context") ?? null) : null);
    const out = [], placed = new Set();
    for (const track of tracks) {
      if (placed.has(track.id)) continue;
      const entity = whole(track);
      if (!entity) out.push({ track });
      else {
        out.push({ group: entity.label, entity: entity.id });
        for (const item of tracks) if (!placed.has(item.id) && whole(item)?.id === entity.id && placed.add(item.id)) out.push({ track: item, inGroup: true });
      }
    }
    return out;
  }

  /**
   * The values at the playhead: one row for each track any arm records (`rows`; blocks one under another, not one grid,
   * which would lay all its rows out again for one value changed), one column for each arm, a context
   * entity's under its own name. Its cells are kept, and filled by `readout`. A quantity's members are named by their
   * labels, the one chosen first; a list cut short there has every member under the row, shown when opened.
   */
  table() {
    const view = this.view, arms = view.arms;
    this.cells = [];
    const head = arms.length > 1 ? h("div", { class: "sp-row sp-head" }, h("span", {}), ...arms.map((arm, k) => h("span", { class: `sp-arm-${k}` }, arm.label))) : null;
    return h(
      "div",
      { class: "sp-values", role: "table", "aria-label": "Values at the time shown", style: `--sp-arms:${arms.length}` },
      head,
      ...this.rows().flatMap(({ track, group, inGroup }) => {
        if (group) return [h("div", { class: "sp-group", role: "row" }, h("span", { role: "rowheader" }, group))];
        // A quantity's members of one part are said in a line of their own under its name, each arm's in its own tone.
        const listed = Boolean(track.members) && track.entities?.length === 1;
        const cells = arms.map((arm, k) => h("strong", { class: listed && arms.length > 1 ? `sp-arm-${k}` : null }, ""));
        // Every member of a quantity of one part, where its list is long: under its row, filled while it is open.
        const all = listed && track.members.length > MEMBERS_LONG ? h("details", { class: "sp-all-members", ontoggle: () => this.readout() }, h("summary", {}, `All ${track.members.length} members`), h("div", { class: "sp-member-lists" })) : null;
        this.cells.push({ track, cells, all });
        // A track of one number for one entity can be charted: its name is the control that charts it.
        const charted = charts(track);
        // A quantity sampled from a field says which, in its title (its chart names it so).
        // A summary a run records over a population says what it is there too, whether or not its population is drawn.
        const home = arms.map((arm) => arm.run).find((run) => run.tracks.has(track.id));
        const meaning = `${track.declared.quantity?.meaning || track.label}${sampledFrom(track) ? ` (${sampledName(home, track)})` : ""}${track.summary ? `. Recorded by the run: ${this.summaryWords(home, track)}` : ""}`;
        const name = charted ? h("button", { class: "sp-name", type: "button", "aria-pressed": String(track.id === view.plot), title: meaning, onclick: () => view.setPlot(track.id) }, track.label) : h("span", { class: "sp-name sp-plain", title: meaning }, track.label);
        return [h("div", { class: `sp-row${listed ? " sp-members" : ""}${inGroup ? " sp-in-group" : ""}`, role: "row" }, name, ...cells), all];
      })
    );
  }

  /**
   * Measuring on recorded geometry (section 13.5): with a part chosen, a control measures from it; then whichever part
   * is chosen next, in the picture or in the list, is measured to, at the playhead, until measuring stops. The words
   * are the inspector's (spatial_inspector.js: measure), filled by `readout` as the playhead moves.
   */
  measureSection() {
    const view = this.view, from = view.measureFrom;
    this.measureLine = null;
    if (!from) return view.selected ? h("div", { class: "sp-measure" }, h("button", { type: "button", class: "sp-measure-from", onclick: () => view.setMeasure(view.selected) }, "Measure from this part")) : null;
    this.measureLine = h("p", { class: "sp-measured", role: "status" });
    return h(
      "div",
      { class: "sp-measure", role: "group", "aria-label": "Measure" },
      h("p", { class: "sp-measure-head" }, `Measuring from ${view.describe(from)?.label ?? from}. Choose another part, in the picture or in the list, to measure to it.`),
      this.measureLine,
      h("button", { type: "button", class: "sp-measure-stop", onclick: () => view.setMeasure(null) }, "Stop measuring")
    );
  }

  /**
   * The chart of the track chosen in the table, over the runs shown, or null where it is not one number of one entity.
   * A quantity that lists members is charted one member at a time, the one chosen, with a choice of member above it.
   */
  chartOf() {
    const view = this.view, track = view.arms.map((arm) => arm.run.tracks.get(view.plot)).find(Boolean);
    this.charts = track && charts(track) ? [this.chartFor(track)] : [];
    if (!this.charts.length) return null;
    // Under it, where the comparison chosen works one out, the difference between the arms (spatial_compare.js).
    return [track.members ? this.memberChoice(track.id, "Chart the member", "sp-chart-member") : null, this.charts[0].element, track.members ? null : view.comparing.differenceChart(track, this)];
  }

  /**
   * A chart of one track over the runs shown, on the playhead's time; of one quantity's member, the one chosen. Where an
   * arm's case has repeats, every repeat is a line in that arm's tone, and where a comparison pairs tracks, each run's
   * own (spatial_compare.js: chartRuns, which holds the limit of runs on one chart and says what it left out).
   */
  chartFor(track) {
    const view = this.view, { parts, said } = view.comparing.chartRuns(track.id);
    return new SpatialChart({ track, member: track.members ? view.memberOf(track.id) : null, runs: parts.map((part) => part.run), tones: parts.map((part) => part.tone), trackIds: parts.map((part) => part.trackId), shown: parts.map((part) => part.shown), notes: said, series: view.series, player: view.player, seek: (time) => view.seek(time), at: (k, time) => time + parts[k].shift, dark: Boolean(view.stage?.palette?.dark) });
  }

  /**
   * The charts: the card's one chart, as before (where the runs record no shape their traces stand higher up); the
   * door of the workbench (spatial_workbench.js), where as many charts as asked stand under one time axis; and the
   * steps. Each build of the card brings the workbench in step with the view, since it is built whenever the view
   * changes.
   */
  charting() {
    const view = this.view, bench = view.workbench, count = bench.charts.length;
    bench.sync();
    const door = h(
      "div",
      { class: "sp-bench-door", role: "group", "aria-label": "Charts" },
      h("button", { type: "button", class: "sp-bench-open", "aria-expanded": String(bench.open), onclick: () => bench.toggle() }, bench.open ? `Close the charts (${count})` : count ? `Open the charts (${count})` : "Open the charts' workbench"),
      bench.open ? null : h("p", { class: "sp-bench-hint" }, "As many charts as asked, of any quantity the runs record, under one time axis, with the playhead as their cursor.")
    );
    return [view.traced ? null : this.chartOf(), door, this.steps()];
  }

  /**
   * The trace view (section 13.3, mode 5): where the runs shown record no shape, there is nothing to draw in three
   * dimensions, and every track of one number is traced over the run, one chart under another, both runs on each, with
   * the events and the playhead's cursor; a press on one goes to that time.
   */
  traces() {
    const tracks = [...(this.view.arms[0]?.run.tracks.values() ?? [])].filter(charts);
    this.charts = tracks.map((track) => this.chartFor(track));
    if (!this.charts.length) return h("p", { class: "sp-standing" }, "These runs record no shape, and no value of one number to trace.");
    return h("section", { class: "sp-traces", "aria-label": "Traces" }, h("p", { class: "sp-traces-head" }, "Traces: each value over the run, the runs on one scale. Press one to go to that time."), ...this.charts.map((chart) => chart.element));
  }

  /**
   * The steps, which the timeline's arrow keys take too: along the saved samples of a stream, or, where the runs record
   * a state (a category, or a value held from sample to sample), from change to change of one the visitor chooses
   * (spatial_workbench_steps.js). A step to a change rests just before it first, then at it.
   */
  steps() {
    const player = this.view.player, steps = this.view.workbench.steps, choices = steps.choices(), words = steps.words();
    const buttons = h(
      "div",
      { class: "sp-steps", role: "group", "aria-label": words.group },
      h("button", { type: "button", onclick: () => player.step(-1) }, words.before),
      h("button", { type: "button", onclick: () => player.step(1) }, words.after)
    );
    if (!choices.length) return buttons;
    const said = h("p", { class: "sp-steps-said", role: "status", hidden: true });
    steps.said().then((text) => ((said.textContent = text ?? ""), (said.hidden = !text)));
    return h(
      "div",
      { class: "sp-stepping" },
      h("label", { class: "sp-steps-choice" }, h("span", {}, "The steps stop at"), h("select", { class: "run-select", "aria-label": "The steps stop at", onchange: (event) => steps.set(event.target.value || null) }, h("option", { value: "", selected: !steps.chosen() }, "Saved samples"), ...choices.map((choice) => h("option", { value: choice.id, selected: steps.choice === choice.id }, choice.label)))),
      buttons,
      said
    );
  }

  /** The events of the runs shown, each a control that goes there, or just before it; one known only within an interval, in words. */
  events() {
    const player = this.view.player, events = player.run.events, intervals = player.run.intervals ?? [];
    if (!events.length && !intervals.length) return null;
    return h(
      "div",
      { class: "sp-events", role: "group", "aria-label": "Events of the run" },
      // An event known only within an interval has no time to go to: it is said as the stretch it lies in.
      ...intervals.map((span) => h("p", { class: "sp-interval-row" }, `Some time between ${seconds(span.earliest)} and ${seconds(span.latest)} · ${span.label}`)),
      ...events.map((event) =>
        h(
          "div",
          { class: "sp-event-row", dataset: { event: event.id ?? "" } },
          h("button", { type: "button", class: "sp-event-go", title: event.says, onclick: () => (player.pause(), player.seek(event.time, "at")) }, `${seconds(event.time)} · ${event.label}`),
          event.exact ? h("button", { type: "button", class: "sp-event-before", "aria-label": `Just before: ${event.label}`, onclick: () => (player.pause(), player.seek(event.time, "before")) }, "Just before") : null,
          ...this.eventModelled(event)
        )
      )
    );
  }

  /**
   * "How it is modelled" from an event's own line: where an entry of the run models what the event names (its entities,
   * or the tracks it breaks or keeps: eventEntries), a press to that entry's card, one for each, in each run shown that
   * records the event (by its id), named by the run where two are shown. A press on the line itself still goes to the
   * event's time, as a press on its mark on the timeline does: the timeline is the time's, and its marks stay so.
   */
  eventModelled(event) {
    const arms = this.view.arms, two = arms.length > 1;
    return arms.flatMap((arm) => {
      const own = arm.run.events.find((one) => one.event_id === event.id);
      return own ? eventEntries(arm.run, own).map((item) => h("button", { type: "button", class: "link-button sp-event-modelled", dataset: { entry: item.id, run: arm.run.id }, "aria-label": `How it is modelled: ${item.label}${two ? ` (${arm.label})` : ""}, for the event ${event.label}`, onclick: (click) => emit(click.currentTarget, "cells-select", { id: entryCardId(arm.run.id, item.id, item.from) }) }, `How it is modelled: ${item.label}${two ? ` (${arm.label})` : ""}`)) : [];
    });
  }

  /** Which part the picture is centred on: the run's own origin, or a part that has a frame. */
  followChoice() {
    const view = this.view, run = view.arms[0].run, followable = [...run.entities.values()].filter((entity) => entity.frame_id).map((entity) => ({ id: entity.id, label: entity.label }));
    // A member of a population: the one chosen, and the one kept in the middle, each by its own name (never every member).
    const chosen = view.chosenMember()?.member;
    for (const id of [view.follow, chosen]) if (id && !run.entities.get(id) && !followable.some((item) => item.id === id)) followable.push({ id, label: `${partLabel(run, id)}${id === chosen ? " (chosen)" : ""}` });
    if (!followable.length) return null;
    return h("label", { class: "sp-choice" }, h("span", {}, "Keep in the middle"), h("select", { class: "run-select", "aria-label": "Keep in the middle", onchange: (event) => view.setFollow(event.target.value) }, h("option", { value: "", selected: !view.follow }, "The run's own origin"), ...followable.map((entity) => h("option", { value: entity.id, selected: view.follow === entity.id }, entity.label))));
  }

  /** Fill the card's values and move its cursor: what follows the playhead without drawing the card again. */
  readout() {
    const view = this.view, side = view.player.side, now = performance.now();
    // A table of many values (a run of many bodies, each part's angle a track of its own) is written at most four times a
    // second while it plays, as its lists of members are: each value written is a change to the page, and the page's
    // labels then read its layout again at the next frame. Paused, at once.
    const many = this.cells.length > MANY_VALUES && view.player.playing;
    if (many && now - (this.valuesWritten ?? -Infinity) < 250) return this.readoutRest(view, side);
    this.valuesWritten = now;
    // While such a table plays, only its rows on the screen are written: a row that comes onto the screen is written as it
    // comes (rowsShown), and every row once the run stands still. At 256 bodies the table has a row for each body's pose
    // and each part's angle, 1,536 and more, of which a few dozen stand on the screen.
    const shown = many ? this.rowsShown() : null;
    for (const row of this.cells) if (!shown || shown.has(row)) this.valueRow(row, view, side, now);
    this.readoutRest(view, side);
  }

  /** One row of the table at the playhead (readout): each arm's value and its title written where they changed. */
  valueRow({ track, cells, all }, view, side, now) {
    // Every member, under the row, only while that list is open: written again when the playhead is still, and at
    // most four times a second while it plays, so that a long list opened costs no drawn frame its length.
    const fill = Boolean(all?.open) && (!view.player.playing || now - (all.filled ?? -Infinity) > 250), lists = [];
    const chosen = track.members ? view.memberOf(track.id)?.member_id : null;
    view.arms.forEach((arm, k) => {
      // A card made for other arms (the arms changed, its chrome not yet built again): nothing written in it.
      if (!cells[k]) return;
      const mine = arm.run.tracks.get(track.id);
      // A track of many entities has no one value: each part's own is in its panel. A population's track has one for
      // each of its members, which are never counted here as the run's: each member's own is in its panel.
      const said = !mine ? { text: "Not recorded", title: "" } : mine.population ? { text: `Each ${mine.population.of.label.toLowerCase()}'s own`, title: `Choose a ${mine.population.of.label.toLowerCase()}, or find one by its number, to read its own value.` } : mine.entities.length > 1 ? { text: `${mine.entities.length} parts`, title: "Choose a part to read its own value." } : valueWords(arm.run, mine, view.timeOf(arm), side, 0, chosen);
      sayIn(cells[k], said.text);
      if (cells[k].title !== said.title) cells[k].title = said.title;
      if (fill && said.lines) lists.push(h("div", {}, view.arms.length > 1 ? h("p", { class: `sp-arm-${k}` }, arm.label) : null, h("ul", {}, ...said.lines().map((line) => h("li", {}, line)))));
    });
    if (fill) {
      all.lastChild.replaceChildren(...lists);
      all.filled = now;
    }
  }

  /**
   * The rows of the table on the screen now (readout, while a long table plays): watched by the browser, one watcher for
   * each table made (an IntersectionObserver over each row's first cell), and each row that comes onto the screen written
   * at once, at the playhead. Null where the browser gives no watcher: every row is written.
   */
  rowsShown() {
    if (typeof IntersectionObserver !== "function") return null;
    if (this.watched !== this.cells) {
      this.watcher?.disconnect();
      const table = (this.watched = this.cells), onScreen = (this.onScreen = new Set()), rowOf = new Map(table.map((row) => [row.cells[0], row]));
      this.watcher = new IntersectionObserver((entries) => {
        if (this.watched !== table) return; // a table made since: its own watcher reads it
        for (const entry of entries) {
          const row = rowOf.get(entry.target);
          if (!row) continue;
          if (!entry.isIntersecting) onScreen.delete(row);
          else if (!onScreen.has(row)) (onScreen.add(row), this.valueRow(row, this.view, this.view.player.side, performance.now()));
        }
      });
      for (const row of table) if (row.cells[0]) this.watcher.observe(row.cells[0]);
    }
    return this.onScreen;
  }

  /** The rest of the card's readout at the playhead: its charts' playheads, the field's words, a population's lines, the distance measured. */
  readoutRest(view, side) {
    for (const chart of this.charts) chart.move(view.player.time);
    for (const chart of this.fieldCharts ?? []) chart.move(view.player.time);
    for (const item of this.moving) item.move(view.player.time);
    // The field's epoch and rule at the playhead in each arm, and why a level surface is not drawn where it is not.
    for (const { arm, line, level } of this.fieldLines ?? []) {
      const said = view.fields.nowWords(arm), why = view.fields.levelWords(arm) ?? "";
      sayIn(line, said);
      sayIn(level, view.arms.length > 1 && why ? `${arm.label}: ${why}` : why);
      level.hidden = !why;
    }
    if (this.sideNote) this.sideNote.hidden = side !== "before";
    view.inspector?.readoutLive?.(); // the panel's picture of what an entry reads and sets, at the playhead
    this.crowdReadout();
    // The distance measured, at the playhead, or why there is none.
    if (this.measureLine) {
      const said = view.measurement()?.text ?? "";
      sayIn(this.measureLine, said);
      this.measureLine.hidden = !said;
    }
    // Lined up, where each run is read now, on its own clock.
    if (this.nowLine) {
      const now = `Now ${view.arms.map((arm) => `${arm.label} at ${seconds(view.timeOf(arm))}`).join(", ")}.`;
      sayIn(this.nowLine, now);
    }
  }

  /**
   * A population's lines at the playhead: the viewer's count in each arm (the list of parts follows where it changed),
   * the viewer's histogram at the saved time shown, and how many lineage lines are drawn and why any are not. Each says
   * that the viewer worked it out, from the saved rows only.
   */
  crowdReadout() {
    const view = this.view, crowd = view.crowd;
    let changed = false;
    for (const item of this.crowdLines ?? []) {
      const found = crowd.count(item.arm, item.population), name = pluralOf(item.population.of.label), prefix = view.arms.length > 1 ? `${item.arm.label}: ` : "";
      const text = found.why ? `${prefix}The viewer's count of the ${name} alive: ${found.why}.` : `${prefix}${found.count.toLocaleString("en-US")} alive at ${seconds(found.time)}, of the ${found.listed.toLocaleString("en-US")} its table (epoch ${found.epoch}) lists: worked out by the viewer from the run's saved lives only, of the ${name} the run saved. Not the run's own count.`;
      sayIn(item.line, text);
      if (item.last !== found.count) (changed = item.last !== null), (item.last = found.count);
    }
    if (changed) view.onIndex?.(); // the list of parts gives the count too
    // What the run records over a population, at the time shown, each beside the viewer's own and never in its place.
    for (const item of this.recordedLines ?? []) {
      const prefix = view.arms.length > 1 ? `${item.arm.label}: ` : "", text = `${prefix}${this.recordedWords(item.arm, item.track)}`;
      sayIn(item.line, text);
    }
    for (const item of this.distributions ?? []) this.distributionReadout(item);
    for (const item of this.histograms ?? []) {
      const found = crowd.histogram(item.arm, item.of), track = item.arm.run.tracks.get(item.of), prefix = view.arms.length > 1 ? `${item.arm.label}: ` : "";
      const unit = found.unit ? ` ${found.unit}` : "";
      const text = found.why ? `${prefix}The viewer's histogram of ${track.label.toLowerCase()}: ${found.why}.` : `${prefix}Worked out by the viewer from the saved row at ${found.time === null ? "the saved sample before" : seconds(found.time)} only, not recorded: ${track.label}, least ${number(found.low)}${unit}, most ${number(found.high)}${unit}, over ${found.count.toLocaleString("en-US")}, in 12 equal bins.`;
      sayIn(item.words, text);
      const most = found.bins ? Math.max(1, ...found.bins) : 1;
      item.bars.forEach((bar, k) => {
        const height = found.bins ? `${Math.round((100 * found.bins[k]) / most)}%` : "0%";
        if (bar.style.height !== height) bar.style.height = height;
        bar.title = found.bins ? `${found.bins[k]} from ${number(found.low + ((found.high - found.low) * k) / 12)}${unit}` : "";
      });
    }
    if (this.lineageLine) {
      const now = crowd.lineageNow(), drawn = now.reduce((sum, item) => sum + item.drawn, 0), unread = now.reduce((sum, item) => sum + item.unread, 0), past = now.reduce((sum, item) => sum + item.past, 0);
      const text = `Lineage, the picture's own: ${drawn} ${drawn === 1 ? "line" : "lines"} from where a parent was last recorded to where its daughter is now.${unread ? ` ${unread} not drawn: their parent's last place is not read yet, and nothing is fetched for lineage.` : ""}${past ? ` ${past} not drawn: their parents died at more times than lineage reads.` : ""}`;
      sayIn(this.lineageLine, text);
    }
  }

  /**
   * A recorded statistic of one number at the time shown, in words: its value as the reader gives it (RunView.sample,
   * the track's own policy, the same as the card's table), said to be the run's and not the viewer's. A count stands so
   * beside the viewer's own count, and where the two differ the page shows both and says nothing more.
   */
  recordedWords(arm, track) {
    const { time, side } = this.view.readAt(arm), said = valueWords(arm.run, track, time, side, 0, null);
    return `Recorded by the run: ${track.label}, ${said.text ?? "no value"} at ${seconds(time)}${said.title ? ` (${said.title.replace(/\.$/, "")})` : ""}. The run's own number, not worked out by the viewer.`;
  }

  /**
   * A recorded distribution at the time shown (POPULATIONS.md, "Summaries"): each of its bins, the half-open bin it is
   * (binWords), in the order the run records them, with its count, as bars and in words, said to be the run's and not
   * the viewer's. Read as the quantity it is (RunView.sample): nothing is worked out again from the members' rows.
   */
  distributionReadout(item) {
    const { arm, track, bins, words, list } = item, { time, side } = this.view.readAt(arm), run = arm.run;
    const found = run.sample(track.id, time, side), values = found.values ?? null, unit = run.tracks.get(track.summary.of_track_id)?.unit ?? "", shown = unit && unit !== "1" ? unit : "";
    const counts = (track.members ?? []).map((member, k) => (values && values[k] !== null && values[k] !== undefined && Number.isFinite(values[k]) ? values[k] : null));
    const most = Math.max(1, ...counts.filter((count) => count !== null));
    const prefix = this.view.arms.length > 1 ? `${arm.label}: ` : "";
    const caption = values ? `${prefix}Recorded by the run at ${seconds(time)}, not worked out by the viewer: ${track.label}, ${track.members.length} bins in the order the run records them, each from its low edge up to and not including its high edge.` : `${prefix}Recorded by the run: ${track.label}, no value at ${seconds(time)}${found.reason ? ` (${found.reason.replace(/\.$/, "")})` : ""}.`;
    sayIn(words, caption);
    const text = (track.members ?? []).map((member, k) => `${this.binWords(member, shown)}: ${counts[k] === null ? "no value" : number(counts[k])}`).join(" · ");
    sayIn(list, text);
    bins.forEach((bar, k) => {
      const height = counts[k] === null ? "0%" : `${Math.round((100 * counts[k]) / most)}%`;
      if (bar.style.height !== height) bar.style.height = height;
      bar.title = `${this.binWords(track.members[k], shown)}: ${counts[k] === null ? "no value" : number(counts[k])}`;
    });
  }

  /**
   * What each run shown says of its own completion where it is not complete, in words: that it stopped or failed, the
   * run's own reason, and the stretch it has state for. A partial or failed run is never shown as a whole one.
   */
  completionWords() {
    return this.view.arms
      .filter((arm) => arm.run.view.completion.status !== "complete")
      .map((arm) => {
        const completion = arm.run.view.completion, spans = completion.valid_intervals.map((span) => `${seconds(span.start_s)} to ${seconds(span.end_s)}`).join(" and ");
        const what = completion.status === "failed" ? "failed" : "is not complete";
        return `${arm.label}: the run ${what}${completion.reason ? ` (${completion.reason.replace(/\.$/, "")})` : ""}. It has state from ${spans || "no time at all"}, of ${seconds(arm.run.end - arm.run.start)}.`;
      });
  }

  /**
   * What each run shown that stopped or failed says of itself (completionWords), with a control to go to the start and
   * to the end of each stretch it has state for (section 13.2): the playhead goes there for that run, which is then
   * read at its own time exactly; at an end, on the side whose state the run recorded there.
   */
  completionRows() {
    const view = this.view, words = this.completionWords(), partial = view.arms.filter((arm) => arm.run.view.completion.status !== "complete");
    return partial.map((arm, n) =>
      h(
        "div",
        { class: "sp-completion-row" },
        h("p", { class: "sp-completion", role: "status" }, words[n]),
        ...arm.run.view.completion.valid_intervals.map((span) =>
          h(
            "div",
            { class: "sp-steps sp-valid", role: "group", "aria-label": `${arm.label}: the stretch it has state for, ${seconds(span.start_s)} to ${seconds(span.end_s)}` },
            h("button", { type: "button", class: "sp-valid-start", onclick: () => view.seekRun(arm, span.start_s, "at") }, `Its start, ${seconds(span.start_s)}`),
            h("button", { type: "button", class: "sp-valid-end", onclick: () => view.seekRun(arm, span.end_s, endSide(arm.run, span.end_s)) }, `Its end, ${seconds(span.end_s)}`)
          )
        )
      )
    );
  }

  /** The picks a check refused before they ran, each with its reason. They are no runs, and nothing of them is drawn. */
  refusedWords() {
    return (this.view.refusals ?? []).map((pick) =>
      pick.reason
        ? `${pick.run_id}: a check refused this pick before it ran (${pick.reason.replace(/\.$/, "")}). It is no run, and nothing of it is shown.`
        : `${pick.run_id}: a check refused this pick before it ran. Its record cannot be read (${pick.unread.replace(/\.$/, "")}).`
    );
  }
}

/**
 * The card's choices first and its long words folded (own, choices, fold; VIEWER_AND_PACKAGER.md, section 20.12): a group
 * of rules of their own, after the card's others, so that the page's layout of its cards (src/ui/styles.js) is not touched.
 */
const CHOICE_STYLES = `
.sp-controls .sp-choices{display:grid;gap:3px}
.sp-choices .sp-choice{gap:1px}
.sp-choices .sp-choice>span{line-height:1.1}
.view-card:has(> .sp-controls) > .stats:empty{display:none}
.sp-choices .run-select{padding:1px 5px;font-size:12px}
.sp-choice-words{display:grid;gap:4px}
.sp-link{display:grid;gap:4px;justify-items:start}
.sp-link-href{display:block;font-size:12px;overflow-wrap:anywhere;user-select:all;color:var(--fg)}
.sp-link-leaves{font-size:12px;color:var(--muted)}
.sp-link-leaves>summary{cursor:pointer}
.sp-link-leaves ul{margin:3px 0 0;padding-left:16px}
.sp-link-copy{flex:none;font-size:12px;line-height:14px;padding:1px 8px;font-style:normal;font-weight:600;white-space:nowrap}
.card-organism-end{display:flex;align-items:center;gap:6px;min-height:0}
.card-organism-end>.sp-link-copy{margin-left:auto}
.card-organism-words{flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sp-unlisted-line{position:relative}
.sp-unlisted-line>.sp-link-copy{position:absolute;top:3px;right:0}
.sp-unlisted-line>.sp-unlisted>summary{padding-right:66px}
@media ${PHONE_PAGE}{.sp-unlisted-line>.sp-link-copy{top:0}}
.sp-unlisted{font-size:12px;line-height:1.35}
.sp-unlisted>summary{cursor:pointer;font-weight:650}
.sp-unlisted>p{margin:4px 0 0}
.sp-choices .sp-choice.sp-inline{grid-template-columns:auto minmax(0,1fr);align-items:center;column-gap:8px}
.sp-choices .sp-arms{display:grid;gap:6px}
.sp-choices .sp-ways{display:flex;flex-wrap:wrap;align-items:center;gap:3px 10px;margin:0}
.sp-choices .sp-ways>span{font-size:12px;font-weight:650;color:var(--muted)}
.sp-check-choice{display:inline-flex;align-items:center;gap:5px;font-size:12px;cursor:pointer}
.sp-check-choice input{margin:0;accent-color:var(--accent)}
.sp-check-choice:has(input:disabled){cursor:default}
.view .sp-controls .sp-fold{font-size:12px;line-height:1.4;border-top:1px solid var(--line);padding-top:5px}
.view .sp-controls .sp-fold>summary{cursor:pointer;font-weight:650;color:var(--fg)}
.view .sp-controls .sp-fold>summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.sp-fold-body{display:grid;gap:8px;margin-top:6px}
.view .sp-controls .sp-choices .sp-fold{border-top:0;padding-top:0}
.view .sp-controls .sp-choices .sp-fold>summary{font-size:12px;color:var(--muted)}
.sp-choices .sp-fold-body{gap:5px;margin-top:4px}
.sp-title-whole{margin:0;font-weight:650}
.view-card:has(> .sp-controls) .card-title{display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden}
.view .sp-fold .sp-models-list,.view .sp-fold .sp-problems{max-height:none;overflow:visible}
@media ${PHONE_PAGE}{.sp-choices .sp-choice.sp-inline{grid-template-columns:minmax(0,1fr)}.view-card:has(> .sp-controls){width:min(calc(100vw - 32px),380px)}}
`;

export const CARD_STYLES = `
.sp-controls{display:grid;gap:8px;font-size:12px}
.sp-question{margin:0;font-size:13px;line-height:1.35}
.sp-standing,.sp-side{margin:0;color:var(--muted);line-height:1.4;font-size:12px}
.sp-side{border-left:2px solid #c2478f;padding-left:7px;color:var(--fg)}
.sp-completion,.sp-refused{margin:0;line-height:1.4;font-size:12px;border-left:2px solid var(--st-failed);padding-left:7px}
.sp-check{margin:0;line-height:1.4;font-size:12px;color:var(--muted);border-left:2px dashed var(--muted);padding-left:7px;overflow-wrap:anywhere}
.sp-check-refused,.sp-check-error{font-size:12px;color:var(--fg);border-left:2px solid var(--st-failed)}
.sp-failed{margin:0;line-height:1.4}
.sp-problems{margin:0;padding-left:16px;display:grid;gap:4px;overflow-wrap:anywhere}
.sp-problems code{font-size:12px}
.sp-values{display:flow-root;font-variant-numeric:tabular-nums}
.sp-values>*+*{margin-top:3px}.sp-values>*+.sp-group{margin-top:6px}.sp-values>.sp-all-members{display:flow-root}
.sp-row{display:grid;grid-template-columns:minmax(0,1.2fr) repeat(var(--sp-arms,1),minmax(0,1fr));gap:6px;align-items:baseline}
.sp-row strong{text-align:right;font-weight:600}
.sp-head span{font-size:12px;font-weight:650;text-align:right;color:var(--muted)}
.sp-name{all:unset;cursor:pointer;color:var(--muted);text-align:left}
.sp-name[aria-pressed="true"]{color:var(--fg);font-weight:650}
.sp-name.sp-plain{cursor:default}
.sp-name:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.sp-chart{margin:2px 0}.sp-chart figcaption{font-size:12px;font-weight:650;color:var(--muted)}
.sp-chart svg{width:100%;height:64px;display:block;cursor:pointer}
.sp-chart>div{display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}
.sp-line{stroke-width:1.8;stroke-linejoin:round}
.sp-controls{--sp-arm-0:var(--accent);--sp-arm-1:#c5771f}
.sp-line.sp-arm-0{stroke:var(--sp-arm-0)}.sp-line.sp-arm-1{stroke:var(--sp-arm-1)}
.sp-head .sp-arm-0{color:var(--sp-arm-0)}.sp-head .sp-arm-1{color:var(--sp-arm-1)}
.sp-cursor{stroke:currentColor;stroke-width:1}.sp-event{stroke:currentColor;stroke-width:1;opacity:.55}
.sp-interval{fill:currentColor;opacity:.12}.sp-interval-row{margin:0;font-size:12px;line-height:1.4;color:var(--muted)}
.sp-steps,.sp-event-row,.sp-arms{display:flex;gap:5px}
.sp-steps button,.sp-event-row button{border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:5px 7px;font:inherit;cursor:pointer}
.sp-steps button{flex:1}.sp-event-go{flex:1;text-align:left}
.sp-event-row{flex-wrap:wrap}.sp-event-row button.sp-event-modelled{flex-basis:100%;border:0;background:none;padding:0 2px;color:var(--accent);text-align:left;text-decoration:underline;overflow-wrap:anywhere}
.sp-events{display:grid;gap:4px}
.sp-choice{display:grid;gap:3px;flex:1}.sp-choice>span{font-size:12px;font-weight:650;color:var(--muted)}
.sp-controls .run-select{width:100%;min-width:0}
.view:has(.sp-controls){max-height:calc(100% - 148px);overflow:auto}
.sp-colour select[aria-busy="true"]{opacity:.7}
.sp-lineup-words,.sp-lineup-now{margin:0;line-height:1.4;font-size:12px;color:var(--muted)}
.sp-lineup-now{color:var(--fg);font-variant-numeric:tabular-nums}
.sp-completion-row{display:grid;gap:4px}
.sp-traces{display:grid;gap:6px}.sp-traces-head{margin:0;font-size:12px;line-height:1.4;color:var(--muted)}
.sp-measure{display:grid;gap:5px}
.sp-measure-head{margin:0;font-size:12px;line-height:1.4;color:var(--muted)}
.sp-measured{margin:0;font-size:12px;line-height:1.4;border-left:2px solid var(--accent);padding-left:7px;font-variant-numeric:tabular-nums}
.sp-measure button{border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:5px 7px;font:inherit;cursor:pointer;justify-self:start}
.sp-group{margin-top:3px;font-size:12px;font-weight:650;color:var(--fg);border-bottom:1px solid var(--line);padding-bottom:1px}
.sp-in-group .sp-name{padding-left:8px}
.sp-members strong{grid-column:1/-1;text-align:left;font-weight:550;line-height:1.35}
.sp-members strong[class^="sp-arm-"]{border-left:2px solid currentColor;padding-left:6px}
.sp-members .sp-arm-0{color:var(--sp-arm-0)}.sp-members .sp-arm-1{color:var(--sp-arm-1)}
.sp-all-members{font-size:12px;color:var(--muted)}.sp-all-members summary{cursor:pointer}
.sp-member-lists ul{margin:2px 0 4px;padding-left:16px;display:grid;gap:1px;font-variant-numeric:tabular-nums;color:var(--fg)}
.sp-member-lists p{margin:2px 0 0;font-weight:650}
.sp-crowd{display:grid;gap:5px;border-top:1px solid var(--line);padding-top:6px}
.sp-crowd-head{margin:0;font-size:12px;line-height:1.4}
.sp-crowd-count,.sp-crowd-thinned,.sp-crowd-lineage-says,.sp-crowd-found{margin:0;font-size:12px;line-height:1.4;color:var(--muted)}
.sp-crowd-count,.sp-crowd-lineage-says{border-left:2px dashed var(--muted);padding-left:7px;font-variant-numeric:tabular-nums}
.sp-crowd-find{display:flex;gap:5px;align-items:end;flex-wrap:wrap}.sp-crowd-find label{display:grid;gap:3px;flex:1;min-width:0}
.sp-crowd-find span{font-size:12px;font-weight:650;color:var(--muted)}
.sp-crowd-number{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);min-width:0}
.sp-crowd-go{border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:5px 9px;font:inherit;cursor:pointer}
.sp-crowd-chosen{display:flex;flex-wrap:wrap;gap:5px;align-items:center}.sp-crowd-chosen p{margin:0;flex-basis:100%;font-size:12px}
.sp-crowd-chosen .pill-button,.sp-crowd-lineage{font-size:12px;padding:3px 10px;justify-self:start}
.sp-crowd-chosen .pill-button[aria-pressed="true"],.sp-crowd-lineage[aria-pressed="true"]{background:color-mix(in srgb,var(--fg) 12%,transparent)}
.sp-crowd-histogram{margin:0;display:grid;gap:3px;border:1px dashed var(--muted);border-radius:6px;padding:5px 6px}
.sp-crowd-histogram figcaption{font-size:12px;line-height:1.35;color:var(--muted);font-variant-numeric:tabular-nums}
.sp-crowd-bars{display:flex;align-items:flex-end;gap:1px;height:34px}
.sp-crowd-bar{flex:1;min-height:1px;background:repeating-linear-gradient(135deg,var(--muted) 0 2px,transparent 2px 4px);box-shadow:inset 0 0 0 1px var(--muted)}
.sp-crowd-recorded,.sp-crowd-summary,.sp-recorded-bins{margin:0;font-size:12px;line-height:1.4;font-variant-numeric:tabular-nums}
.sp-crowd-recorded{border-left:2px solid var(--fg);padding-left:7px}
.sp-crowd-summary{color:var(--muted)}
.sp-crowd-figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:5px}
.sp-recorded-distribution{margin:0;display:grid;gap:3px;border:1px solid var(--line);border-radius:6px;padding:5px 6px}
.sp-recorded-distribution figcaption{font-size:12px;line-height:1.35;font-variant-numeric:tabular-nums}
.sp-recorded-bars{display:flex;align-items:flex-end;gap:2px;height:34px}
.sp-recorded-bar{flex:1;min-height:1px;background:var(--fg)}
` + CHOICE_STYLES;
