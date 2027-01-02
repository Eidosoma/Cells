// The charts' workbench of the spatial replay's view (src/lenses/spatial.js; docs/spatial_replay_v2/
// VIEWER_AND_PACKAGER.md, section 8): as many charts as asked of what the runs shown recorded, under one another on one
// time axis, with one cursor, the playhead.
//
//   - It is opened from the card (spatial_card.js: its door), or by the page's address (`charts=`, whose grammar is
//     src/charts/request.js). Closed, the card shows its one chart as before, and the address names no chart.
//   - Each chart is one of the kinds of src/charts/kinds.js, drawn from series read whole (src/spatial/series.js) by
//     the same code that writes a chart to a file (src/charts/sheet.js; tools/chart_replay.mjs). What is saved from
//     here is that file: the page hands on the text the tool would write for the same request.
//   - Two runs shown side by side are both in every chart, told apart as the card tells them apart, each drawn at its
//     own time: where the runs are lined up at an event, the bench says so, as the card and the legend do.
//   - A press on a chart goes to that time; a drag across one shows that stretch of time alone on every chart, and the
//     whole run comes back by a control. The run's events are marked on every chart and named under the axis.
//   - What cannot be drawn is said where the chart would stand: never an empty box.
//   - A quantity that lists members is charted one member at a time. Its lists offer it once for each part, however
//     many members it has (`addable`, `addableTo`), and the member is chosen on the chart's own controls, among all
//     of the quantity's, by label (`setMember`): so the lists stay as long as the quantities are many, not the members.
//
// Where each thing lives:
//   SpatialWorkbench  (here)                      the charts chosen and the stretch of time shown (the view's state:
//                                                 the card reads them and holds none), the bench's box on the page, its
//                                                 controls, the cursor, and what the address says
//   StepChoice        spatial_workbench_steps.js  what the timeline's steps stop at: saved samples, or changes of state
//   Saver             spatial_workbench_save.js   a chart saved as a file, and what the page says where it may not be
//   styles            spatial_workbench_styles.js the bench's own
//
// Where the next thing goes: a new kind of chart, in src/charts/kinds.js (the bench offers every kind of its table);
// something new the viewer works out of saved samples, in src/spatial/series.js with its name in
// src/charts/request.js (WORKED) and its words in src/charts/sheet.js (specOf); a new control of the bench, a method
// here put in `head` or in `tools`.

import { emit, h, svg } from "../ui/dom.js";
import { entriesOf, entryCardId } from "./spatial_modelled.js";
import { mountStyles } from "../ui/entry_views.js";
import { KINDS } from "../charts/kinds.js";
import { formatCharts, parseCharts, readCharts, renumbered } from "../charts/request.js";
import { THEMES, treeOf } from "../charts/scene.js";
import { contextOf, csvOf, drawAxis, drawChart, drawSheet, envOf, offered, offeredMembers, sheetSvg, specOf } from "../charts/sheet.js";
import { memberFits } from "../charts/members.js";
import { domOf } from "./spatial_chart.js";
import { Saver } from "./spatial_workbench_save.js";
import { StepChoice } from "./spatial_workbench_steps.js";
import { WORKBENCH_STYLES } from "./spatial_workbench_styles.js";
import { seconds } from "./spatial_words.js";
import { isWide } from "../core/border.js";

const KIND_NAMES = Object.keys(KINDS);
const PLOT_HEIGHT = 120; // one chart's plot on the bench, in pixels
const DRAG = 5; // pixels a press must travel to be a drag across a stretch of time

const fileName = (text) => String(text).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60) || "chart";

export class SpatialWorkbench {
  /** `view` is the lens; `root` the page's shadow root, where the bench's box and its styles go (none without a page). */
  constructor(view, { root = null, document = globalThis.document } = {}) {
    this.view = view;
    this.root = root;
    this.document = document;
    this.open = false;
    this.wide = false; // over the picture, from the card's edge to the page's
    /**
     * The charts chosen, in the order they stand, each in the one form for what is charted ({ chart_id, label, kind,
     * series, scale }: src/charts/request.js), which an address, the command line and a package's hint share; and the
     * stretch of time shown, or null: the whole.
     */
    this.charts = [];
    this.window = null;
    this.problems = []; // what of an address's `charts` could not be read, in words
    // The charts closed by the address's word (`charts=none`: src/charts/request.js, CLOSED) or by the visitor's press: the
    // address then says so where a package's hint asks for charts, which a link without it would open (`address`).
    this.shut = false;
    this.steps = new StepChoice(view);
    this.saver = new Saver({ document, win: document?.defaultView ?? globalThis });
    this.box = null;
    this.specs = null; // the charts made ready (src/charts/sheet.js: specOf), for `readFor`
    this.readFor = null;
    this.drawn = []; // each chart as it stands on the page: { built, figure, pic, cursor, markers }
    this.env = null;
    this.busy = false;
    this.token = 0;
    this.editing = null; // the chart whose controls are open
    this.said = null; // what the last saving said: { says, copy, picture }
    this.onTime = () => this.follow();
    view.player.addEventListener("time", this.onTime);
    mountStyles("spatial-workbench", { shadow: WORKBENCH_STYLES }, { root, document });
  }

  // ------------------------------------------------------------ what is chosen

  /**
   * The charts asked for: the bench opens with them once the runs are read. `asked` is the value of an address's
   * `charts`, or a list of charts in the form itself: two spellings of one thing, read by one reader
   * (src/charts/request.js). `asks` says who asks with a list: "address" (the visitor's) or "hint" (a package's,
   * docs/spatial_replay_v2/PRESENTATION.md). Returns what was read, { charts, window, problems, breaches }. A hint
   * with a breach opens no chart and says nothing on the bench: its document is dropped whole, and saying so is its
   * reader's, who is given the breaches.
   */
  setCharts(asked, asks = "address") {
    const read = typeof asked === "string" ? { ...parseCharts(asked), breaches: [] } : { ...readCharts(asked, { asks }), window: null };
    this.charts = read.charts;
    this.window = read.window;
    this.problems = read.problems;
    this.shut = Boolean(read.closed);
    this.open = this.charts.length > 0 || this.problems.length > 0;
    this.specs = this.readFor = null;
    if (this.view.built) this.view.onChrome?.();
    return read;
  }

  /**
   * What the address carries of the bench: the value of `charts`, or null where the bench is closed or holds no chart;
   * but `charts=none` where it was closed by the address's word or the visitor's press and a package's hint asks for
   * charts (spatial_hints.js, asksCharts), which an address that says nothing of the charts would open.
   */
  address() {
    if (this.open && this.charts.length) return formatCharts({ charts: this.charts, window: this.window });
    return !this.open && this.shut && this.view.hints?.asksCharts?.() ? formatCharts({ closed: true }) : null;
  }

  /** What the runs shown offer to chart (src/charts/sheet.js: offered). */
  offered() {
    return this.view.built ? offered(this.view.arms.map((arm) => arm.run)) : [];
  }

  /** The quantities of the runs shown that list members, by part (src/charts/sheet.js: offeredMembers): one member of each is charted at a time. */
  offeredMembers() {
    return this.view.built ? offeredMembers(this.view.arms.map((arm) => arm.run)) : [];
  }

  /**
   * The member a new series of a quantity that lists members starts with (`item` is one of `offeredMembers()`): the
   * member the view has chosen of that quantity (the card's choice, else its first), or, where a series of `series`
   * charts that member of that part already, the first member none of them charts. Null where they chart every one.
   */
  memberFor(item, series = []) {
    const taken = new Set(series.filter((one) => one.track_id === item.track_id && (one.entity_id ?? item.entity_id) === item.entity_id && !one.worked).map((one) => one.member_id));
    const chosen = item.members.find((member) => member.member_id === this.view.memberOf?.(item.track_id)?.member_id) ?? item.members[0];
    return taken.has(chosen.member_id) ? (item.members.find((member) => !taken.has(member.member_id)) ?? null) : chosen;
  }

  /**
   * What "Add a chart" offers, in groups: [{ label, options: [{ label, form, edit }] }], each `form` a chart in the
   * form ({ kind, series }). A quantity that lists members is offered once for each of its parts, however many
   * members it has, with the member a new series starts with (`memberFor`); `edit` says that the chart's own controls
   * open as it is added, where its member is chosen among all of the quantity's, by label.
   */
  addable() {
    const view = this.view, items = this.offered(), ofMembers = this.offeredMembers(), numbers = items.filter((item) => !item.category), run = view.arms[0]?.run;
    const unit = (item) => (item.unit && item.unit !== "1" ? ` (${item.unit})` : ""), workedWords = (kind) => (kind === "turns" ? "turns a second" : "rate of change");
    // One member of a quantity: the quantity of a part once, named with the member it starts with and how many there are.
    const members = ofMembers.map((item) => ({ item, member: this.memberFor(item) })).map(({ item, member }) => ({ item, member, series: { ...item.series, member_id: member.member_id }, label: `${item.label}: ${member.label}` }));
    // A population's quantity: one line for each, of the member chosen (found by its number on the card or in the list of
    // parts), never of every member. With none chosen it is not offered, and says how one is chosen.
    const chosen = view.chosenMember?.() ?? null, crowd = view.crowd?.quantities() ?? [];
    const ofMember = chosen ? crowd.filter((item) => chosen.arm.run.tracks.get(item.id)?.population && chosen.member.startsWith(`${item.population}:`) && memberFits(chosen.arm.run, item.id)).map((item) => ({ label: `${item.label}${item.unit ? ` (${item.unit})` : ""} · ${view.describe?.(view.selected)?.label ?? chosen.member}, the one chosen`, form: { kind: "line", series: [{ track_id: item.id, entity_id: chosen.member, member_id: null, worked: null }] } })) : [];
    const groups = [
      { label: "A quantity over time", options: items.map((item) => ({ label: `${item.label}${unit(item)}`, form: { kind: item.category ? "strip" : "line", series: [item.series] } })) },
      { label: "A member of a population, the one chosen", options: ofMember },
      { label: "One member of a quantity, chosen under Change", options: members.map(({ item, series, label }) => ({ label: `${label}${unit(item)} · one of ${item.members.length} members`, form: { kind: "line", series: [series] }, edit: true })) },
      { label: "Worked out by the viewer from saved samples", options: [...items.flatMap((item) => item.worked.map((kind) => ({ label: `${item.label}: ${workedWords(kind)}`, form: { kind: "line", series: [{ ...item.series, worked: kind }] } }))), ...members.flatMap(({ item, series, label }) => item.worked.map((kind) => ({ label: `${label}: ${workedWords(kind)}`, form: { kind: "line", series: [{ ...series, worked: kind }] }, edit: true })))] },
    ];
    // Several under one another: every part of a track of many, everything saved of one part, and every category.
    const rows = [];
    for (const track of [...new Set(items.filter((item) => item.parts > 1).map((item) => item.track_id))]) {
      const mine = items.filter((item) => item.track_id === track);
      rows.push({ label: `${run?.tracks.get(track)?.label ?? track}: all ${mine.length} parts`, form: { kind: mine[0].category ? "strip" : "rows", series: [{ track_id: track }] } });
    }
    for (const entity of [...new Set(items.map((item) => item.entity_id))]) {
      const mine = items.filter((item) => item.entity_id === entity);
      if (mine.length > 1) rows.push({ label: `Everything saved of ${run?.entities.get(entity)?.label ?? entity}`, form: { kind: "rows", series: mine.map((item) => item.series) } });
    }
    const states = items.filter((item) => item.category);
    if (states.length > 1) rows.push({ label: `Every category, one strip each (${states.length})`, form: { kind: "strip", series: states.map((item) => item.series) } });
    groups.push({ label: "Several under one another", options: rows });
    groups.push({ label: "One against another", options: numbers.length > 1 ? [{ label: "One quantity against another (choose the two under Change)", form: { kind: "pair", series: [numbers[0].series, numbers[1].series] } }] : [] });
    return groups.filter((group) => group.options.length);
  }

  /** Open the bench, or close it. Opened with no chart chosen, it starts with the one the card charts. */
  toggle(open = !this.open) {
    this.open = Boolean(open);
    this.shut = !this.open; // the visitor's press: closed, the address says so where a hint asks for charts
    if (this.open && !this.charts.length) {
      // Of a quantity that lists members the card charts the member chosen, and so does the bench's first chart.
      const plotted = this.view.arms[0]?.run.tracks.get(this.view.plot), member = plotted?.members ? this.view.memberOf?.(plotted.id) : null;
      const first = member ? { category: false, series: { track_id: plotted.id, entity_id: null, member_id: member.member_id, worked: null } } : (this.offered().find((item) => item.track_id === this.view.plot) ?? this.offered()[0]);
      if (first) this.charts = readCharts([{ kind: first.category ? "strip" : "line", series: [first.series] }]).charts;
    }
    this.changed({ chrome: true });
    if (this.open) this.box?.querySelector(".sp-bench-add")?.focus({ preventScroll: true });
    else this.root?.querySelector?.(".sp-bench-open")?.focus({ preventScroll: true });
  }

  /** Add a chart, given in the form ({ kind, series }): it stands last, with an id the viewer gives it. With `edit`, its own controls stand open. */
  add(form, { edit = false } = {}) {
    const taken = new Set(this.charts.map((chart) => chart.chart_id));
    let n = this.charts.length + 1;
    while (taken.has(`chart-${n}`)) n += 1;
    const read = readCharts([{ ...form, chart_id: form.chart_id ?? `chart-${n}` }]);
    if (!read.charts.length || taken.has(read.charts[0].chart_id)) return;
    this.charts = renumbered([...this.charts, ...read.charts]);
    this.editing = edit ? this.charts.length - 1 : null;
    this.changed({ chrome: true });
  }

  /** Take a chart away, by its place. */
  remove(index) {
    this.charts = renumbered(this.charts.filter((_, k) => k !== index));
    this.editing = null;
    this.changed({ chrome: true });
  }

  /** Change a chart: its kind, what it charts, or its scale. */
  change(index, patch) {
    if (!this.charts[index]) return;
    this.charts = this.charts.map((chart, k) => (k === index ? { ...chart, ...patch } : chart));
    this.editing = index;
    this.changed();
  }

  /** Show a stretch of the playhead's time on every chart ([from, to]), or the whole of the runs (null). */
  setWindow(window) {
    const { start, end } = this.view.player;
    const next = window && window[1] > window[0] ? [Math.max(start, window[0]), Math.min(end, window[1])] : null;
    this.window = next && next[1] > next[0] && !(next[0] === start && next[1] === end) ? next : null;
    this.view.onAddress?.();
    this.layout();
  }

  /** Show a stretch `factor` times as long, about the playhead where it lies in the stretch shown, else about its middle. */
  zoom(factor) {
    const { start, end, time } = this.view.player, [from, to] = this.window ?? [start, end];
    const length = Math.min(end - start, (to - from) * factor), about = time >= from && time <= to ? time : (from + to) / 2;
    const left = Math.min(Math.max(start, about - ((about - from) / (to - from || 1)) * length), end - length);
    this.setWindow([left, left + length]);
  }

  /** After a change of what is chosen: the address, the charts, and where asked the card (its door says how many). */
  changed({ chrome = false } = {}) {
    this.specs = this.readFor = null;
    this.view.onAddress?.();
    if (chrome) {
      this.view.onChrome?.(); // the card is built again, and with it `sync`
      this.view.onPanel?.(); // and the picture's room, which the bench takes from
    } else this.sync();
  }

  // ------------------------------------------------------------ reading

  /** What the charts are read for: the runs shown, how they are lined up, and the charts chosen. */
  signature() {
    const view = this.view;
    return `${view.arms.map((arm) => arm.run.id).join(",")}\n${view.lining.choice?.id ?? ""}\n${formatCharts({ charts: this.charts })}`;
  }

  /** What every chart shares that the page does not choose (src/charts/sheet.js: contextOf), with the stretch of time shown and the page's theme. */
  context() {
    const view = this.view;
    return { ...contextOf({ pkg: view.pkg, runs: view.arms.map((arm) => arm.run), lining: view.lining, series: view.series, timeline: view.player.run }), window: this.window, theme: this.theme() };
  }

  theme() {
    return THEMES[this.view.stage?.palette?.dark ? "dark" : "light"];
  }

  /** Read what the charts chosen need, then draw them. A reading the arms or the choice have left behind draws nothing. */
  async refresh() {
    const view = this.view, token = ++this.token, signature = this.signature();
    if (!view.built) return;
    const context = this.context(), arms = view.arms, specs = [];
    this.busy = true;
    this.say();
    for (const chart of this.charts) specs.push(await specOf(chart, context));
    if (token !== this.token || arms !== view.arms) return;
    this.specs = specs;
    this.readFor = signature;
    this.busy = false;
    this.layout();
    view.stage?.invalidate?.();
  }

  /**
   * The sheet of the charts chosen (all of them, or the one at `only`) as a file would hold it: { svg, csv, scene }
   * (src/charts/sheet.js). What the page saves, and what the command line writes for the same request.
   */
  async sheet({ only = null, width, plotHeight = PLOT_HEIGHT, theme = this.theme().id } = {}) {
    const context = { ...this.context(), width, plotHeight, theme: THEMES[theme] }, specs = [];
    for (const [k, chart] of this.charts.entries()) if (only === null || only === k) specs.push(await specOf(chart, context));
    const sheet = drawSheet(specs, context);
    return { svg: sheetSvg(sheet), csv: () => csvOf(specs, context), scene: sheet.scene, sheet };
  }

  // ------------------------------------------------------------ the bench on the page

  /** The page's frame, where the bench's box stands; null without a page. */
  frame() {
    return this.root?.querySelector?.(".frame") ?? null;
  }

  /**
   * Bring the bench in step with the view: shown where it is open and the view stands, read again where the runs, the
   * lineup or the charts have changed. Called whenever the card is built, and when the view is shown.
   */
  sync() {
    const view = this.view, frame = this.frame();
    const shown = this.open && Boolean(view.active) && Boolean(view.built) && !view.failed && Boolean(frame);
    if (!shown) {
      if (this.box) this.box.hidden = true;
      frame?.classList.remove("has-bench");
      return;
    }
    if (!this.box) this.mount(frame);
    this.box.hidden = false;
    this.box.classList.toggle("is-wide", this.wide);
    frame.classList.add("has-bench");
    this.place();
    this.head();
    if (this.readFor !== this.signature()) this.refresh();
    else this.layout();
  }

  mount(frame) {
    this.bar = h("div", { class: "sp-bench-bar" });
    this.runsLine = h("p", { class: "sp-bench-runs" });
    this.status = h("p", { class: "sp-bench-said", role: "status" });
    this.copyBox = h("div", { class: "sp-bench-copy", hidden: true });
    this.list = h("div", { class: "sp-bench-list" });
    this.axis = h("div", { class: "sp-bench-axis", "aria-hidden": "true" });
    // The charts and the axis under them stand in one box that scrolls, the axis kept at its foot: so they are one
    // width, whatever a scroll bar takes, and a time is at one place across on all of them. The ruler is that width.
    this.ruler = h("div", { class: "sp-bench-ruler", "aria-hidden": "true" });
    this.box = h("section", { class: "sp-bench card", "aria-label": "Charts", hidden: true }, h("header", { class: "sp-bench-head" }, this.bar, this.runsLine, this.status, this.copyBox), h("div", { class: "sp-bench-scroll" }, this.ruler, this.list, this.axis));
    frame.append(this.box);
    // The charts are drawn for the bench's own width: drawn again when it changes.
    const Observer = this.document?.defaultView?.ResizeObserver;
    if (Observer) {
      let width = 0;
      this.observer = new Observer(() => {
        const now = this.width();
        if (now === width || this.box.hidden) return;
        width = now;
        this.layout();
        this.room();
      });
      this.observer.observe(this.ruler);
    }
    // The page moves the timeline when a part's panel opens, and again when the panel's sheet settles at its height
    // (a class and a property of the frame, which the page sets): the bench's foot follows at the next frame.
    const view = this.document?.defaultView, Mutations = view?.MutationObserver;
    if (Mutations) {
      this.mutations = new Mutations(() => view.requestAnimationFrame(() => this.place()));
      this.mutations.observe(frame, { attributes: true, attributeFilter: ["class", "style"] });
    }
  }

  /** The width a chart is drawn at: the room the charts have across, in whole pixels. */
  width() {
    // Of the exact width: offsetWidth is rounded, and a chart drawn a part of a pixel wider than its place is shown scaled down.
    return Math.floor(this.ruler?.getBoundingClientRect().width ?? 0);
  }

  /** The bench's head: what can be added, the stretch of time, saving all, its size, and the way out; then the runs. */
  head() {
    const view = this.view;
    // What can be added (`addable`): each a chart in the form ({ kind, series }), offered by its place in this list.
    const offers = [], groups = this.addable().map((group) => h("optgroup", { label: group.label }, ...group.options.map((offer) => h("option", { value: String(offers.push(offer) - 1) }, offer.label))));
    const add = h("select", { class: "run-select sp-bench-add", "aria-label": "Add a chart", onchange: (event) => { const offer = offers[Number(event.target.value)]; event.target.value = ""; if (offer) this.add(offer.form, { edit: Boolean(offer.edit) }); } }, h("option", { value: "", selected: true }, "Add a chart…"), ...groups);
    const button = (cls, label, says, press, more = {}) => h("button", { type: "button", class: cls, "aria-label": says, title: says, onclick: press, ...more }, label);
    // The keyboard stays on the control it was on: the head is made again whenever the card is.
    const focused = this.root?.activeElement, held = focused && this.bar.contains(focused) ? [...focused.classList].find((name) => name.startsWith("sp-bench-")) : null;
    queueMicrotask(() => held && this.bar.querySelector(`.${held}`)?.focus({ preventScroll: true }));
    this.bar.replaceChildren(
      h("h2", { class: "sp-bench-title" }, "Charts"),
      add,
      h("span", { class: "sp-bench-group", role: "group", "aria-label": "The stretch of time shown" }, button("sp-bench-zoom-in", "Zoom in", "Show half as long a stretch of time", () => this.zoom(0.5)), button("sp-bench-zoom-out", "Zoom out", "Show twice as long a stretch of time", () => this.zoom(2)), button("sp-bench-whole", "Whole run", "Show the whole of the runs again", () => this.setWindow(null))),
      h("span", { class: "sp-bench-group", role: "group", "aria-label": "Save every chart" }, h("span", { class: "sp-bench-label" }, "Save all"), ...this.saveButtons(null)),
      button("sp-bench-wide", "Wide", "Lay the charts over the picture, as wide as the page", () => ((this.wide = !this.wide), this.sync(), this.view.onPanel?.()), { "aria-pressed": String(this.wide) }),
      button("sp-bench-close", "Close", "Close the charts", () => this.toggle(false))
    );
    // The runs, told apart as the card tells them apart; lined up, how, in the card's own words.
    const words = this.context().words;
    this.runsLine.replaceChildren(...view.arms.map((arm, k) => h("span", { class: "sp-bench-arm" }, h("span", { class: `sp-bench-key sp-arm-${k}`, "aria-hidden": "true" }), h("span", { class: "sp-bench-run" }, arm.label))), ...(words.lineup ? [h("span", { class: "sp-bench-lineup" }, words.lineup)] : []));
  }

  /** The three controls that save: every chart (`index` null), or one. */
  saveButtons(index) {
    const what = index === null ? "every chart" : "this chart";
    return [["svg", "SVG", `Save ${what} as an SVG picture`], ["png", "PNG", `Save ${what} as a PNG picture`], ["csv", "CSV", `Save the samples ${index === null ? "the charts plot" : "this chart plots"} as CSV`]].map(([kind, label, says]) => h("button", { type: "button", class: `sp-bench-save sp-bench-save-${kind}`, "aria-label": says, title: says, onclick: () => this.save(kind, index) }, label));
  }

  /** What the bench says under its head: that it reads, the stretch of time shown, what an address asked for that it could not read, and what the last saving said. */
  say() {
    if (!this.status) return;
    const { start, end, time } = this.view.player, lines = [];
    if (this.busy) lines.push("Reading the saved samples.");
    if (this.window) lines.push(`Showing ${seconds(this.window[0])} to ${seconds(this.window[1])} of ${seconds(start)} to ${seconds(end)}.${time < this.window[0] || time > this.window[1] ? ` The playhead, at ${seconds(time)}, lies outside it.` : ""}`);
    else if (this.drawn.some((item) => item.built.timed)) lines.push("A press on a chart goes to that time. A drag across one shows that stretch of time alone.");
    lines.push(...this.problems);
    // A package opened from a folder the visitor chose has no address: no link can carry its charts, and the bench says so.
    if (this.charts.length && !this.view.onAddress) lines.push("This package was opened from a folder of this machine, which has no address: a link cannot carry these charts.");
    if (this.said) lines.push(this.said.says);
    const text = lines.join(" ");
    if (this.status.textContent !== text) this.status.textContent = text;
    const copy = this.said?.copy ?? null, picture = this.said?.picture ?? null;
    this.copyBox.hidden = !(copy || picture);
    if (this.copyBox.hidden) return void this.copyBox.replaceChildren();
    if (this.copyBox.dataset.for === this.said.name) return;
    this.copyBox.dataset.for = this.said.name;
    this.copyBox.replaceChildren(copy ? h("textarea", { class: "sp-bench-copy-text", readOnly: true, rows: 4, "aria-label": `The text of ${this.said.name}`, value: copy }) : h("img", { class: "sp-bench-copy-picture", alt: `The picture ${this.said.name}`, src: picture }), h("button", { type: "button", class: "sp-bench-copy-close", onclick: () => ((this.said = null), this.say()) }, "Done"));
  }

  /** Draw the charts for the bench's width as it now is, and the axis under them. */
  layout() {
    if (!this.box || this.box.hidden || !this.specs || this.readFor !== this.signature()) return;
    const width = this.width();
    if (width < 160) return;
    // Drawn once for what it is drawn from: the card is built again far more often than a chart changes.
    const laid = `${this.readFor}\n${width}\n${this.theme().id}\n${this.window?.join(":") ?? ""}\n${this.view.player.start}:${this.view.player.end}`;
    if (laid === this.laid && this.specs === this.laidSpecs) return void this.say();
    this.laid = laid;
    this.laidSpecs = this.specs;
    const context = { ...this.context(), width, plotHeight: PLOT_HEIGHT }, env = (this.env = envOf(context));
    const focused = this.root?.activeElement, held = focused && this.list.contains(focused) ? { chart: Number(focused.closest(".sp-bench-chart")?.dataset.chart), cls: [...focused.classList].find((name) => name.startsWith("sp-bench-")) ?? null } : null;
    this.drawn = this.specs.map((spec, index) => this.figure(spec, index, env));
    this.list.replaceChildren(...(this.drawn.length ? this.drawn.map((item) => item.figure) : [h("p", { class: "sp-bench-empty" }, "No chart is chosen. Add one above.")]));
    // Under the charts the axis names four events at most, and on a phone's width none, so that it leaves the charts
    // their room: the card lists them all, and a saved sheet names every one.
    const axis = drawAxis(env, { lineup: context.words.lineup, most: width < 420 ? 0 : 4 });
    this.axis.hidden = !this.drawn.some((item) => item.built.timed);
    this.axis.replaceChildren(domOf(treeOf({ width, height: axis.height, items: axis.items })));
    // The axis stands over the foot of the box that scrolls: what is scrolled into sight stops above it, not under it.
    this.box.style.setProperty("--sp-axis", `${this.axis.hidden ? 0 : Math.ceil(axis.height) + 8}px`);
    // The keyboard stays on the chart it was on, at the control it was on where that still stands.
    if (held && Number.isInteger(held.chart)) {
      const figure = this.drawn[Math.min(held.chart, this.drawn.length - 1)]?.figure;
      ((held.cls && figure?.querySelector(`.${held.cls}`)) || figure)?.focus({ preventScroll: true });
    }
    this.follow(true);
    this.say();
  }

  /** One chart as it stands on the bench: its picture, its cursor, and its own controls. */
  figure(spec, index, env) {
    const view = this.view, built = drawChart(spec, env), plot = built.plot;
    const pic = domOf(treeOf({ width: env.width, height: built.height, items: built.items }));
    pic.classList.add("sp-bench-pic");
    pic.setAttribute("aria-hidden", "true"); // the figure it stands in says the chart in words, once
    const item = { built, figure: null, pic, cursor: null, markers: [], pick: null, x: null };
    const timeAt = (event) => {
      const box = pic.getBoundingClientRect(), x = ((event.x - box.left) * env.width) / (box.width || 1); // `event.x` is where the press was in the window, as the box is given
      return env.from + (Math.min(1, Math.max(0, (x - plot.x) / plot.w)) * (env.to - env.from));
    };
    if (built.timed) {
      // The cursor is an element of the page laid over the picture, not a mark in it: moving it draws no chart again,
      // however many points the charts hold.
      item.cursor = h("div", { class: "sp-bench-cursor", "aria-hidden": "true", style: `top:${(plot.y / built.height) * 100}%;height:${(plot.h / built.height) * 100}%` });
      item.pick = svg("rect", { class: "sp-bench-pick", y: plot.y, height: plot.h, style: "display:none" });
      pic.append(item.pick);
      // A press goes to its time; a drag across shows that stretch of time alone.
      let from = null;
      pic.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) return;
        from = { x: event.x, time: timeAt(event) };
        try {
          pic.setPointerCapture(event.pointerId);
        } catch {}
      });
      pic.addEventListener("pointermove", (event) => {
        if (!from || Math.abs(event.x - from.x) < DRAG) return;
        const a = plot.x + ((from.time - env.from) * plot.w) / (env.to - env.from), b = plot.x + ((timeAt(event) - env.from) * plot.w) / (env.to - env.from);
        item.pick.setAttribute("x", Math.min(a, b));
        item.pick.setAttribute("width", Math.abs(b - a));
        item.pick.style.display = "";
      });
      pic.addEventListener("pointerup", (event) => {
        if (!from) return;
        const began = from, to = timeAt(event);
        from = null;
        item.pick.style.display = "none";
        if (Math.abs(event.x - began.x) >= DRAG) this.setWindow([Math.min(began.time, to), Math.max(began.time, to)]);
        else view.seek(to);
      });
      pic.addEventListener("pointercancel", () => ((from = null), (item.pick.style.display = "none")));
    } else if (built.markerAt) {
      // One quantity against another has no time across it: a ring marks, for each run, the pair saved last at or before the playhead.
      item.markers = view.arms.map((arm) => ({ arm: arm.k, ring: svg("circle", { class: `sp-bench-marker sp-arm-${arm.k}`, r: 5, style: "display:none" }) }));
      pic.append(...item.markers.map((marker) => marker.ring));
      pic.addEventListener("click", (event) => {
        const box = pic.getBoundingClientRect(), time = built.timeNear(((event.x - box.left) * env.width) / (box.width || 1), ((event.y - box.top) * built.height) / (box.height || 1));
        if (time !== null) view.seek(time);
      });
    }
    item.figure = h("figure", { class: "sp-bench-chart", tabIndex: 0, dataset: { chart: String(index), id: spec.chart_id ?? "", kind: spec.kind }, "aria-label": `Chart ${index + 1} of ${this.specs.length}: ${built.says}`, onkeydown: (event) => this.keys(event) }, this.tools(spec, index, built), h("div", { class: "sp-bench-plotbox" }, pic, item.cursor));
    return item;
  }

  /** The keys of a chart in focus: the arrows step the playhead as the timeline's do, + and - change the stretch of time, 0 or Escape show the whole. */
  keys(event) {
    if (event.target !== event.currentTarget) return; // a control of the chart has the keyboard
    const player = this.view.player;
    if (event.key === "ArrowLeft") player.step(-1);
    else if (event.key === "ArrowRight") player.step(1);
    else if (event.key === "+" || event.key === "=") this.zoom(0.5);
    else if (event.key === "-") this.zoom(2);
    else if (event.key === "0" || event.key === "Escape") this.setWindow(null);
    else return;
    event.preventDefault();
  }

  /**
   * What a chart charts as its controls list it, each a series of the form: a series that names no entity is every
   * entity of its track, each listed by name, with the member and what is worked out as the series has them. A series
   * of a track the runs shown do not offer is listed as it was asked, so that it can be taken out.
   */
  listed(index) {
    const items = [...this.offered(), ...this.offeredMembers()];
    return (this.charts[index]?.series ?? []).flatMap((one) => {
      const parts = one.entity_id ? [] : items.filter((item) => item.track_id === one.track_id);
      return parts.length ? parts.map((item) => ({ ...item.series, member_id: one.member_id, worked: one.worked })) : [one];
    });
  }

  /**
   * What "Add a quantity…" offers a chart: [{ label, series }], each a series of the form that the chart, as its
   * controls list it, does not have. A quantity that lists members is offered once for each part, with the member a
   * new series starts with (`memberFor`: the first the chart has not), until the chart has every member of it.
   */
  addableTo(index) {
    const items = this.offered(), listed = this.listed(index);
    const unit = (item) => (item.unit && item.unit !== "1" ? ` (${item.unit})` : ""), workedWords = (kind) => (kind === "turns" ? "turns a second" : "rate of change");
    const same = (one, item, worked = null) => one.track_id === item.track_id && !one.member_id && (one.entity_id ?? item.entity_id) === item.entity_id && (one.worked ?? null) === worked;
    const members = this.offeredMembers().map((item) => ({ item, member: this.memberFor(item, listed) })).filter(({ member }) => member).map(({ item, member }) => ({ item, series: { ...item.series, member_id: member.member_id }, label: `${item.label}: ${member.label}` }));
    return [
      ...items.filter((item) => !listed.some((one) => same(one, item))).map((item) => ({ label: `${item.label}${unit(item)}`, series: item.series })),
      ...members.map(({ item, series, label }) => ({ label: `${label}${unit(item)} · one of ${item.members.length} members`, series })),
      ...items.flatMap((item) => item.worked.filter((worked) => !listed.some((one) => same(one, item, worked))).map((worked) => ({ label: `${item.label}: ${workedWords(worked)}`, series: { ...item.series, worked } }))),
      ...members.flatMap(({ item, series, label }) => item.worked.map((worked) => ({ label: `${label}: ${workedWords(worked)}`, series: { ...series, worked } }))),
    ];
  }

  /**
   * Chart another member of a quantity that lists members: of the series at `place` among the chart's series as its
   * controls list them. A member the quantity does not list changes nothing.
   */
  setMember(index, place, memberId) {
    const listed = this.listed(index), one = listed[place];
    if (!one || !this.view.membersOf?.(one.track_id)?.some((member) => member.member_id === memberId)) return;
    this.change(index, { series: listed.map((series, k) => (k === place ? { ...series, member_id: memberId } : series)) });
  }

  /**
   * The kinds a chart made ready (`spec`) can be drawn as: [{ id, label, why }], `why` the kind's own words where it
   * cannot (src/charts/kinds.js: refuses). A pair takes exactly two series. The controls list each part as a series of
   * its own, so a pair is judged of the chart as listed, and `setKind` writes it so.
   */
  kindsFor(spec, index) {
    const arms = this.view.arms.length, listed = this.listed(index);
    const apart = listed.length === spec.rows.length ? spec.rows.map((row, of) => ({ ...row, of })) : spec.rows;
    return KIND_NAMES.map((id) => ({ id, label: KINDS[id].label, why: !spec.rows.length ? null : id === "pair" && spec.kind !== "pair" ? KINDS.pair.refuses(apart, arms, listed.length) : KINDS[id].refuses(spec.rows, arms, spec.asked) }));
  }

  /** Draw a chart as another kind. As a pair, its series are written as the controls list them, each part named. */
  setKind(index, kind) {
    this.change(index, kind === "pair" ? { kind, series: this.listed(index) } : { kind });
  }

  /** A chart's own controls: what it is drawn as, what it charts, its scale, saving it, and taking it away. */
  tools(spec, index, built) {
    const chart = this.charts[index], listed = this.listed(index), ofMembers = this.offeredMembers();
    const labelOf = (one) => spec.rows.find((row) => row.track_id === one.track_id && (!one.entity_id || row.entity_id === one.entity_id) && (row.member_id ?? null) === (one.member_id ?? null) && (row.worked ?? null) === (one.worked ?? null))?.label ?? `${one.track_id}${one.member_id ? `/${one.member_id}` : ""}`;
    // A series of a quantity that lists members has a choice of its member beside it: every member of the quantity,
    // by label, the one charted chosen. Where the series names none, or one the quantity does not list, none is chosen.
    const memberOf = (one, k) => {
      const of = ofMembers.find((item) => item.track_id === one.track_id && (one.entity_id ?? item.entity_id) === item.entity_id);
      if (!of) return null;
      const known = of.members.some((member) => member.member_id === one.member_id);
      return h("select", { class: "run-select sp-bench-member", "aria-label": `The member of ${of.label} charted`, onchange: (event) => this.setMember(index, k, event.target.value) }, ...(known ? [] : [h("option", { value: "", selected: true, disabled: true }, "Choose a member…")]), ...of.members.map((member) => h("option", { value: member.member_id, selected: member.member_id === one.member_id }, member.label)));
    };
    // The kind it is drawn as: the one asked for, or the viewer's default where none, or none the table has, was asked for.
    const kinds = h("select", { class: "run-select sp-bench-kind", "aria-label": "Draw it as", onchange: (event) => this.setKind(index, event.target.value) }, ...this.kindsFor(spec, index).map(({ id, label, why }) => h("option", { value: id, selected: spec.kind === id, disabled: Boolean(why) && spec.kind !== id, title: why || label }, label)));
    // How a series' quantity is modelled, as the first run that states an entry of it says: a press opens that entry's card.
    const modelled = (one) => {
      const arm = this.view.arms.find((item) => entriesOf(item.run).some((entry) => Array.isArray(entry.applies_to?.tracks) && entry.applies_to.tracks.includes(one.track_id)));
      const entry = arm ? entriesOf(arm.run).find((item) => Array.isArray(item.applies_to?.tracks) && item.applies_to.tracks.includes(one.track_id)) : null;
      return entry ? h("button", { type: "button", class: "sp-bench-modelled", title: `How ${labelOf(one)} is modelled: the run's own words`, onclick: (event) => emit(event.currentTarget, "cells-select", { id: entryCardId(arm.run.id, entry.id) }) }, "How it is modelled") : null;
    };
    const charted = h("ul", { class: "sp-bench-series" }, ...listed.map((one, k) => h("li", {}, h("span", {}, labelOf(one)), memberOf(one, k), modelled(one), listed.length > 1 ? h("button", { type: "button", class: "sp-bench-take", "aria-label": `Take ${labelOf(one)} out of this chart`, onclick: () => this.change(index, { series: listed.filter((_, n) => n !== k) }) }, "Take out") : null)));
    const more = this.addableTo(index);
    const adding = h("select", { class: "run-select sp-bench-more", "aria-label": "Add a quantity to this chart", onchange: (event) => { const found = more[Number(event.target.value)]; if (found) this.change(index, { series: [...listed, found.series] }); } }, h("option", { value: "", selected: true }, "Add a quantity…"), ...more.map((found, k) => h("option", { value: String(k) }, found.label)));
    // A scale of its own, where the chart has one axis up: the data's range, or two numbers set by hand.
    let scale = null;
    if ((spec.kind === "line" || spec.kind === "pair") && !built.refused) {
      const range = spec.rows.slice(spec.kind === "pair" ? 1 : 0).flatMap((row) => row.parts).filter((part) => part.extent.count), low = Math.min(...range.map((part) => part.extent.low)), high = Math.max(...range.map((part) => part.extent.high));
      const set = (box) => {
        const [least, most] = [...box.querySelectorAll("input")].map((input) => Number(input.value));
        if (Number.isFinite(least) && Number.isFinite(most) && most > least) this.change(index, { scale: [least, most] });
      };
      const field = (label, value) => h("label", {}, h("span", {}, label), h("input", { type: "number", step: "any", value: String(value), "aria-label": `${label} of the scale`, onchange: (event) => set(event.target.closest(".sp-bench-scale")) }));
      scale = h("div", { class: "sp-bench-scale" }, h("label", {}, h("span", {}, "Scale"), h("select", { class: "run-select sp-bench-scale-kind", "aria-label": "Scale", onchange: (event) => this.change(index, { scale: event.target.value === "set" && range.length ? [low, high > low ? high : low + 1] : null }) }, h("option", { value: "", selected: !chart.scale }, "The data's range"), h("option", { value: "set", selected: Boolean(chart.scale) }, "Set by hand"))), ...(chart.scale ? [field("Least", chart.scale[0]), field("Greatest", chart.scale[1])] : []));
    }
    return h(
      "div",
      { class: "sp-bench-tools" },
      h("details", { class: "sp-bench-edit", open: this.editing === index, ontoggle: (event) => (this.editing = event.target.open ? index : this.editing === index ? null : this.editing) }, h("summary", { class: "sp-bench-change" }, "Change"), h("div", { class: "sp-bench-fields" }, h("label", {}, h("span", {}, "Draw it as"), kinds), h("div", {}, h("span", { class: "sp-bench-label" }, "It charts"), charted, adding), scale)),
      h("span", { class: "sp-bench-group", role: "group", "aria-label": "Save this chart" }, ...this.saveButtons(index)),
      h("button", { type: "button", class: "sp-bench-remove", "aria-label": "Take this chart away", onclick: () => this.remove(index) }, "Remove")
    );
  }

  /**
   * Move the cursor to the playhead: one line on every chart that has the time axis, and a ring on each run's pair of
   * a chart that has not. Nothing is drawn again for it. While the run plays past the stretch of time shown, the
   * stretch follows it, a whole stretch at a time.
   */
  follow(now = false) {
    const env = this.env, view = this.view;
    if (!env || !this.box || this.box.hidden) return;
    const time = view.player.time;
    if (!now && this.window && view.player.playing && (time > env.to || time < env.from)) {
      const length = env.to - env.from, from = Math.min(Math.max(view.player.start, time), view.player.end - length);
      return this.setWindow([from, from + length]);
    }
    const inside = time >= env.from && time <= env.to;
    for (const item of this.drawn) {
      if (item.cursor) {
        const plot = item.built.plot, x = inside ? plot.x + ((time - env.from) * plot.w) / (env.to - env.from) : null;
        if (x === item.x) continue;
        item.x = x;
        item.cursor.style.display = inside ? "" : "none";
        if (inside) item.cursor.style.left = `${(x / env.width) * 100}%`;
      }
      for (const marker of item.markers) {
        const at = item.built.markerAt(marker.arm, view.timeOf(view.arms[marker.arm]));
        marker.ring.style.display = at ? "" : "none";
        if (at) (marker.ring.setAttribute("cx", at.x), marker.ring.setAttribute("cy", at.y));
      }
    }
    if (this.window && !view.player.playing) this.say();
  }

  // ------------------------------------------------------------ saving

  /** Save every chart (`index` null) or one, as "svg", "png" or "csv": the sheet a file holds, at the width the bench shows it. */
  async save(kind, index) {
    const width = Math.max(320, this.width() || 960), made = await this.sheet({ only: index, width });
    const pkg = this.view.pkg, name = `${fileName(pkg?.experiment?.id || pkg?.experiment?.title || "charts")}-${index === null ? "charts" : `chart-${index + 1}`}`;
    let given, picture = null;
    if (kind === "svg") given = this.saver.give(`${name}.svg`, "image/svg+xml", [made.svg]);
    else if (kind === "csv") given = this.saver.give(`${name}.csv`, "text/csv", made.csv());
    else {
      const blob = await this.saver.picture(made.scene);
      if (!blob) given = { saved: false, name: `${name}.png`, says: `${name}.png cannot be made here: this browser draws no picture off the page.`, copy: null };
      else {
        given = this.saver.give(`${name}.png`, "image/png", blob);
        // Shown inside another page, the picture itself is put on the page to be saved by hand.
        if (!given.saved) picture = await new Promise((resolve) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = () => resolve(null); reader.readAsDataURL(blob); });
      }
    }
    this.said = { ...given, picture };
    if (this.copyBox) delete this.copyBox.dataset.for;
    this.say();
    return given;
  }

  // ------------------------------------------------------------ the view's life

  /**
   * The bench never covers the timeline: its foot is set a little above the timeline's head, wherever the page has put
   * the timeline (higher on a phone, higher still over a part's panel there). Where no timeline stands, the styles'
   * own foot holds.
   */
  place() {
    const frame = this.frame(), timeline = frame?.querySelector("cells-timeline");
    if (!this.box || this.box.hidden || !frame) return;
    const stands = timeline && !timeline.hidden && timeline.getClientRects().length > 0;
    this.box.style.bottom = stands ? `${Math.max(0, Math.round(frame.getBoundingClientRect().bottom - timeline.getBoundingClientRect().top + 10))}px` : "";
  }

  /** The picture's room: on a wide window the bench stands at the picture's right, and the picture is fitted to what it leaves. */
  room(base = this.base) {
    const stage = this.view.stage, frame = this.frame();
    this.place();
    if (!stage?.setInsets || !frame) return;
    this.base = base ?? { ...(stage.insets || {}) };
    const { right = 0, bottom = 0, left = 0 } = this.base;
    const beside = this.box && !this.box.hidden && !this.wide && isWide(frame.offsetWidth);
    const mine = beside ? Math.round(frame.getBoundingClientRect().right - this.box.getBoundingClientRect().left + 12) : 0;
    stage.setInsets({ right: Math.max(right, mine), bottom, left });
  }

  /** The page laid its cards out again (the view's `roomChanged`): the insets it set are the base the bench adds to. */
  roomChanged() {
    this.room({ ...(this.view.stage?.insets || {}) });
  }

  /** The theme changed: the charts' colours are written out, so they are drawn again; the card's own chart paints its tones. */
  restyle() {
    for (const chart of this.view.card?.charts ?? []) chart.restyle?.(Boolean(this.view.stage?.palette?.dark));
    this.layout();
  }

  /** The view is left: the bench is put out of sight, and stands again when the view does. */
  rest() {
    if (this.box) this.box.hidden = true;
    this.frame()?.classList.remove("has-bench");
  }

  dispose() {
    this.view.player.removeEventListener("time", this.onTime);
    this.observer?.disconnect();
    this.mutations?.disconnect();
    this.box?.remove();
    this.frame()?.classList.remove("has-bench");
    this.box = null;
  }
}
