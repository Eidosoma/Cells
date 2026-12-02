// The card of the spatial replay's view (src/lenses/spatial.js; docs/spatial_replay_v2/SPECIFICATION.md, section
// 13.2): the experiment's question and standing, what each run shown says of its completion, the runs to show, the
// colour by value, the values at the playhead, a chart, the steps, the events, where the camera looks from, and the part
// kept in the middle.
//
// The page builds the card again whenever the view asks (`onChrome`), so the card holds no choice of its own: every
// choice lives on the view and the card reads it. What follows the playhead between two builds (its values, its
// chart's cursor, its word that the state is the one just before an event) is filled by `readout`.
//
// A new section is one method that returns its element (or null where it has nothing to show), put in its place in
// `own`'s list.

import { h } from "../ui/dom.js";
import { MEMBERS_LONG, charts, eventName, lineupWords, seconds, valueWords } from "./spatial_words.js";
import { SpatialChart } from "./spatial_chart.js";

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
    this.sideNote = null;
    this.measureLine = null;
    this.nowLine = null;
  }

  /** The card's own part, made anew: the page puts it under the card's heading. */
  own() {
    const view = this.view, experiment = view.pkg?.experiment ?? {};
    if (view.failed) {
      return h(
        "div",
        { class: "sp-controls" },
        experiment.question ? h("p", { class: "sp-question" }, experiment.question) : null,
        h("p", { class: "sp-failed", role: "status" }, view.failed.words),
        view.failed.problems.length ? h("ul", { class: "sp-problems" }, ...view.failed.problems.slice(0, 12).map((problem) => h("li", {}, h("code", {}, problem.code), ` ${problem.says}`))) : null
      );
    }
    if (!view.built) return h("div", { class: "sp-controls" }, h("p", { class: "sp-standing" }, "Reading the experiment."));
    const judged = experiment.judgement?.judged ? `Judged: ${experiment.judgement.answer}` : "Not judged";
    this.sideNote = h("p", { class: "sp-side", role: "status", hidden: view.player.side !== "before" }, "Shown just before the event: the state the run had up to that time.");
    queueMicrotask(() => this.readout()); // its cells are filled once it stands
    return h(
      "div",
      { class: "sp-controls" },
      h("p", { class: "sp-question" }, experiment.question),
      h("p", { class: "sp-standing" }, `${experiment.status} · ${judged}`),
      ...this.completionRows(),
      ...this.refusedWords().map((words) => h("p", { class: "sp-refused", role: "status" }, words)),
      this.armChoice(),
      this.lineupChoice(),
      // Where nothing is drawn, the traces are the view: first, above the values at the playhead.
      view.traced ? this.traces() : null,
      // Above the values: in sight when the legend takes its room for a scale.
      this.colourControl(),
      this.table(),
      this.sideNote,
      this.measureSection(),
      view.traced ? null : this.chartOf(),
      this.steps(),
      this.events(),
      this.presetChoice(),
      this.followChoice()
    );
  }

  /**
   * Where the camera looks from (camera_presets@1): the opening view, or a view a run declares, by its label (with its
   * run's, where two are shown). While one is chosen the card says what it follows and whose it is; once the visitor
   * moves the camera, the control says it was left, and where the camera stands now.
   */
  presetChoice() {
    const view = this.view, choices = view.presets();
    if (!choices.length) return null;
    const chosen = view.preset?.id ?? "", left = view.presetLeft;
    const words = left ? `You moved the camera, so it no longer looks from “${left}”. Choose it again to go back to it.` : view.presetWords();
    return [
      h(
        "label",
        { class: "sp-choice sp-preset" },
        h("span", {}, "Look from"),
        h(
          "select",
          { class: "run-select", "aria-label": "Look from", onchange: (event) => view.setPreset(event.target.value || null) },
          h("option", { value: "", selected: !chosen && !left }, "The opening view"),
          ...choices.map((choice) => h("option", { value: choice.id, selected: chosen === choice.id }, choice.label)),
          ...(left ? [h("option", { value: "moved", selected: true, disabled: true }, "Where you moved the camera")] : [])
        )
      ),
      words ? h("p", { class: "sp-preset-words", role: "status" }, words) : null,
    ];
  }

  /** Which runs are shown, where the package has more than two: the first, and the one beside it, or none. */
  armChoice() {
    const view = this.view;
    if (view.runs.length <= 2) return null;
    return h(
      "div",
      { class: "sp-arms" },
      ...[0, 1].map((k) =>
        h("label", { class: "sp-choice" }, h("span", {}, k ? "Beside it" : "Run"), h("select", { class: "run-select", onchange: (event) => view.setArms(view.arms.map((arm, n) => (n === k ? event.target.value : arm.run.id)).filter((id, n, all) => id && all.indexOf(id) === n)) }, ...(k ? [h("option", { value: "", selected: !view.arms[1] }, "Nothing")] : []), ...view.runs.map((item) => h("option", { value: item.id, selected: view.arms[k]?.run === item }, item.label))))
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
        { class: "run-select", "aria-label": "Colour by", "aria-busy": view.reading ? "true" : null, onchange: (event) => view.setColour(event.target.value) },
        h("option", { value: "", selected: !view.colourChoice }, "Nothing"),
        ...choices.map((choice) => h("option", { value: choice.id, selected: view.colourChoice === choice.id, disabled: !choice.offered, title: choice.why || choice.label }, words(choice)))
      )
    ), members ? this.memberChoice(view.colourChoice, "Colour by the member", "sp-colour-member") : null, refused];
  }

  /** A choice of one member of a quantity that lists members, by label: the lens's choice for that quantity (setMember). */
  memberChoice(trackId, words, className) {
    const view = this.view, members = view.membersOf(trackId), chosen = view.memberOf(trackId)?.member_id;
    return h(
      "label",
      { class: `sp-choice ${className}` },
      h("span", {}, words),
      h("select", { class: "run-select", "aria-label": words, "aria-busy": view.reading ? "true" : null, onchange: (event) => view.setMember(trackId, event.target.value) }, ...members.map((member) => h("option", { value: member.member_id, selected: member.member_id === chosen }, member.label)))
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
    const whole = (track) => (track.entities.length === 1 ? (arms.map((arm) => arm.run.entities.get(track.entities[0])).find((entity) => entity?.instance_kind === "context") ?? null) : null);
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
   * The values at the playhead: one row for each track any arm records (`rows`), one column for each arm, a context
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
        const listed = Boolean(track.members) && track.entities.length === 1;
        const cells = arms.map((arm, k) => h("strong", { class: listed && arms.length > 1 ? `sp-arm-${k}` : null }, ""));
        // Every member of a quantity of one part, where its list is long: under its row, filled while it is open.
        const all = listed && track.members.length > MEMBERS_LONG ? h("details", { class: "sp-all-members", ontoggle: () => this.readout() }, h("summary", {}, `All ${track.members.length} members`), h("div", { class: "sp-member-lists" })) : null;
        this.cells.push({ track, cells, all });
        // A track of one number for one entity can be charted: its name is the control that charts it.
        const charted = charts(track);
        const name = charted ? h("button", { class: "sp-name", type: "button", "aria-pressed": String(track.id === view.plot), title: track.declared.quantity?.meaning || track.label, onclick: () => view.setPlot(track.id) }, track.label) : h("span", { class: "sp-name sp-plain" }, track.label);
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
    return [track.members ? this.memberChoice(track.id, "Chart the member", "sp-chart-member") : null, this.charts[0].element];
  }

  /** A chart of one track over the runs shown, on the playhead's time; of one quantity's member, the one chosen. */
  chartFor(track) {
    const view = this.view;
    return new SpatialChart({ track, member: track.members ? view.memberOf(track.id) : null, runs: view.arms.map((arm) => arm.run), series: view.series, player: view.player, seek: (time) => view.seek(time), at: (k, time) => view.lining.playheadOf(k, time) });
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

  /** Steps along the saved samples of the stream the timeline's keys step along. */
  steps() {
    const player = this.view.player;
    return h(
      "div",
      { class: "sp-steps", role: "group", "aria-label": "Saved samples" },
      h("button", { type: "button", onclick: () => player.step(-1) }, "Sample before"),
      h("button", { type: "button", onclick: () => player.step(1) }, "Sample after")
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
          { class: "sp-event-row" },
          h("button", { type: "button", class: "sp-event-go", title: event.says, onclick: () => (player.pause(), player.seek(event.time, "at")) }, `${seconds(event.time)} · ${event.label}`),
          event.exact ? h("button", { type: "button", class: "sp-event-before", "aria-label": `Just before: ${event.label}`, onclick: () => (player.pause(), player.seek(event.time, "before")) }, "Just before") : null
        )
      )
    );
  }

  /** Which part the picture is centred on: the run's own origin, or a part that has a frame. */
  followChoice() {
    const view = this.view, followable = [...view.arms[0].run.entities.values()].filter((entity) => entity.frame_id);
    if (!followable.length) return null;
    return h("label", { class: "sp-choice" }, h("span", {}, "Keep in the middle"), h("select", { class: "run-select", "aria-label": "Keep in the middle", onchange: (event) => view.setFollow(event.target.value) }, h("option", { value: "", selected: !view.follow }, "The run's own origin"), ...followable.map((entity) => h("option", { value: entity.id, selected: view.follow === entity.id }, entity.label))));
  }

  /** Fill the card's values and move its cursor: what follows the playhead without drawing the card again. */
  readout() {
    const view = this.view, side = view.player.side, now = performance.now();
    for (const { track, cells, all } of this.cells) {
      // Every member, under the row, only while that list is open: written again when the playhead is still, and at
      // most four times a second while it plays, so that a long list opened costs no drawn frame its length.
      const fill = Boolean(all?.open) && (!view.player.playing || now - (all.filled ?? -Infinity) > 250), lists = [];
      const chosen = track.members ? view.memberOf(track.id)?.member_id : null;
      view.arms.forEach((arm, k) => {
        const mine = arm.run.tracks.get(track.id);
        // A track of many entities has no one value: each part's own is in its panel.
        const said = !mine ? { text: "Not recorded", title: "" } : mine.entities.length > 1 ? { text: `${mine.entities.length} parts`, title: "Choose a part to read its own value." } : valueWords(arm.run, mine, view.timeOf(arm), side, 0, chosen);
        if (cells[k].textContent !== said.text) cells[k].textContent = said.text;
        cells[k].title = said.title;
        if (fill && said.lines) lists.push(h("div", {}, view.arms.length > 1 ? h("p", { class: `sp-arm-${k}` }, arm.label) : null, h("ul", {}, ...said.lines().map((line) => h("li", {}, line)))));
      });
      if (fill) {
        all.lastChild.replaceChildren(...lists);
        all.filled = now;
      }
    }
    for (const chart of this.charts) chart.move(view.player.time);
    if (this.sideNote) this.sideNote.hidden = side !== "before";
    // The distance measured, at the playhead, or why there is none.
    if (this.measureLine) {
      const said = view.measurement()?.text ?? "";
      if (this.measureLine.textContent !== said) this.measureLine.textContent = said;
      this.measureLine.hidden = !said;
    }
    // Lined up, where each run is read now, on its own clock.
    if (this.nowLine) {
      const now = `Now ${view.arms.map((arm) => `${arm.label} at ${seconds(view.timeOf(arm))}`).join(", ")}.`;
      if (this.nowLine.textContent !== now) this.nowLine.textContent = now;
    }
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

export const CARD_STYLES = `
.sp-controls{display:grid;gap:8px;font-size:12px}
.sp-question{margin:0;font-size:13px;line-height:1.35}
.sp-standing,.sp-side{margin:0;color:var(--muted);line-height:1.4;font-size:11px}
.sp-side{border-left:2px solid #c2478f;padding-left:7px;color:var(--fg)}
.sp-completion,.sp-refused{margin:0;line-height:1.4;font-size:12px;border-left:2px solid var(--st-failed);padding-left:7px}
.sp-failed{margin:0;line-height:1.4}
.sp-problems{margin:0;padding-left:16px;display:grid;gap:4px;overflow-wrap:anywhere}
.sp-problems code{font-size:11px}
.sp-values{display:grid;gap:3px;font-variant-numeric:tabular-nums}
.sp-row{display:grid;grid-template-columns:minmax(0,1.2fr) repeat(var(--sp-arms,1),minmax(0,1fr));gap:6px;align-items:baseline}
.sp-row strong{text-align:right;font-weight:600}
.sp-head span{font-size:11px;font-weight:650;text-align:right;color:var(--muted)}
.sp-name{all:unset;cursor:pointer;color:var(--muted);text-align:left}
.sp-name[aria-pressed="true"]{color:var(--fg);font-weight:650}
.sp-name.sp-plain{cursor:default}
.sp-name:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.sp-chart{margin:2px 0}.sp-chart figcaption{font-size:11px;font-weight:650;color:var(--muted)}
.sp-chart svg{width:100%;height:64px;display:block;cursor:pointer}
.sp-chart>div{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
.sp-line{stroke-width:1.8;stroke-linejoin:round}
.sp-controls{--sp-arm-0:var(--accent);--sp-arm-1:#c5771f}
.sp-line.sp-arm-0{stroke:var(--sp-arm-0)}.sp-line.sp-arm-1{stroke:var(--sp-arm-1)}
.sp-head .sp-arm-0{color:var(--sp-arm-0)}.sp-head .sp-arm-1{color:var(--sp-arm-1)}
.sp-cursor{stroke:currentColor;stroke-width:1}.sp-event{stroke:currentColor;stroke-width:1;opacity:.55}
.sp-interval{fill:currentColor;opacity:.12}.sp-interval-row{margin:0;font-size:12px;line-height:1.4;color:var(--muted)}
.sp-steps,.sp-event-row,.sp-arms{display:flex;gap:5px}
.sp-steps button,.sp-event-row button{border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:5px 7px;font:inherit;cursor:pointer}
.sp-steps button{flex:1}.sp-event-go{flex:1;text-align:left}
.sp-events{display:grid;gap:4px}
.sp-choice{display:grid;gap:3px;flex:1}.sp-choice>span{font-size:11px;font-weight:650;color:var(--muted)}
.sp-controls .run-select{width:100%;min-width:0}
.view:has(.sp-controls){max-height:calc(100% - 148px);overflow:auto}
.sp-colour select[aria-busy="true"]{opacity:.7}
.sp-lineup-words,.sp-lineup-now,.sp-preset-words{margin:0;line-height:1.4;font-size:11px;color:var(--muted)}
.sp-lineup-now{color:var(--fg);font-variant-numeric:tabular-nums}
.sp-completion-row{display:grid;gap:4px}
.sp-traces{display:grid;gap:6px}.sp-traces-head{margin:0;font-size:11px;line-height:1.4;color:var(--muted)}
.sp-measure{display:grid;gap:5px}
.sp-measure-head{margin:0;font-size:11px;line-height:1.4;color:var(--muted)}
.sp-measured{margin:0;font-size:12px;line-height:1.4;border-left:2px solid var(--accent);padding-left:7px;font-variant-numeric:tabular-nums}
.sp-measure button{border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:5px 7px;font:inherit;cursor:pointer;justify-self:start}
.sp-group{margin-top:3px;font-size:11px;font-weight:650;color:var(--fg);border-bottom:1px solid var(--line);padding-bottom:1px}
.sp-in-group .sp-name{padding-left:8px}
.sp-members strong{grid-column:1/-1;text-align:left;font-weight:550;line-height:1.35}
.sp-members strong[class^="sp-arm-"]{border-left:2px solid currentColor;padding-left:6px}
.sp-members .sp-arm-0{color:var(--sp-arm-0)}.sp-members .sp-arm-1{color:var(--sp-arm-1)}
.sp-all-members{font-size:11px;color:var(--muted)}.sp-all-members summary{cursor:pointer}
.sp-member-lists ul{margin:2px 0 4px;padding-left:16px;display:grid;gap:1px;font-variant-numeric:tabular-nums;color:var(--fg)}
.sp-member-lists p{margin:2px 0 0;font-weight:650}
`;
