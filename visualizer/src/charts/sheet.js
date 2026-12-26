// From charts asked for (request.js) and runs opened by the reader (src/spatial/package.js) to charts drawn
// (kinds.js), with no page under it: what the page's workbench and the command line both call, so that the two draw
// the same thing.
//
//   offered(runs)                   what can be charted of the runs: each quantity of one number, by track and entity
//   offeredMembers(runs)            and each quantity that lists members, of which one member is charted at a time
//   await specOf(chart, context)    one chart of a request made ready: its rows, each read whole in every run shown
//   envOf(context)                  what every chart on a sheet shares: its width, its theme, its stretch of time
//   drawSheet(specs, context)       the charts under one another on one time axis, with what the sheet says of itself:
//                                   the experiment, its standing, the runs, the events. A scene (scene.js).
//   csvOf(specs, context)           the samples the charts plot, as text
//
// The context is the same for all of them:
//   { runs, arms, shifts, series, start, end, events, intervals, window, width, plotHeight, theme, words }
// `runs` are the runs shown, in the arms' order; `arms` their names ([{ label }]); `shifts` how far each run's own
// times are moved onto the sheet's clock (0 unless the runs are lined up at an event); `series` the Series that reads
// (src/spatial/series.js); `start`, `end`, `events` and `intervals` the playhead's own (src/spatial/playhead.js,
// timelineRun); `window` null or the stretch of time shown; `words` what the package says of itself
// ({ title, standing, example, lineup }).
//
// A sheet carries no cursor: where the playhead stands is the page's, not the chart's.

import { lineupWords, number, seconds } from "../lenses/spatial_words.js";
import { isMemberOf, memberName, numberOf } from "../lenses/spatial_population.js";
import { timelineRun } from "../spatial/playhead.js";
import { sampledName } from "../spatial/fields.js";
import { TURNS, emptySeries, extentOf, rateOf } from "../spatial/series.js";
import { GUTTER, KINDS, PAD, defaultKind, niceTicks } from "./kinds.js";
import { WORKED } from "./request.js";
import { LINE, SMALL, group, line, path, rect, svgOf, text, widthOf, wrap } from "./scene.js";

const extents = new WeakMap(), rates = new WeakMap();
const extentCached = (series) => extents.get(series) ?? (extents.set(series, extentOf(series)), extents.get(series));
function workedCached(series, worked) {
  if (!rates.has(series)) rates.set(series, {});
  return (rates.get(series)[worked] ??= rateOf(series, { per: worked === "turns" ? TURNS : 1 }));
}

/**
 * What the charts of some runs share, from the package, the runs shown and how they are lined up
 * (src/spatial/lineup.js): the part of a context that neither the page nor the command line chooses. `timeline` is the
 * playhead's own run where there is a playhead (the page's), and is made here where there is none.
 */
export function contextOf({ pkg, runs, lining, series, timeline = timelineRun(runs, { at: lining.at }) }) {
  const experiment = pkg?.experiment ?? {}, arms = runs.map((run) => ({ label: run.label }));
  // The standing is the line the page's card gives under the experiment's question.
  const standing = [experiment.status, experiment.judgement?.judged ? `Judged: ${experiment.judgement.answer}` : "Not judged"].filter(Boolean).join(" · ");
  return {
    runs,
    arms,
    shifts: runs.map((_, k) => lining.playheadOf(k, 0)),
    series,
    start: timeline.start,
    end: timeline.end,
    events: timeline.events,
    intervals: timeline.intervals ?? [],
    words: { title: experiment.title ?? null, standing, example: pkg?.example?.says ?? null, lineup: lineupWords(lining, arms) },
  };
}

/** Whether a track holds one number for each of its entities (a phase, or a quantity of one number that is on no curve's points and no surface's faces or vertices). */
const oneNumber = (track) => !track.onPoints && (track.axis ?? "entity") === "entity" && !track.members && track.layout?.value === 1 && Object.keys(track.layout).length === 1;
/** The members of a quantity that holds one number for each member of each of its entities (quantity_members@1), or null: it is charted one member at a time. */
const membersOf = (track) => (track.kind === "quantity" && !track.onPoints && (track.axis ?? "entity") === "entity" && track.members && track.layout?.value === track.members.length && Object.keys(track.layout).length === 1 ? track.members : null);
/** What can be worked out of what a track is: the rate of a cumulative quantity, and the rate and the turns a second of an unwrapped angle. */
const worksOf = (track) => (track.kind === "phase" ? ["rate", "turns"] : track.declared?.quantity?.role === "cumulative" ? ["rate"] : []);
/** Whether a track is kept at its saved samples only: any of its entries says so (`sample_only`). It has no value between two samples. */
export const samplesOnly = (track) => [...(track.entries?.values() ?? [])].some((entry) => entry?.policy?.value === "sample_only");
/**
 * What the viewer can work out of a track: the rate of a cumulative quantity, and the rate and the turns a second of
 * an unwrapped angle. Of a track kept at its saved samples only, nothing: a difference between two samples over the
 * time between them says how the value went from one to the other, and such a track has no value between them.
 */
export const workedOf = (track) => (samplesOnly(track) ? [] : worksOf(track));
/**
 * The population a track is of, by the population's id, or null for a track that lists its entities. A track of a
 * population names it in place of its entities (docs/spatial_replay_v2/POPULATIONS.md: `population_id`), and may have
 * twenty thousand members and more. The reader's own word for such a track is its population (`track.population`, the
 * population it holds); a track made by hand with its declaration alone is still known by that declaration. This is
 * the one place that asks.
 */
export const populationOf = (track) => track.population?.id ?? track.declared?.population_id ?? null;
/** How a member of a population is named in a row: as the page names it (memberName: "Body 17", "Junction 0 (joins)"). */
const memberLabel = (run, track, memberId) => (track.population ? memberName(run, track.population, numberOf(memberId)) : `Member ${numberOf(memberId)}`);
/** How many of a quantity's members a refusal names before it says how many more there are. */
const MEMBERS_SAID = 6;
const firstWith = (runs, trackId) => runs.find((run) => run.tracks.has(trackId)) ?? null;

/**
 * What can be charted of the runs shown: [{ track_id, entity_id, label, unit, category, held, worked, parts }], one
 * for each entity of each track of one number that any of the runs saved. `label` is the track's own, with the
 * entity's where the track has several; `worked` what the viewer can work out of it in any of the runs (a run that
 * keeps the track at its saved samples only has nothing worked out of it); `parts` how many entities its track has. `series` is the same as a series of the form (request.js), naming the entity only where there are several.
 * A population's track is not among them: its members are never listed one by one.
 */
export function offered(runs) {
  return eachPart(runs, (track) => (oneNumber(track) ? {} : null));
}

/**
 * The quantities of the runs shown that list members (quantity_members@1), by part, as `offered` gives the quantities
 * of one number, each with `members`, the quantity's own list ({ member_id, label }). One member of such a quantity is
 * charted at a time: `series` names none yet. They are no part of `offered`, so that a list of what can be charted
 * has one line for a quantity of a part, however many members the quantity has: its member is chosen apart.
 */
export function offeredMembers(runs) {
  return eachPart(runs, (track) => (membersOf(track) ? { members: membersOf(track) } : null));
}

/** Each part of each track of the runs that `pick` takes (it gives what more is said of the track, or null), once: what `offered` gives. */
function eachPart(runs, pick) {
  const found = [], seen = new Map();
  for (const run of runs) {
    for (const track of run.tracks.values()) {
      const more = populationOf(track) ? null : pick(track); // a population's members are not listed one by one
      if (!more) continue;
      for (const entity of track.entities) {
        const key = `${track.id}\n${entity}`, before = seen.get(key);
        if (before) {
          // Runs differ in how they keep a track: what any run shown can have worked out of it is offered, whichever
          // run stands first, since a chart that asks for it is then drawn of that run (specOf).
          for (const kind of workedOf(track)) if (!before.worked.includes(kind)) before.worked.push(kind);
          continue;
        }
        const item = { track_id: track.id, entity_id: entity, series: { track_id: track.id, entity_id: track.entities.length > 1 ? entity : null, member_id: null, worked: null }, label: track.entities.length > 1 ? `${sampledName(run, track)} · ${run.entities.get(entity)?.label ?? entity}` : sampledName(run, track), unit: track.unit ?? "1", category: Boolean(track.categories), held: [...track.entries.values()].every((entry) => entry?.policy.value === "hold"), worked: workedOf(track), parts: track.entities.length, ...more };
        seen.set(key, item);
        found.push(item);
      }
    }
  }
  return found;
}

/**
 * One chart asked for (request.js: the form) made ready to draw: { chart_id, label, kind, rows, asked, scale,
 * problems, notes }. Each series asked for is a row (every entity of its track where none is named), read whole in
 * each run shown; a row's `of` is the place of the series it is a row of, and `asked` how many series were asked for,
 * which a kind that counts series is given (kinds.js: a pair takes exactly two). What cannot be charted is said in
 * `problems`, in words, and is no row: a track no run shown has, an entity its track does not record, a rate of what
 * is neither a cumulative quantity nor an angle or of what every run shown keeps at its saved samples only, a series
 * on a population's track (never spread over the population's members), a quantity that lists members asked for
 * with none named, and a member its quantity does not list. A run that keeps at its samples only what another run
 * joins is left out of the row of what is worked out, and named in the row's `lacking`. A quantity that lists members
 * (quantity_members@1) is charted one member at a time, the one a series names (`member_id`): its row is named with the
 * member's label and carries `member_id` and `member`. `kind` is the kind asked for where the table has it, else the
 * viewer's default for the rows (kinds.js: defaultKind), and `notes` then says that the word asked for is not one.
 */
export async function specOf(chart, { runs, arms, shifts, series }) {
  const rows = [], problems = [], notes = [];
  for (const [place, asked] of chart.series.entries()) {
    const home = firstWith(runs, asked.track_id), track = home?.tracks.get(asked.track_id);
    if (!track) {
      problems.push(`No run shown has a track ${JSON.stringify(asked.track_id)}.`);
      continue;
    }
    const members = membersOf(track);
    if (!oneNumber(track) && !members) {
      problems.push(`${track.label} is not one number for each part: it is not charted.`);
      continue;
    }
    const listed = members ? `${members.slice(0, MEMBERS_SAID).map((item) => `${item.member_id} (${item.label})`).join(", ")}${members.length > MEMBERS_SAID ? `, and ${members.length - MEMBERS_SAID} more` : ""}` : "";
    if (members && !asked.member_id) {
      problems.push(`${track.label} has ${members.length} members, and one is charted at a time: name one after the quantity, as ${track.id}/${members[0].member_id}. Its members: ${listed}.`);
      continue;
    }
    if (!members && asked.member_id) {
      problems.push(`${track.label}: a member is asked for (${JSON.stringify(asked.member_id)}), and the quantity lists no members.`);
      continue;
    }
    const member = members ? (members.find((item) => item.member_id === asked.member_id) ?? null) : null;
    if (members && !member) {
      problems.push(`${track.label} lists no member ${JSON.stringify(asked.member_id)}. Its members: ${listed}.`);
      continue;
    }
    // What the quantity is called in a row: with the member's label, where one member of it is charted; with its field's,
    // where it is sampled from a field the run gives by a rule (charted as recorded, named with the field it was met in).
    const said = member ? `${track.label}: ${member.label}` : sampledName(home, track);
    // A series is never spread over a population: on a population's track it names one member, by the member's id, and
    // is read at the member's row of each epoch's table (members.js). One that names none is left out, and said.
    const population = populationOf(track);
    if (population && !asked.entity_id) {
      problems.push(`${track.label} is a track of the population ${JSON.stringify(population)}: a series of it names one member of the population, by the member's id after the track's (${track.id}@${population}:…). It is never spread over a population's members.`);
      continue;
    }
    if (population && !isMemberOf(asked.entity_id, population)) {
      problems.push(`${track.label} is a track of the population ${JSON.stringify(population)}: ${JSON.stringify(asked.entity_id)} is no member's id of it, written the one way (as ${population}:17).`);
      continue;
    }
    if (population && !track.population) {
      problems.push(`${track.label} is a track of the population ${JSON.stringify(population)}, which the reader does not hold: ${JSON.stringify(asked.entity_id)} is not charted.`);
      continue;
    }
    if (!population && asked.entity_id && !track.entities.includes(asked.entity_id)) {
      problems.push(`${track.label} records no part ${JSON.stringify(asked.entity_id)}.`);
      continue;
    }
    if (asked.worked && !(WORKED.includes(asked.worked) && worksOf(track).includes(asked.worked))) {
      problems.push(`${asked.worked === "turns" ? "Turns a second are" : "A rate is"} worked out of ${asked.worked === "turns" ? "an unwrapped angle" : "a cumulative quantity or an unwrapped angle"}: ${track.label} is not one.`);
      continue;
    }
    // Nothing is worked out of a track kept at its saved samples only. Runs differ: where every run shown that has
    // the track keeps it so, there is no row, and it is said why; where one does, that run is left out of the row.
    if (asked.worked && runs.every((run) => !run.tracks.has(track.id) || samplesOnly(run.tracks.get(track.id)))) {
      problems.push(`${asked.worked === "turns" ? "Turns a second are" : "A rate is"} never worked out of a quantity kept at its saved samples only: ${said} has no value between two of them.`);
      continue;
    }
    for (const entity of asked.entity_id ? [asked.entity_id] : track.entities) {
      // A member of a population is named as the population calls a member, with its number: a row names its member.
      const part = population ? memberLabel(home, track, entity) : (home.entities.get(entity)?.label ?? entity);
      const name = population || track.entities.length > 1 ? `${said} · ${part}` : said;
      const unit = track.unit ?? "1", plain = unit && unit !== "1" ? unit : "";
      const row = { of: place, track_id: track.id, entity_id: entity, member_id: member?.member_id ?? null, member: member?.label ?? null, worked: asked.worked, quantity: track.label, part, label: name, unit, categories: asked.worked ? null : track.categories, said: null, lacking: [], parts: [] };
      // What the row is called with no part named: the quantity's own name, and what was worked out of it.
      row.name = asked.worked ? `${said}: ${asked.worked === "turns" ? "turns a second" : "rate of change"}` : said;
      if (asked.worked) {
        row.label = asked.worked === "turns" ? `${name}: turns a second` : `${name}: rate of change`;
        row.unit = asked.worked === "turns" ? "turns/s" : `${plain || "1"}/s`;
        row.said = `${row.label} is worked out by the viewer from saved samples: between two saved samples that follow one another, the later value less the earlier, over the time between them${asked.worked === "turns" ? ", over 2π (one turn)" : ""}. It is held from the earlier sample to the later. Nothing is smoothed.`;
      }
      for (const [arm, run] of runs.entries()) {
        const mine = run.tracks.get(track.id);
        // A member is asked of the run's own population (by its form, the population's id; whether a table lists it, the read says).
        if (!mine || (population ? populationOf(mine) !== population || !mine.population : !mine.entities?.includes(entity))) {
          row.lacking.push(`${arms[arm].label}: this run did not save ${name}.`);
          continue;
        }
        if (asked.worked && samplesOnly(mine)) {
          row.lacking.push(`${arms[arm].label}: this run keeps ${name} at its saved samples only, and nothing is worked out of it.`);
          continue;
        }
        let read = await series.read(run, track.id, entity, population ? null : member?.member_id ?? null);
        // A member no table of its population lists has no series at all, and the chart says why (the reader's memberRows).
        if (population && (await run.memberRows(entity, track.id)).every((item) => item.row < 0)) read = { ...emptySeries({ id: run.id, tracks: new Map() }, track.id, entity, `No table of the population ${JSON.stringify(String(entity).split(":")[0])} in this run lists ${entity}.`), entity };
        const shown = asked.worked ? workedCached(read, asked.worked) : read;
        if (read.note) row.lacking.push(`${arms[arm].label}: ${read.note}`);
        else if (shown.note) row.lacking.push(`${arms[arm].label}: ${shown.note}`);
        row.parts.push({ arm, run: run.id, series: shown, shift: shifts[arm] ?? 0, extent: extentCached(shown) });
      }
      rows.push(row);
    }
  }
  // A kind the table does not have is drawn as the default, as a chart with no kind is; the chart says which word it was.
  const known = Boolean(chart.kind) && Object.hasOwn(KINDS, chart.kind);
  if (chart.kind && !known) notes.push(`${JSON.stringify(chart.kind)} is no kind of chart this viewer has (${Object.keys(KINDS).join(", ")}): it is drawn as the viewer's default for what it charts.`);
  return { chart_id: chart.chart_id ?? null, label: chart.label ?? null, kind: known ? chart.kind : defaultKind(rows, runs.length), rows, asked: chart.series.length, scale: chart.scale ?? null, problems, notes };
}

/** What every chart on a sheet shares (kinds.js: its env): the width, the theme, the stretch of time and its steps, the runs' names, the events. */
export function envOf({ arms, start, end, events = [], intervals = [], window = null, width, plotHeight = 120, theme }) {
  const from = window ? Math.max(start, Math.min(window[0], end)) : start, to = window ? Math.min(end, Math.max(window[1], start)) : end;
  const whole = !(to > from), a = whole ? start : from, b = whole ? end : to;
  const inside = (time) => time >= a && time <= b;
  return { width, theme, plotHeight, from: a, to: b, arms, ticks: niceTicks(a, b, Math.max(2, Math.floor((width - GUTTER - PAD) / 90))), events: events.filter((event) => inside(event.time)), intervals: intervals.filter((span) => span.latest >= a && span.earliest <= b) };
}

/** A chart drawn: the kind's own build of a spec, with what could not be charted of it said among its notes. */
export function drawChart(spec, env) {
  const Kind = KINDS[spec.kind];
  if (!spec.rows.length) {
    const lines = spec.problems.length ? spec.problems : ["Nothing is asked of this chart."];
    const items = [];
    let y = 0;
    for (const note of lines) for (const words of wrap(note, env.width - 8, SMALL)) (y += LINE), items.push(text(4, y - 3, words, env.theme.muted, { size: SMALL, cls: "ch-chart-note" }));
    return { kind: spec.kind, timed: false, height: y + 6, items, plot: null, from: env.from, to: env.to, notes: lines, refused: lines.join(" "), title: "A chart of nothing", says: lines.join(" ") };
  }
  const built = new Kind(spec).build(env), more = [...(spec.notes ?? []), ...spec.problems];
  if (!more.length) return built;
  // What could not be charted, and what was drawn otherwise than asked, is said under the chart, as its other notes are.
  let y = built.height - 6;
  const items = [...built.items];
  for (const note of more) for (const words of wrap(note, env.width - 8, SMALL)) (y += LINE), items.push(text(4, y - 3, words, env.theme.muted, { size: SMALL, cls: "ch-chart-note" }));
  return { ...built, items, height: y + 6, notes: [...built.notes, ...more], says: `${built.says} ${more.join(" ")}` };
}

/**
 * The sheet's time axis: its steps with their times, its name, and the run's events, numbered over the axis and named
 * under it. Events at one time share one number. `most` is how many lines of names are written (all, unless said):
 * past it, how many more there are is said; with none, the numbers stand alone.
 */
export function drawAxis(env, { lineup = null, most = Infinity } = {}) {
  const { theme, from, to, width } = env, w = width - GUTTER - PAD, x = (time) => GUTTER + ((time - from) * w) / (to - from), items = [];
  // The events of one time, together: two runs' events, or two of one run, may fall at one place of the axis.
  const times = [];
  for (const event of env.events) {
    if (times.length && times[times.length - 1].time === event.time) times[times.length - 1].labels.push(event.label);
    else times.push({ time: event.time, labels: [event.label] });
  }
  let y = 0;
  // The events stand over the axis by number, so that two close together are still told apart; their names follow below.
  // A number that would overlap one before it stands a row higher, over its own time (up to three rows); a run of events
  // too close for that is numbered once, as a range ("11–21") at its middle, each still marked on the axis and named
  // below. No number is written over another.
  const numbers = [], ends = [], wide = (words) => words.length * SMALL * 0.62 + 4;
  const place = (middle, words) => {
    const half = wide(words) / 2, at = ends.findIndex((end) => middle - half >= end);
    if (at < 0 && ends.length >= 3) return -1;
    const row = at < 0 ? ends.length : at;
    ends[row] = middle + half;
    return row;
  };
  for (let k = 0; k < times.length; ) {
    let m = k; // the run of events each too close to the one before to stand beside it
    while (m + 1 < times.length && x(times[m + 1].time) - x(times[m].time) < wide(String(m + 2))) m += 1;
    const kept = [...ends], rows = [];
    for (let n = k; n <= m; n += 1) rows.push(place(x(times[n].time), String(n + 1)));
    if (rows.every((row) => row >= 0)) rows.forEach((row, n) => numbers.push({ at: x(times[k + n].time), words: String(k + n + 1), row }));
    else {
      ends.splice(0, ends.length, ...kept);
      const middle = (x(times[k].time) + x(times[m].time)) / 2, words = `${k + 1}–${m + 1}`;
      let row = place(middle, words);
      if (row < 0) (row = ends.indexOf(Math.min(...ends))), (ends[row] = middle + wide(words) / 2);
      numbers.push({ at: middle, words, row });
    }
    k = m + 1;
  }
  if (times.length) y += LINE * ends.length;
  for (const one of numbers) items.push(text(one.at, y - 2 - LINE * one.row, one.words, theme.ink, { size: SMALL, weight: 600, anchor: "middle", cls: "ch-event-number" }));
  for (const event of times) items.push(line(x(event.time), y, x(event.time), y + 6, theme.ink, { opacity: 0.5, cls: "ch-event" }));
  for (const span of env.intervals) items.push(rect(x(Math.max(from, span.earliest)), y, Math.max(1, x(Math.min(to, span.latest)) - x(Math.max(from, span.earliest))), 6, theme.ink, { opacity: 0.1, cls: "ch-interval" }));
  items.push(line(GUTTER, y + 6, GUTTER + w, y + 6, theme.muted, { cls: "ch-axis" }));
  for (const tick of env.ticks) items.push(line(x(tick), y + 6, x(tick), y + 10, theme.muted, { cls: "ch-axis" }), text(x(tick), y + 22, number(tick), theme.muted, { size: SMALL, anchor: "middle", cls: "ch-tick" }));
  y += 40;
  items.push(text(GUTTER + w / 2, y - 3, `Time, s${lineup ? ": the playhead's, the runs lined up" : ""}`, theme.muted, { size: SMALL, anchor: "middle", cls: "ch-axis-name" }));
  const lines = [...times.map((event, k) => `${k + 1}: ${seconds(event.time)} · ${[...new Set(event.labels)].join("; ")}`), ...env.intervals.map((span) => `Some time between ${seconds(span.earliest)} and ${seconds(span.latest)} · ${span.label}`)];
  const shown = most === 0 ? [] : lines.length > most ? [...lines.slice(0, most), `And ${lines.length - most} more.`] : lines;
  for (const words of shown.flatMap((words) => wrap(words, width - 8, SMALL))) (y += LINE), items.push(text(4, y - 3, words, theme.muted, { size: SMALL, cls: "ch-event-name" }));
  return { height: y + 4, items };
}

/**
 * Charts under one another on one time axis, as one scene: what the sheet says of itself (the experiment's title, its
 * standing, that its numbers are invented where they are, the runs shown and how they are told apart, how they are
 * lined up), then each chart, then the axis with the events. Returns { scene, placed, env }: `placed` gives each
 * chart as built, with the height its top stands at.
 */
export function drawSheet(specs, context) {
  const env = envOf(context), { theme, width } = env, words = context.words ?? {}, items = [], placed = [];
  let y = 6;
  const say = (said, fill, size, more = {}) => {
    for (const cut of wrap(said, width - 8, size)) (y += size + 4), items.push(text(4, y - 3, cut, fill, { size, ...more }));
  };
  if (words.title) say(words.title, theme.ink, 13, { weight: 600, cls: "ch-sheet-title" });
  if (words.standing) say(words.standing, theme.muted, SMALL, { cls: "ch-sheet-standing" });
  // That the numbers are invented stands on the sheet as it stands on the picture (schema/QUANTITY_LAYERS.md, rule 6).
  if (words.example) {
    const wide = Math.min(width - 8, widthOf(words.example, SMALL) + 14);
    y += 6;
    items.push(rect(4, y, wide, 18, theme.surface, { rx: 4, stroke: theme.ink, cls: "ch-sheet-example" }), text(11, y + 13, words.example, theme.ink, { size: SMALL, weight: 600, cls: "ch-sheet-example-words" }));
    y += 22;
  }
  // The runs, each beside the tone that is its own in every chart.
  y += 6;
  let x = 4;
  y += LINE;
  for (const [k, arm] of context.arms.entries()) {
    const said = `${arm.label} (run ${context.runs[k].id})`, wide = 26 + widthOf(said, SMALL) + 14;
    if (x > 4 && x + wide > width - 4) (x = 4), (y += LINE);
    items.push(path([[x, y - 4, x + 20, y - 4]], theme.arms[k], { cls: `ch-key ch-arm-${k}` }), text(x + 26, y, said, theme.ink, { size: SMALL, cls: "ch-key-words" }));
    x += wide;
  }
  y += 4;
  if (words.lineup) say(words.lineup, theme.muted, SMALL, { cls: "ch-sheet-lineup" });
  if (context.window) say(`The stretch of time shown: ${seconds(env.from)} to ${seconds(env.to)}, of ${seconds(context.start)} to ${seconds(context.end)}.`, theme.muted, SMALL, { cls: "ch-sheet-window" });
  y += 6;
  for (const spec of specs) {
    items.push(line(0, y, width, y, theme.line, { cls: "ch-rule" }));
    y += 6;
    const built = drawChart(spec, env);
    items.push(group(0, y, built.items, { cls: "ch-chart-body" }));
    placed.push({ top: y, built });
    y += built.height;
  }
  const axis = drawAxis(env, { lineup: words.lineup });
  items.push(group(0, y, axis.items, { cls: "ch-time-axis" }));
  y += axis.height + 4;
  // The sheet in words, for a reader who does not see it: what it is of, and what each chart says of itself.
  const title = `${words.title ?? "Charts"}: ${placed.map((item) => item.built.title).join("; ")}`, says = placed.map((item) => item.built.says).join(" ");
  return { scene: { width, height: y, items: [rect(0, 0, width, y, theme.surface, { cls: "ch-surface" }), ...items] }, placed, env, title, says };
}

/** A sheet as the text of an SVG file: the same text whoever asks for it, the page or the command line. */
export const sheetSvg = (sheet) => svgOf(sheet.scene, { title: sheet.title, says: sheet.says });

const quote = (value) => `"${String(value).replace(/"/g, '""')}"`;

/**
 * The samples the charts plot, as text (CSV): comment lines that say what the file is, then one line for each saved
 * sample of each row in each run, in the stretch of time shown: the run's id and name, the track's id and the
 * quantity's own name, the part's id and name, the unit, whether the viewer worked the value out, the run's own time,
 * the value, and for a category its word. A missing sample has no line. Of one quantity against another, only the
 * samples saved at a time both have. Where a member of a quantity is charted, every line ends with two more columns, the
 * member's id and its label (empty for a quantity of one number); a table with no member has the columns it always had.
 * Returns the text in pieces, each a few thousand lines.
 */
export function csvOf(specs, context) {
  const env = envOf(context), words = context.words ?? {}, pieces = [], withMembers = specs.some((spec) => spec.rows.some((row) => row.member_id));
  const head = [words.title, words.standing, words.example, `Runs: ${context.runs.map((run, k) => `${run.id} (${context.arms[k].label})`).join("; ")}`, words.lineup, `Time shown: ${seconds(env.from)} to ${seconds(env.to)}${context.window ? `, of ${seconds(context.start)} to ${seconds(context.end)}` : ""}. Each line is one saved sample at its run's own time; a missing sample has no line.`, ...specs.flatMap((spec) => spec.rows.map((row) => row.said)), ...specs.flatMap((spec) => spec.problems)].filter(Boolean);
  let lines = [...head.map((said) => `# ${String(said).replace(/\s*\n\s*/g, " ")}`), `run_id,run,track_id,quantity,part_id,part,unit,worked_out,time_s,value,state${withMembers ? ",member_id,member" : ""}`];
  const flush = () => {
    if (lines.length) pieces.push(`${lines.join("\n")}\n`);
    lines = [];
  };
  for (const spec of specs) {
    // Of a pair, the rows each series has at a time the other has too. A pair refused (kinds.js: not exactly two
    // series, each of one part) is no pair: every saved sample of each of its rows.
    const paired = spec.kind === "pair" && !KINDS.pair.refuses(spec.rows, context.arms.length, spec.asked);
    for (const [r, row] of spec.rows.entries()) {
      for (const part of row.parts) {
        const { t, v, ok, closes, n } = part.series;
        let keep = null;
        if (paired) {
          const other = spec.rows[1 - r].parts.find((item) => item.arm === part.arm);
          keep = new Uint8Array(n);
          if (other) {
            let j = 0;
            for (let i = 0; i < n; i += 1) {
              while (j < other.series.n && other.series.t[j] < t[i]) j += 1;
              let same = j;
              while (same < other.series.n && other.series.t[same] === t[i]) {
                if (!other.series.ok || other.series.ok[same]) keep[i] = 1;
                same += 1;
              }
            }
          }
        }
        const ending = withMembers ? `,${row.member_id ? quote(row.member_id) : ""},${row.member_id ? quote(row.member) : ""}` : "";
        const fixed = `${quote(part.run)},${quote(context.arms[part.arm].label)},${quote(row.track_id)},${quote(row.quantity)},${quote(row.entity_id)},${quote(row.part)},${quote(row.unit)},${quote(row.worked ?? "")}`;
        for (let i = 0; i < n; i += 1) {
          if ((ok && !ok[i]) || closes?.[i] || (keep && !keep[i])) continue;
          const at = t[i] + part.shift;
          if (at < env.from || at > env.to) continue;
          lines.push(`${fixed},${t[i]},${v[i]},${row.categories ? quote(row.categories[String(v[i])] ?? "") : ""}${ending}`);
          if (lines.length >= 4096) flush();
        }
      }
    }
  }
  flush();
  return pieces;
}
