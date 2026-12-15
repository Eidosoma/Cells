// The charts asked for: one form for what is charted, and its spelling in the page's address and on the command line,
// the value of the parameter `charts` (docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 8, has both with
// examples).
//
// The form. A chart asked for is one object, whoever asks: the page's address, the command line, the workbench's own
// state, or a package's hint of which charts to show first (docs/spatial_replay_v2/PRESENTATION.md, "A chart", which
// is the form's text and whose names these are):
//
//   { chart_id, label, kind, series, scale }
//     chart_id   an id, once among the charts
//     label      a heading, or null: never a quantity's name, which each series keeps
//     kind       a word of the table of kinds (kinds.js: line, strip, rows, pair), or null: the viewer's default for
//                what is charted. A word the table does not have is drawn as the default, and the chart says so.
//     series     what is charted together, in order: each { track_id, entity_id, member_id, worked }
//                  entity_id   one entity of a track of several, or null: every entity of the track
//                  member_id   one member of a quantity with members, or null
//                  worked      what the viewer works out of the saved samples ("rate", "turns"), or null: the samples
//     scale      the visitor's scale, [least, greatest], or null: the data's range. Never a package's (below).
//
// `readCharts` is the one reader of that form: what a list of such objects gives, with what is wrong said in words.
// `parseCharts` reads the spelling into such objects and hands them to it; `formatCharts` spells them.
//
// Who asks. An address and a hint are two spellings of one form, and the one reader is told which of them asks
// (ASKERS), since they differ in three things (PRESENTATION.md, "A chart" and "Wrong in the document, or wrong against
// a run"):
//   - A scale's range is the address's and the visitor's alone. A chart of a hint that gives a `scale`, whatever it
//     holds, is a breach.
//   - What is wrong in an address is left out and said, and the rest is read. What is wrong in a hint's chart is a
//     breach of its document's meaning, for which the document is dropped whole: the reader names each breach and
//     gives no chart of the hint.
//   - Seen in a document itself, with no run opened, a chart of a hint that has no `chart_id`, and a `pair` that has
//     not exactly two series, are breaches. In an address a chart with no id has the id of its place; and a pair of
//     another number of series is read, to stand refused in words where it would be drawn (kinds.js), so that a chart
//     under a visitor's hands is not lost while it is being changed.
// A word that is no kind of the table is a breach for neither: the chart is drawn as the viewer's default, and says so.
// What is wrong only against a run (a rate of a category, a series spread over a population) is no reader's to see
// here: the sheet says it where the chart would stand (sheet.js: specOf).
//
// The spelling.
//
//   charts  = "none" / part *( ";" part )
//   part    = chart / window
//   chart   = [ kind ] "(" series *( "," series ) ")" *( "!" option )
//   series  = track [ "@" entity ] [ "/" member ] [ "~" worked ]
//   worked  = "rate" / "turns"
//   option  = "id(" id ")" / "label(" words ")" / "y(" number "," number ")"
//   window  = "t(" number "," number ")"
//
// as in  line(shaft-speed);rows(part-state,part-load@part-0)!id(parts);(wheel-angle~turns)!y(0,10);t(0.5,2)
//
//   - The marks the grammar keeps for itself are eight: ";" "(" ")" "," "@" "/" "~" "!". It uses none of the marks an
//     id holds ("." "_" "-": an id of the contract is letters and digits joined by one of them), nor the colon, which
//     the proposal docs/spatial_replay_v2/POPULATIONS.md gives to a member of a population (`<domain>:<number>`, an
//     entity's id here), nor the address's own ("?" "&" "=" "#" "+" "%").
//   - `none`, the whole value and nothing beside it, says that the charts are closed: no chart is open, and a package's
//     hint opens none (as any value of `charts` keeps the hint's charts from being opened). A word with no brackets, it is
//     never a chart, whose words are in brackets; among other parts it is no chart, and said so as any part not read is.
//   - `window` is the stretch of time shown on every chart, on the playhead's clock, in seconds; without it, the whole
//     of the runs. It is the address's, not a chart's.
//   - A chart with no `id` has the id "chart-" and its place among the charts read, counted from one.
//   - A label's words are written with every character but letters, digits, "." "_" "-" as "%" and its code (UTF-8,
//     as an address escapes), so that they hold none of the grammar's marks.
//   - A number is written as JavaScript writes a 64-bit number, so that it reads back as the same number, with no "+"
//     in an exponent.
//
// The order of the charts is the order they stand in. Which runs are shown is not part of it: the page's own choice of
// runs, and the command line's `--runs`.

import { isId } from "../spatial/contract.js";

/** What the viewer can work out of a series, by the name each has in the address. */
export const WORKED = Object.freeze(["rate", "turns"]);
/** The value of `charts` that says the charts are closed: `parseCharts` reads it as { closed: true } with no chart. */
export const CLOSED = "none";
const NUMBER = /^-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/;
const MEMBER_OF_POPULATION = /^(0|[1-9][0-9]*)$/;

/** An entity's id: an id of the contract, or a member of a population, `<domain>:<number>` (POPULATIONS.md, provisional). */
export function isEntityId(value) {
  if (isId(value)) return true;
  const at = typeof value === "string" ? value.indexOf(":") : -1;
  return at > 0 && isId(value.slice(0, at)) && MEMBER_OF_POPULATION.test(value.slice(at + 1));
}

/** A number as the address writes it: the shortest text that reads back as the same number. */
export const writeNumber = (value) => String(value).replace("e+", "e");
const writeWords = (words) => encodeURIComponent(words).replace(/[!'()*~]/g, (mark) => `%${mark.charCodeAt(0).toString(16).toUpperCase()}`);
const idOfPlace = (place) => `chart-${place + 1}`;

function readPair(text) {
  const parts = String(text).split(",");
  if (parts.length !== 2 || !parts.every((part) => NUMBER.test(part))) return null;
  const pair = parts.map(Number);
  return pair.every(Number.isFinite) && pair[1] > pair[0] ? pair : null;
}

/** Who asks for charts: an address (the page's, the command line's, the workbench's own state: the visitor's), or a package's hint. */
export const ASKERS = Object.freeze(["address", "hint"]);

/**
 * Read charts given in the form (above): { charts, problems, breaches }. `asks` says who asks (ASKERS). Each chart
 * read is { chart_id, label, kind, series, scale } with every field there, null where it was not given.
 *
 * For an address, a chart that cannot be read is left out, and `problems` says of each, in words, what was wrong with
 * it; `breaches` is empty. For a hint, what is wrong is a breach of its document's meaning (above): `breaches` says
 * each in words, `problems` is empty, and with any breach `charts` is empty too, since the document is then dropped
 * whole and none of its charts is opened. `named` says how a chart is called in those words (its place, unless the
 * caller knows better: the address quotes its own text).
 */
export function readCharts(forms, { asks = "address", named = (form, place) => `Chart ${place + 1}` } = {}) {
  if (!ASKERS.includes(asks)) throw new TypeError(`readCharts: who asks is one of ${ASKERS.join(", ")}, not ${JSON.stringify(asks)}.`);
  const charts = [], wrong = [], hint = asks === "hint";
  if (hint && !Array.isArray(forms)) return { charts, problems: [], breaches: ["The charts are not a list."] };
  for (const [place, form] of (Array.isArray(forms) ? forms : []).entries()) {
    const read = readChart(form, charts, asks);
    if (read.chart) charts.push(read.chart);
    else wrong.push(`${named(form, place)} ${read.wrong}`);
  }
  return hint ? { charts: wrong.length ? [] : charts, problems: [], breaches: wrong } : { charts, problems: wrong, breaches: [] };
}

/**
 * One chart in the form, read: { chart }, or { wrong } with what is wrong with it, in words that follow its name.
 * `before` is the charts read before it, and `asks` who asks: a hint's chart names its own id, gives no scale, and
 * as a pair has exactly two series.
 */
function readChart(form, before, asks = "address") {
  const hint = asks === "hint";
  if (form === null || typeof form !== "object" || Array.isArray(form)) return { wrong: "is not a chart: an object with what it charts." };
  if (hint && form.chart_id == null) return { wrong: "has no id: a chart of a hint names its own (chart_id)." };
  const id = form.chart_id ?? idOfPlace(before.length); // its place among the charts read
  if (!isId(id)) return { wrong: `has an id that is not one (${JSON.stringify(id)}): letters and digits joined by ".", "_" or "-".` };
  if (before.some((chart) => chart.chart_id === id)) return { wrong: `has the id ${JSON.stringify(id)}, which a chart before it has${hint ? "" : ": it is left out"}.` };
  // A scale's range is the address's and the visitor's alone: a hint that gives one, whatever it holds, breaks that.
  if (hint && Object.hasOwn(form, "scale")) return { wrong: "gives a scale: a scale's range is the address's and the visitor's, never a package's." };
  if (!Array.isArray(form.series) || !form.series.length) return { wrong: "charts nothing: it names at least one track." };
  const series = [];
  for (const one of form.series) {
    const track = one?.track_id, entity = one?.entity_id ?? null, member = one?.member_id ?? null, worked = one?.worked ?? null;
    if (!isId(track) || (entity !== null && !isEntityId(entity)) || (member !== null && !isId(member)) || (worked !== null && !WORKED.includes(worked))) return { wrong: `names a series that is not a track, a track of one entity (@), a member of a quantity (/), or one of them worked out (~${WORKED.join(" or ~")}): ${JSON.stringify(one?.written ?? one)}.` };
    series.push({ track_id: track, entity_id: entity, member_id: member, worked });
  }
  const scale = form.scale ?? null;
  if (scale !== null && !(Array.isArray(scale) && scale.length === 2 && scale.every(Number.isFinite) && scale[1] > scale[0])) return { wrong: "has a scale that is not one: two numbers, the lesser first." };
  if (form.label != null && typeof form.label !== "string") return { wrong: "has a label that is not words." };
  if (form.kind != null && typeof form.kind !== "string") return { wrong: "has a kind that is not a word." };
  // A pair has exactly two series, the first across and the second up: in a hint, seen here; in an address, where it would be drawn.
  if (hint && form.kind === "pair" && series.length !== 2) return { wrong: `is a pair of ${series.length} series: one quantity against another takes exactly two, the first across and the second up.` };
  return { chart: { chart_id: id, label: form.label || null, kind: form.kind || null, series, scale } };
}

/**
 * Read the value of `charts`: { charts, window, problems }. The charts are in the form (above), each read as
 * `readCharts` reads a chart an address asks for; `window` is null or [from, to]. A part that cannot be read is left
 * out, and `problems` says of each, in words, what was wrong with it. The value CLOSED alone is read as
 * { charts: [], window: null, problems: [], closed: true }: the charts closed.
 */
export function parseCharts(text) {
  if (String(text ?? "").trim() === CLOSED) return { charts: [], window: null, problems: [], closed: true };
  const charts = [], problems = [];
  let window = null;
  for (const part of String(text ?? "").split(";").map((item) => item.trim()).filter(Boolean)) {
    const stretch = /^t\((.*)\)$/.exec(part);
    if (stretch) {
      const pair = readPair(stretch[1]);
      if (pair) window = pair;
      else problems.push(`${JSON.stringify(part)} is not a stretch of time: two numbers, the earlier first, as in t(0.5,2).`);
      continue;
    }
    const found = /^([^()!]*)\(([^()]*)\)((?:![a-z]+\([^()]*\))*)$/.exec(part);
    if (!found) {
      problems.push(`${JSON.stringify(part)} is not a chart: a kind, then in brackets what is charted, as in line(a-track).`);
      continue;
    }
    const form = { kind: found[1] || null, series: [] };
    for (const item of found[2] ? found[2].split(",") : []) {
      const one = /^([^@/~]+)(?:@([^@/~]+))?(?:\/([^@/~]+))?(?:~([^@/~]+))?$/.exec(item);
      form.series.push(one ? { track_id: one[1], entity_id: one[2] ?? null, member_id: one[3] ?? null, worked: one[4] ?? null, written: item } : { track_id: null, written: item });
    }
    let wrong = null;
    for (const [, name, value] of found[3].matchAll(/!([a-z]+)\(([^()]*)\)/g)) {
      if (name === "id") form.chart_id = value;
      else if (name === "y") {
        form.scale = readPair(value);
        if (!form.scale) wrong = `${JSON.stringify(`!y(${value})`)} in ${JSON.stringify(part)} is not a scale: two numbers, the lesser first, as in !y(0,64).`;
      } else if (name === "label") {
        try {
          form.label = decodeURIComponent(value);
        } catch {
          wrong = `${JSON.stringify(`!label(${value})`)} in ${JSON.stringify(part)} is not words as an address escapes them.`;
        }
      } else wrong = `${JSON.stringify(`!${name}(${value})`)} in ${JSON.stringify(part)} is no option of a chart: one of !id(), !label() and !y().`;
    }
    if (wrong) {
      problems.push(wrong);
      continue;
    }
    // Spelled out, it is a chart in the form, and is read as any chart in the form is.
    const read = readChart(form, charts);
    if (read.chart) charts.push(read.chart);
    else problems.push(`${JSON.stringify(part)} ${read.wrong}`);
  }
  return { charts, window, problems };
}

/** Write charts in the form, and a stretch of time, as the value of `charts`: what `parseCharts` reads back as the same; CLOSED where they are closed. */
export function formatCharts({ charts = [], window = null, closed = false } = {}) {
  if (closed) return CLOSED;
  const parts = charts.map((chart, place) => {
    const series = chart.series.map((one) => `${one.track_id}${one.entity_id ? `@${one.entity_id}` : ""}${one.member_id ? `/${one.member_id}` : ""}${one.worked ? `~${one.worked}` : ""}`).join(",");
    const options = [chart.chart_id && chart.chart_id !== idOfPlace(place) ? `!id(${chart.chart_id})` : "", chart.label ? `!label(${writeWords(chart.label)})` : "", chart.scale ? `!y(${writeNumber(chart.scale[0])},${writeNumber(chart.scale[1])})` : ""];
    return `${chart.kind ?? ""}(${series})${options.join("")}`;
  });
  if (window) parts.push(`t(${writeNumber(window[0])},${writeNumber(window[1])})`);
  return parts.join(";");
}

/**
 * Charts with the ids the viewer gave them set to their places again ("chart-1", "chart-2", ...), after one was added
 * or taken away; an id that was given (by an address or by a package) is kept. So an address names an id only where
 * someone chose it.
 */
export function renumbered(charts) {
  const given = new Set(charts.map((chart) => chart.chart_id).filter((id) => !/^chart-[1-9][0-9]*$/.test(id)));
  return charts.map((chart, place) => (given.has(chart.chart_id) ? chart : { ...chart, chart_id: idOfPlace(place) }));
}
