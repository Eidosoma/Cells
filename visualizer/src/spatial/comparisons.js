// How a package's runs relate, as its manifest states it (docs/spatial_replay_v2/COMPARISONS.md; revision 2.0, step 2,
// drafted on the lane's branch and not promoted): the cases and their repeats, the arms of each comparison, and the
// opening the view shows first, read from the manifest alone. It draws nothing, and runs in Node as in a browser, so
// that the page, the command line and the tests read one rule.
//
// "The opening, exactly" (COMPARISONS.md), so that the opening can be read from the manifest alone:
//   - the two arms: of a control, the control, then the first of `cases` that is not the control; of a sweep or of two
//     models, the first two of `cases`; of a package with no comparison, the first two entries of `runs`, as before;
//   - the run of a case: of its repeats, the first in the manifest's `runs`. A case with no run, a refused pick alone,
//     opens as refused and shows no run;
//   - the default opening run: the first arm's run, or the second arm's where the first shows none. Where neither arm
//     shows a run, there is none, and no run is open.
// The same rule sets the arms of any comparison the visitor chooses (`armsOf`): there is one rule, and the opening is
// that rule applied to the first comparison.
//
// A package opens on its first comparison. A first comparison that cannot be read as one (its kind is not of the table,
// it does not give two cases of the package, or a control's control is not one of them) is a breach that both
// validators refuse (comparison.field, comparison.case), so that no package they pass has one. The reader still opens a
// package whose comparisons are wrong (a comparison's problem blocks nothing else), and such a package opens on no run:
// `unread` says why, and the view says so with the reader's problems and lets the visitor choose runs. It is never
// opened on two runs as if it stated no comparison (an earlier draft did; it was taken out, revision 2.0, step 2).

import { NAMES, isText, own, ownValue } from "./contract.js";

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

/** The kinds of a comparison, by their word in the manifest (the name table's `comparison_kinds`). */
export const COMPARISON_KINDS = Object.freeze(Object.keys(NAMES.comparison_kinds));

/**
 * The cases of a package: a Map from each case's id to { runs, picks }, its runs and its refused picks in the manifest's
 * order, each the manifest's entry. `runs` and `refused` are the entries that can be read on (ReplayPackage.runs and
 * .refused). A case's runs are its repeats.
 */
export function casesOf(runs, refused) {
  const cases = new Map();
  const of = (id) => (cases.has(id) ? cases.get(id) : (cases.set(id, { runs: [], picks: [] }), cases.get(id)));
  for (const run of runs) of(run.case_id).runs.push(run);
  for (const pick of refused) of(pick.case_id).picks.push(pick);
  return cases;
}

/**
 * The two arms of a comparison, by the opening's rule: [{ case_id, run_id, refused }], `run_id` the first of the
 * case's runs in the manifest, or null where the case is a refused pick alone (`refused` true). Null where the
 * comparison cannot be read as one: its kind is not of the table, it names fewer than two cases of the package, or a
 * control names no control among them.
 */
export function armsOf(comparison, runs, refused) {
  if (!isObject(comparison) || typeof comparison.kind !== "string" || !ownValue(NAMES.comparison_kinds, comparison.kind) || !Array.isArray(comparison.cases)) return null;
  const known = casesOf(runs, refused);
  const cases = comparison.cases.filter((id, k, all) => typeof id === "string" && all.indexOf(id) === k && known.has(id));
  const control = comparison.kind === "control" && own(comparison, "control") && cases.includes(comparison.control) ? comparison.control : null;
  if (comparison.kind === "control" && control === null) return null;
  const pair = control !== null ? [control, cases.find((id) => id !== control)] : cases.slice(0, 2);
  if (pair.length !== 2 || pair.some((id) => id === undefined)) return null;
  return pair.map((caseId) => {
    const run = known.get(caseId).runs[0] ?? null;
    return { case_id: caseId, run_id: run ? run.run_id : null, refused: run === null };
  });
}

/**
 * The opening of a package: { comparison, arms, run_id, unread }. `comparison` is the manifest's comparison it opens on,
 * or null; each arm is as `armsOf` gives it; `run_id` is the default opening run, or null where neither arm shows one.
 * A package that states no comparison opens on its first two runs. One whose first comparison cannot be read opens on
 * no run (`arms` empty, `unread` true): the reader's problems say why.
 */
export function openingOf(manifest, runs, refused) {
  const stated = Array.isArray(manifest?.comparisons) ? manifest.comparisons : [];
  if (!stated.length) {
    const arms = runs.slice(0, 2).map((run) => ({ case_id: run.case_id, run_id: run.run_id, refused: false }));
    return { comparison: null, arms, run_id: arms[0]?.run_id ?? null, unread: false };
  }
  const arms = armsOf(stated[0], runs, refused);
  if (!arms) return { comparison: null, arms: [], run_id: null, unread: true };
  return { comparison: stated[0], arms, run_id: arms[0].run_id ?? arms[1].run_id, unread: false };
}

/**
 * The comparisons a package states that can be read as one, in the manifest's order: [{ comparison, arms }]. One that
 * cannot is left out of the list (the reader names its problem).
 */
export function comparisonsOf(manifest, runs, refused) {
  const stated = Array.isArray(manifest?.comparisons) ? manifest.comparisons : [];
  return stated.map((comparison) => ({ comparison, arms: armsOf(comparison, runs, refused) })).filter((item) => item.arms !== null && typeof item.comparison.comparison_id === "string");
}

/** The value a case gives a parameter: its first run's, or its refused pick's where it has no run (as both validators read it). { has, value }. */
export function valueOf(cases, caseId, parameterId) {
  const found = cases.get(caseId), entry = found ? (found.runs[0] ?? found.picks[0]) : null, given = ownValue(entry, "parameters");
  return isObject(given) && own(given, parameterId) ? { has: true, value: given[parameterId] } : { has: false, value: undefined };
}

/** A declared parameter of the manifest by its id ({ parameter_id, label, unit }), or null. */
export function parameterOf(manifest, parameterId) {
  return (Array.isArray(manifest?.parameters) ? manifest.parameters : []).find((item) => isObject(item) && item.parameter_id === parameterId) ?? null;
}

/**
 * What a run's own view says of its model: the words of each physical approximation that applies to the whole run, its
 * `model` where the entry gives one, else its `says`. The view's own words, never the manifest's parameters.
 */
export function modelWordsOf(view) {
  const entries = Array.isArray(view?.detail?.physical_approximation) ? view.detail.physical_approximation : [];
  return entries.filter((entry) => isObject(entry) && entry.applies_to === "run").map((entry) => (isText(entry.model) ? entry.model : isText(entry.says) ? entry.says : null)).filter(Boolean);
}

/**
 * The track of one arm that corresponds to a track of the other, by the comparison's `pairs` (where an entry names both
 * arms' cases), else the same id: the id in the arm `to`, or null where the pairs give the track another partner. `from`
 * and `to` are the two arms' case ids.
 */
export function pairedTrack(comparison, trackId, from, to) {
  const listed = Array.isArray(comparison?.pairs?.tracks) ? comparison.pairs.tracks : [];
  for (const pair of listed) {
    if (!isObject(pair) || !own(pair, from)) continue;
    if (pair[from] === trackId) return own(pair, to) ? pair[to] : null;
  }
  // A track another entry pairs with something else in `to` is not the same id's partner there.
  if (listed.some((pair) => isObject(pair) && own(pair, to) && pair[to] === trackId && own(pair, from) && pair[from] !== trackId)) return null;
  return trackId;
}
