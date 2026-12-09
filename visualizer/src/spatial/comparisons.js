// How a package's runs relate, as its manifest states it (docs/spatial_replay_v2/COMPARISONS.md; revision 2.0, step 2,
// drafted on the lane's branch and not promoted): the opening the view shows first, read from the manifest alone.
//
// "The opening, exactly" (COMPARISONS.md), so that the opening can be read from the manifest alone:
//   - the two arms: of a control, the control, then the first of `cases` that is not the control; of a sweep or of two
//     models, the first two of `cases`; of a package with no comparison, the first two entries of `runs`, as before;
//   - the run of a case: of its repeats, the first in the manifest's `runs`. A case with no run, a refused pick alone,
//     opens as refused and shows no run;
//   - the default opening run: the first arm's run, or the second arm's where the first shows none. Where neither arm
//     shows a run, there is none, and no run is open.
// A package opens on its first comparison. Where that comparison cannot be read as one (its kind is not of the table,
// or it does not give two cases of the package), the package has a problem, and the reader opens it as one with no
// comparison: on its first two runs.
//
// The view draws nothing more of a comparison yet: the card says what it opened on. The lists of comparisons, a
// sweep's line of points and an overlay in one space are a later builder's (COMPARISONS.md, "How the view would draw it").

import { NAMES, own, ownValue } from "./contract.js";

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

/**
 * The opening of a package: { comparison, arms, run_id }. `runs` and `refused` are its entries that can be read on
 * (ReplayPackage.runs and .refused), in the manifest's order. `comparison` is the manifest's comparison it opens on, or
 * null; each arm is { case_id, run_id, refused }, `run_id` null where the case is a refused pick alone; `run_id` is the
 * default opening run, or null where neither arm shows one.
 */
export function openingOf(manifest, runs, refused) {
  const isCase = (id) => runs.some((run) => run.case_id === id) || refused.some((pick) => pick.case_id === id);
  const arm = (caseId) => {
    const run = runs.find((item) => item.case_id === caseId) ?? null;
    return { case_id: caseId, run_id: run ? run.run_id : null, refused: run === null };
  };
  const first = Array.isArray(manifest?.comparisons) ? manifest.comparisons[0] : undefined;
  const kind = isObject(first) && typeof first.kind === "string" ? ownValue(NAMES.comparison_kinds, first.kind) : undefined;
  if (kind && Array.isArray(first.cases)) {
    const cases = first.cases.filter((id, k, all) => typeof id === "string" && all.indexOf(id) === k && isCase(id));
    const control = first.kind === "control" && own(first, "control") && cases.includes(first.control) ? first.control : null;
    const pair = control !== null ? [control, cases.find((id) => id !== control)] : cases.slice(0, 2);
    if (pair.length === 2 && pair.every((id) => id !== undefined) && (first.kind !== "control" || control !== null)) {
      const arms = pair.map(arm);
      return { comparison: first, arms, run_id: arms[0].run_id ?? arms[1].run_id };
    }
  }
  const arms = runs.slice(0, 2).map((run) => ({ case_id: run.case_id, run_id: run.run_id, refused: false }));
  return { comparison: null, arms, run_id: arms[0]?.run_id ?? null };
}
