// The browser check's two sets (tools/check_all.mjs): the routine set, run after a change and before a head leaves the
// lane, and the release set, run before a release is staged: every scenario and every row. What only the release set runs
// is declared where it stands: a scenario by `release` in the runner's list (with why), a row by forRelease() at the row in
// its check tool, each named here (ROWS) so that tests/check_all_list.test.mjs holds the two lists together and nothing
// leaves the routine set unsaid.
//
// Kept for a release (the test-time audit of 13 December 2026, its "less often" class): rows that watch something slow and
// rarely changed, or repeat at a size between two sizes the routine set keeps, where the rule they hold is held routinely
// at another size or by a Node test.
//
// A scenario learns its set from CELLS_CHECK_SET (set by the runner: "routine" or "release"); a check tool run by hand,
// with nothing set, runs everything.

/** The set this run belongs to, and the scenario it runs (the runner says both). */
export const CHECK_SET = process.env.CELLS_CHECK_SET === "routine" ? "routine" : "release";
export const SCENARIO = process.env.CELLS_CHECK_SCENARIO || null;

/** The rows kept for a release, by the scenario that has them and the words forRelease() is given. */
export const ROWS = Object.freeze([
  { scenarios: ["catalogue-shelf-720", "catalogue-shelf-phone"], row: "the organelle sweep", why: "the same 30-way sweep runs routinely at 1440 by 900 and at 360 by 780 (where a narrow window takes the List's way)" },
  { scenarios: ["tissue-play"], row: "the line's play watched whole", why: "watching the whole play takes 45 s; its schedule is held by tests/tissue_play.test.mjs, and the play's start by the routine rows" },
  { scenarios: ["tissue-sheet"], row: "the sheet's play watched whole", why: "watching the whole play takes 50 s; its schedule is held by tests/tissue_play.test.mjs" },
  { scenarios: ["catalogue-tabs"], row: "the bar at 390 px", why: "390 px lies between the 360 and 400 px phones the routine set keeps; catalogue-phone holds the bar at 390 routinely" },
]);

/**
 * Whether a row kept for a release runs in this run: it does in the release set, and in every scenario its declaration
 * does not name; in the routine set, in a scenario it names, it is said as not run (a line `release  <row>` the runner
 * counts) and the tool goes on without it.
 */
export function forRelease(row, { set = CHECK_SET, scenario = SCENARIO } = {}) {
  const declared = ROWS.find((one) => one.row === row);
  if (!declared) throw new Error(`forRelease: "${row}" is not declared in tools/lib/check_tiers.mjs`);
  if (set === "release" || !declared.scenarios.includes(scenario)) return true;
  console.log(`release  ${row}: kept for the release check (node tools/check_all.mjs --release)`);
  return false;
}
