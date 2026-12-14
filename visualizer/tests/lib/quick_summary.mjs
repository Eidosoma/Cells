// The rebuilds' summary (npm test), beside node's own: how many rebuilds were skipped because they had passed before on
// the same inputs (tests/lib/test_cache.mjs), each named, and that `npm run test:release` runs them. A test skipped for
// any other reason is node's own count, not this one.
import path from "node:path";
import { ROOT, SKIP_MARK } from "./test_cache.mjs";

export default async function* quickSummary(source) {
  const skipped = [];
  for await (const event of source) {
    if (event.type !== "test:pass" || typeof event.data.skip !== "string" || !event.data.skip.startsWith(SKIP_MARK)) continue;
    skipped.push(`${event.data.file ? path.relative(ROOT, event.data.file) : "?"} › ${event.data.name}`);
  }
  if (!skipped.length) yield `ℹ ${SKIP_MARK} none (each rebuild ran: its inputs changed, or it had not passed before here)\n`;
  else {
    yield `ℹ ${SKIP_MARK} ${skipped.length} ${skipped.length === 1 ? "rebuild" : "rebuilds"}, each passed before on the same inputs; npm run test:release runs ${skipped.length === 1 ? "it" : "them"}:\n`;
    for (const name of skipped) yield `ℹ   ${name}\n`;
  }
}
