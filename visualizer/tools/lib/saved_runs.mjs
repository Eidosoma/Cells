// Where saved runs truly lie. The adapters take only what lies under the root they are given (`--evidence`), and a run's folder that was moved to an
// archive is a link: under the link's own place it does not lie there.

import { existsSync, realpathSync } from "node:fs";
import path from "node:path";

/** The root that `run`, a folder named from `root`, truly lies under: `root` itself where nothing on the way is a link, or where the run is not there. */
export function rootOf(root, run) {
  const named = run ? path.join(root, run) : null, lies = named && existsSync(named) ? realpathSync(named) : "";
  return lies.endsWith(path.sep + run) ? lies.slice(0, -run.length - 1) : root;
}
