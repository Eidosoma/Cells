// The packages the spatial view's own checks write for themselves (tests/spatial_view.test.mjs, tools/check_spatial.mjs),
// beside the conformance fixtures: written by tools/lib/spatial_test_packages.py with the fixture tool's own functions,
// and packed by tools/pack_replay.py. Their numbers are invented.

import { spawnSync } from "node:child_process";
import path from "node:path";

/** Write the source packages `names` under `sources` and pack each into `packages`/<name>. Throws where one cannot be. */
export function writeTestPackages(root, names, sources, packages) {
  const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
  const made = python(path.join(root, "tools", "lib", "spatial_test_packages.py"), sources, ...names);
  if (made.status !== 0) throw new Error(`the checks' own packages could not be written: ${made.stderr}`);
  for (const name of names) {
    const packed = python(path.join(root, "tools", "pack_replay.py"), path.join(sources, name), path.join(packages, name));
    if (packed.status !== 0) throw new Error(`${name} could not be packed: ${packed.stderr}`);
  }
}
