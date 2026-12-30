// The names under which an animal's life is asked for beside the figures of bodies (body_files.mjs): `<species>-life`.

import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", ".."), TOOL = path.join(ROOT, "tools", "lib", "life_files.mjs");
const LIVES = { names: ["xenopus-life"], bodies: path.join(ROOT, "data", "species", "bodies") };
/** What its file is made by: a change of any of these gives it another key. */
const CODE = [
  TOOL, path.join(ROOT, "tools", "lib", "life_cells.mjs"), path.join(ROOT, "tools", "lib", "life_forms.mjs"), path.join(ROOT, "tools", "lib", "life_track.mjs"),
  path.join(ROOT, "src", "lenses", "life_file.js"), path.join(ROOT, "src", "lenses", "body_mesh.js"), path.join(ROOT, "src", "lenses", "body_field.js"),
];

/** The lives there are, where the figures asked for are the species' own (a test's folder of figures has none). */
export const lifeGiven = ({ bodiesDir } = {}) => (!bodiesDir || path.resolve(bodiesDir) === LIVES.bodies ? LIVES.names : []);
/** What makes a name's file, where it is a life's: { of: the species, tool, code }. */
export const lifeMaker = (name) => (LIVES.names.includes(name) ? { of: name.replace(/-life$/, ""), tool: TOOL, code: CODE } : null);
