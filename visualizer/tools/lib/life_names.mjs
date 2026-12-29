// The names under which an animal's life is asked for beside the figures of bodies (body_files.mjs): `<species>-life`.

import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url)), LENSES = path.resolve(HERE, "..", "..", "src", "lenses"), TOOL = path.join(HERE, "life_files.mjs");
const LIVES = { names: ["xenopus-life"], bodies: path.resolve(HERE, "..", "..", "data", "species", "bodies") };
const CODE = [TOOL, ...["life_forms.mjs", "life_track.mjs"].map((name) => path.join(HERE, name)), ...["life_file.js", "body_mesh.js", "body_field.js"].map((name) => path.join(LENSES, name))];

/** The lives there are, where the figures asked for are the species' own (a test's folder of figures has none). */
export const lifeGiven = ({ bodiesDir } = {}) => (!bodiesDir || path.resolve(bodiesDir) === LIVES.bodies ? LIVES.names : []);
/** What makes a name's file, where it is a life's: { of: the species, tool, code }. */
export const lifeMaker = (name) => (LIVES.names.includes(name) ? { of: name.replace(/-life$/, ""), tool: TOOL, code: CODE } : null);
