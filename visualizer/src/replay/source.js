// Getting one run into the page, as schema/RUN_VIEW.md fixes it ("Packaged for the
// viewer"): the run is inline in the page, or it is fetched from beside the page. A file
// fetched is asked for at the address the page's files block gives its path (src/core/files.js),
// which is the path itself on a page with no block; it is named by its path all the same.

import { Run, validateReplay, validatePart, validateParts, PARTS_FORMAT } from "./run.js";
import { addressOf, readFiles } from "../core/files.js";

/** Base64 text to bytes, in a browser or in Node. */
export function decodeBase64(text) {
  if (typeof atob === "function") {
    const binary = atob(text);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index++) bytes[index] = binary.charCodeAt(index);
    return bytes.buffer;
  }
  const buffer = Buffer.from(text, "base64");
  return buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
}

/** How long to wait before a file that got no answer is asked for again, in milliseconds: once after each. */
const WAITS = [400, 1500];

/**
 * A file of a run, as parsed JSON. A request that gets no answer at all, or whose answer breaks off (a connection just
 * closed, a network that blinked: fetch throws a TypeError), is made again after each of WAITS before the page gives it up,
 * as src/lenses/protein_shelves.js asks for the other files beside the page (loadBeside). An answer is taken at its word,
 * "not there" included: `refused` gives the error for it.
 */
async function askedFor(address, fetcher, refused) {
  for (let attempt = 0; ; attempt++) {
    try {
      const response = await fetcher(address);
      if (!response.ok) throw refused(response.status);
      return await response.json();
    } catch (error) {
      if (attempt >= WAITS.length || !(error instanceof TypeError)) throw error;
      await new Promise((resolve) => setTimeout(resolve, WAITS[attempt]));
    }
  }
}

/** A run file (parsed JSON) as a Run. Throws with the first problems found if it breaks the contract. */
export function openReplay(file, entry = null) {
  const problems = validateReplay(file);
  if (problems.length) throw new Error(`the run file does not follow the replay format: ${problems.slice(0, 3).join("; ")}`);
  const buffer = decodeBase64(file.payload.data);
  if (buffer.byteLength !== file.payload.byte_length) {
    throw new Error(`the run's arrays are ${buffer.byteLength} bytes long, not the ${file.payload.byte_length} stated`);
  }
  return new Run(file.view, buffer, entry);
}

/**
 * Load the run a catalogue entry names. It is looked for in the page first
 * (<script type="application/json" data-replay="id">), then fetched from `entry.file`,
 * a URL relative to the page.
 */
export async function loadRun(entry, { root = globalThis.document, fetcher = globalThis.fetch } = {}) {
  let file = null;
  const inline = root?.querySelector?.(`script[type="application/json"][data-replay="${entry.id}"]`);
  if (inline) {
    file = JSON.parse(inline.textContent);
  } else {
    if (!entry.file) throw new Error("the catalogue gives no file for this run");
    if (typeof fetcher !== "function") throw new Error("this page cannot fetch the run");
    file = await askedFor(addressOf(entry.file, readFiles(root)), fetcher, (status) => new Error(`${entry.file} answered ${status}`));
  }
  const run = openReplay(file, entry);
  if (run.id !== entry.id) throw new Error(`the file holds run ${run.id}, not ${entry.id}`);
  return run;
}

// The files of a run's parts that are fetched or on their way, for the parts not yet taken in: run -> file -> a promise
// of { part id: its arrays }. A file of several parts is fetched once, however many of its parts are asked for; a part is
// taken out when it is taken in, and a file that could not be fetched is forgotten, so that it is asked for again.
const fetched = new WeakMap();

/**
 * Fetch one part of a run: records that come in a file of their own beside the run's, so
 * that the run's own file stays small (schema/QUANTITY_LAYERS.md, rule 10). It is looked
 * for in the page first (<script type="application/json" data-replay-part="run-id/part">),
 * then fetched. The file is the one the catalogue's line for the run names for the part
 * (`entry.parts`), else the one the run's view names: a file of that part alone
 * (cells.visualizer.replay_part@1), or one of several of the run's parts
 * (cells.visualizer.replay_parts@1), as the published page packages them (schema/RUN_VIEW.md,
 * "Parts published together"). Only the part asked for is taken in. Resolves when its
 * records can be read; an error names the file and the part.
 */
export async function loadPart(run, partId, { root = globalThis.document, fetcher = globalThis.fetch } = {}) {
  const part = run.parts.get(partId);
  if (!part) throw new Error(`the run has no part ${partId}`);
  if (part.loaded) return run;
  if (part.loading) return part.loading;
  const name = run.entry?.parts?.find?.((item) => item?.id === partId)?.file || part.file;
  part.loading = (async () => {
    const inline = root?.querySelector?.(`script[type="application/json"][data-replay-part="${run.id}/${partId}"]`);
    const where = inline ? `the page's copy of ${run.id}/${partId}` : `${name} (the part ${partId})`;
    try {
      if (inline) {
        const file = JSON.parse(inline.textContent);
        const problems = validatePart(file, run.id, partId);
        if (problems.length) throw new Error(problems[0]);
        run.attach(partId, decodeBase64(file.payload.data));
      } else {
        const { arrays, done } = await fetchedPart(run, partId, name, fetcher, root);
        run.attach(partId, arrays);
        done();
      }
    } catch (error) {
      if (!inline) fetched.get(run)?.delete(name); // a file whose part could not be taken in is fetched again when asked for again
      // The error names the file and the part and stays of its own kind: a load the network gave up on, asked for again and
      // given up (askedFor), is still a TypeError, as fetch throws it.
      const said = `${where}${/^answered /.test(error.message) ? " " : ": "}${error.message}`;
      throw error instanceof TypeError ? new TypeError(said, { cause: error }) : new Error(said, { cause: error });
    }
    return run;
  })();
  try {
    return await part.loading;
  } finally {
    part.loading = null;
  }
}

/**
 * The arrays of one part from the file `name`, fetched once for the run whatever else of it is asked for, and `done`, which
 * lets them go once the run has taken them in (and the file, once all its parts are in). It is asked for at the address the
 * files block of `root`'s page gives `name`.
 */
async function fetchedPart(run, partId, name, fetcher, root) {
  if (!fetched.has(run)) fetched.set(run, new Map());
  const files = fetched.get(run);
  if (!files.has(name)) {
    if (typeof fetcher !== "function") throw new Error("this page cannot fetch the run's records");
    const promise = (async () => {
      const file = await askedFor(addressOf(name, readFiles(root)), fetcher, (status) => new Error(`answered ${status}`));
      const several = file?.format === PARTS_FORMAT;
      const problems = several ? validateParts(file, run.id) : validatePart(file, run.id, partId);
      if (problems.length) throw new Error(problems[0]);
      return new Map((several ? file.parts : [file]).map((item) => [item.part, decodeBase64(item.payload.data)]));
    })();
    files.set(name, promise);
    promise.catch(() => files.get(name) === promise && files.delete(name));
  }
  const promise = files.get(name), held = await promise;
  if (!held.has(partId)) throw new Error(`the file holds no part ${partId}`);
  const done = () => {
    held.delete(partId);
    if (!held.size && files.get(name) === promise) files.delete(name);
  };
  return { arrays: held.get(partId), done };
}
