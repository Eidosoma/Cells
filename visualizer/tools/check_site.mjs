#!/usr/bin/env node
// The site's acceptance check (docs/HOSTING_AND_API.md, sections 10 to 12): a visit to a release asks no host but the
// site's own, and every file it fetches from the store the releases share.
//
//   node tools/check_site.mjs --site SITE [--id v49] [--twin v49b] [--passed RECORD] [--out DIR] [--no-pictures]
//
// --passed RECORD: the site-check.json of a candidate that passed this check. Where the release is that candidate staged
// again (the same objects of the store, the same pages but for the name and the date, the same files of the viewer, each
// read from the site's folder: tools/lib/site_passed.mjs), only what is new is checked: everything that needs no browser, and one
// opening each of the root page and the release's page. Otherwise every row is run, as without it. The check says which
// of the two it is, and why.
// SITE is a site folder as tools/stage_site.mjs writes it (SITE/r/<id>/, the store SITE/r/store/, and SITE/index.html, the
// pointer, once one is moved). A release staged before the store (its release.json names no store objects) is refused in
// words: it is checked by the check of the commit it was staged at. The check comes before the pointer moves: the root
// page is served from r/<id>/root.html, which --release copies over the pointer byte for byte, with its compressed copies
// where the release has them. The rest of SITE is served
// on 127.0.0.1 as a plain file server serves it (deploy/caddy/site.caddy is the example): index.html for a folder's
// address whatever the query string, a release's compressed copies (.br, .gz) where the request accepts them, other
// HTML, JSON, JavaScript and CSS compressed as they are sent (gzip), the site's content policy (stage_site.mjs,
// sitePolicy) and its cache headers. Then the root page and /r/<id>/ are each opened cold in headless Chrome at three
// addresses (the opening view, ?lens=machines&species=human, ?lens=experiments), and each holds:
//   - only the live entry page may request the Plausible script. The check supplies a stub and makes no external requests;
//   - no file is missing (every answer of the server is 200), and the page's two fonts arrive from the fonts' folder in the store;
//   - no console error and no exception;
//   - the viewer read its host profile, and its base address is the release's folder;
//   - a press on another tab keeps the address where it was (the root at the root, not inside the release's folder);
// and the bytes as sent stand beside the raw bytes, and beside what brotli's and gzip's copies would send, for each first
// visit. What the site says of itself is held too, on both pages:
//   - the head: the title and description of the About words, the site's address as canonical and as og:url, the share
//     picture as og:image (the release's own, a JPEG of 1200 by 630 within 200 kB), the large-image card, and structured
//     data for the site and its source code whose one name of anyone is the About words' credit (data/site/about.json):
//     the site's publisher and the source code's author, an organisation by name;
//   - the text without script: with script switched off, the About words stand whole as HTML (a heading, the paragraphs,
//     the credit, the source code in a new tab and no licence link, each view a link), no cover stands, and nothing is
//     fetched from another host; with script, the page puts them away once it has drawn;
//   - the cover while the page loads (20 November 2026), each page loaded on a slow line (the browser's own throttling,
//     128 kB/s and 150 ms; the page a shell of some 15 kB as sent, its script some 0.9 MB as sent from the store), in the
//     light theme and the dark one: looked at on the first
//     frame the cover stands whole (and, where the page first painted before that, at that paint: nothing but the page's
//     own background, no word of the text) and again at about one second, before the page has drawn, the cover
//     stands over the window in the page's own background for the theme, its ring in the window's middle (a sixth of the window's shorter side, between 96 and 160 px, in
//     the accent), a status in the page's words, and no word of the About text is seen, under the window's middle or
//     reached by a Tab press; once the page has drawn, cover and text are both put away. Where less motion is asked for
//     the ring does not turn. On a line slow enough that the page cannot draw in COVER_WAIT seconds, the cover lets the
//     About words through at that time (its links pressed and reached), the page's script not yet run (its element not
//     defined, the document not complete: the shell's HTML is read at once, so the document is "interactive" while its
//     script comes, where the whole page of before was still "loading"), and when the page then draws, both are put away.
//     Each look is taken by the page itself at that time of its own clock (a script given to the browser for each new
//     document sets the page's own timers), so that the way from here to the page, slow under load, does not move it;
//     a look the page itself took late, past its row's window, is taken again once on a new load, and the rows are held to
//     that load by the same rule. Planted, caught: the cover taken away as it stands fails the rule at both looks.
//     Pictures of each look go to DIR/pictures (the root page also on a phone of 360 px, and with script off).
//     --no-pictures keeps every check and clock threshold when a software screenshot stalls the next sample.
//     --rows cover runs the cover's rows alone (and what the site says of itself), for a change to them.
//     --rows scene runs those and the rows of the page's data file that did not arrive.
//   - the root files, served as --release will put them at the root (the release's own, before the pointer moves):
//     robots.txt lets every reader read everything and never closes /r/, and names the sitemap; the sitemap lists the
//     root; llms.txt names the release's files, its cards, the contracts and the source.
// The store (section 12), without a browser: each key of the files block answers at its address in the store (a year,
// immutable) and as missing at the release's folder, the root page's block is the release page's and the unlisted page's
// the same files and no package (planted, caught: a key at another hash); the shell: each page holds no module script
// and no scene of its own and names the store's, which answer with their listed bytes, and its bytes raw and as sent are
// recorded (planted, caught: the old whole page, the script and scene put back into it); and with --twin, a release
// staged from the same tree (one commit, one staged page) shares every object, the later staging having written none
// (planted, caught: one object of the twin's list at another address). In the browser: every file the block names is
// asked at its address in the store and none at the release's, over every request of the run's visits made while the
// site is served as staged (planted, caught: the root page with its block taken out); one visit to a package fetches no
// data file twice (planted, caught: the page fetching one again); and on the public page, a package's second visit in
// the same browser fetches no data file, its data kept in Cache Storage under the package's hash (planted, caught: the
// keep let go between the visits). About on the public page, the package open and its data kept, ends with its part on
// what this browser keeps (the About words' sentence, the line of the keep's total, the button that forgets it), and
// pressed, the line says it is forgotten, no cache of the keep stands and the package goes on playing (planted, caught:
// Cache Storage cleared before About opens; a Cache Storage that refuses every delete); on the unlisted page About has
// no such part and Cache Storage holds nothing (planted, caught: the part put in; a keep's cache opened). Each package's
// cold visit clears the site's Cache Storage first.
// The play packages of the spatial replay the release carries (docs/HOSTING_AND_API.md, section 11), where it carries some:
//   - without a browser: packages/index.json as served is the local server's own list of the folders that stand
//     (tools/serve.mjs, listPackages), and names exactly the packages release.json says were carried; both pages' host
//     profile names the folder; llms.txt names each package's address; the release matches its release.json;
//   - each package opened cold at the root and at /r/<id>/ (?lens=experiments&package=<id>), its first picture drawn, every
//     run's whole check ended sound, played; every file of it a player reads (all but the packager's report) fetched at
//     its address in the store, as the files block gives it, nothing of another package; no host but the site's own, no file missing, no
//     console error; and the address the page writes names that package. The bytes and requests to the first picture
//     and to the check's end, raw and as sent, are recorded (what a visit costs). bodies-in-medium opens on its whole
//     picture by its hint alone: the level seen through, the marks of what moved, every body's trail, a body's card;
//   - the Experiments landing at both lists exactly the carried packages, and offers neither open action (no folder of
//     this machine, nothing of "this machine"), and the page says it is not a local page;
//   - the page's list of its packages dropped by the browser: once, a package's link opens all the same; at every try, the
//     package's card and the landing each say so, and “Try again” brings it (planted, caught: the ask handed on at once);
//   - the page's data file (its scene) dropped by the browser: once, the page opens all the same; at every try, it says so,
//     and “Try again” opens it;
//   - planted faults, each caught: by the staging (sitePackages, on copies of the release's own packages): a package
//     marked private, one that states no licence, one over the cap (the cap given smaller than the package), one not on
//     the list, a stray file in a package's folder and one beside the folders; and on a copy of the release (its files
//     linked, then changed): a file of a package changed after staging (the release's own check, verifyRelease, and the
//     page's reader, which refuses the run; the file changed in its object in the planted copy's store, each object of the
//     release linked there), a private package and one with no licence put into packages/ and its list by
//     hand (the page refuses each in its own words: the second door), a package put beside them that the list does not
//     name (the page refuses it unread), the local server's word written into the release's pages (the public page does
//     not turn local: no folder offered, the private package still refused), and the artifact's page (the release's page
//     without its host profile and its files block, as the artifact's is: no package offered or opened);
//   - a package carried and not listed (its list's entry `"listed": false`): packages/index.json and release.json say it
//     so; llms.txt and the sitemap name it nowhere (its address, its folder or its title); the landing at both pages
//     leaves it out; it opens cold at its address at both and plays as every package does. Planted, each found: its line
//     written into llms.txt, its address into the sitemap (no browser), and its mark taken out of a copy of the release's
//     list, which the landing then lists; and a package marked private and not listed is still refused by its address.
// No keep on the unlisted page: a package opened twice to the end of its checks, the second visit fetches again every
// data file the first fetched, and Cache Storage holds nothing of the site's. Planted, a cache opened by the page, found.
// (The public page's keep is the store's row above; the local page's own row is the spatial check's.)
// And unlisted experiments (section 11; the owner's decision of 11 December 2026), on a scratch folder of them beside the
// site, made by the owner's tool (tools/unlisted_experiment.mjs), each a copy of the first carried package's own files: one
// marked private, one public, one marked private that states no licence. The route /experiments/<UUID>/ is served as the
// example server serves it (the release's unlisted.html, as --unlisted would copy it; the package's files from its folder;
// anything else as a missing page). Held: the tool says the page would play each; the release's unlisted page has its base,
// its profile, `noindex, nofollow` and `no-referrer`, and no analytics script; the route's headers; twelve addresses that
// must answer as missing; no file of the release names an unlisted experiment; each opens cold and plays, its card says
// what it is, no analytics of any kind, its package from its own folder alone; a word of the address is not taken; its
// other tabs keep its path; the landing's place says what it is; the unlisted page elsewhere opens nothing; the public
// pages refuse its package however asked. Planted, each caught: the analytics script on the unlisted page; the experiment
// named in a list; the unlisted page taking a package from a word of its address; a public page playing a private
// manifest (these two in a changed copy of the page's script, at a path of its own that the planted page names); the
// route answering an address above a package's folder.
// The browser's own request for /favicon.ico (no page asks for it) is said apart. --id is the release the pointer on disk
// names unless given. Into DIR (out/check-site unless given) goes site-check.json; the planted copies are made in a folder
// of their own under DIR and removed at the end.
//
// One browser: it takes a place of the lock in tools/lib/browser_lock.mjs. Start Chrome through tools/chrome_gpu.sh
// (CHROME=$PWD/tools/chrome_gpu.sh), as every browser run here; the first page of the fresh browser is not judged.

import { createHash } from "node:crypto";
import { createReadStream, existsSync } from "node:fs";
import { chmod, constants, copyFile, cp, link, lstat, mkdir, mkdtemp, readFile, readdir, rm, stat, writeFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import zlib from "node:zlib";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { treeOf } from "./lib/git_state.mjs";
import { CHECK_FORMAT, sha256Of, wholeCheckNeeded } from "./lib/site_passed.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { ROOT, THREE_FILES } from "./lib/build_page.mjs";
import { COMPRESSIBLE, TEXTUAL, COVER_WAIT, PLAUSIBLE_SCRIPT, ROOT_FILES, SHARE, SHARE_SIZE, SITE, UNLISTED_PAGE, UNLISTED_ROBOTS, contentType, jpegSize, packageAddress, pageColours, sitePolicy, verifyRelease } from "./stage_site.mjs";
import { UUID_V4 } from "../src/core/host.js";
import { checkUnlisted, newUnlisted } from "./unlisted_experiment.mjs";
import { LIST_FORMAT, PACKAGES_FOLDER, sitePackages } from "./lib/site_packages.mjs";
import { listPackages } from "./serve.mjs";
import { MANIFEST_FILE } from "../src/spatial/contract.js";
import { KEEP_PREFIX } from "../src/lenses/spatial_keep.js";
const CREDIT = JSON.parse(await readFile(path.join(ROOT, "data", "site", "about.json"), "utf8")).credit; // what names anyone

const args = process.argv.slice(2);
const savePictures = !args.includes("--no-pictures");
const value = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
// --rows cover: the cover's rows alone (with what the site says of itself, which needs no browser), for a change to them
// to be held without the whole check; the site's check is every row, as before, unless it is given.
// --rows scene: with those, the rows of the page's data file that did not arrive.
const ROWS = value("--rows", null);
if (ROWS !== null && ROWS !== "cover" && ROWS !== "scene") {
  console.error(`--rows names the rows run alone: cover or scene (not ${JSON.stringify(ROWS)})`);
  process.exit(2);
}
const everyRow = ROWS === null;
// --passed RECORD: a candidate's record, by which a release that is the same is checked only in what is new.
const PASSED = value("--passed", null);
if (PASSED !== null && !everyRow) {
  console.error("--passed and --rows say two things: give one");
  process.exit(2);
}
const SITE_DIR = value("--site") ? path.resolve(value("--site")) : null;
if (!SITE_DIR || !existsSync(path.join(SITE_DIR, "r"))) {
  console.error("usage: node tools/check_site.mjs --site SITE [--id ID] [--out DIR]  (SITE holds r/<id>/, and index.html once a pointer is moved)");
  process.exit(2);
}
const OUT = path.resolve(value("--out", path.join(ROOT, "out", "check-site")));
// --twin ID2: a release staged from the same tree as this one, for the row that holds the two share every store object.
const TWIN = value("--twin", null);
const pointer = existsSync(path.join(SITE_DIR, "index.html")) ? /<script type="application\/json" id="cells-host">([\s\S]*?)<\/script>/.exec(await readFile(path.join(SITE_DIR, "index.html"), "utf8"))?.[1] : undefined;
const pointed = pointer ? JSON.parse(pointer).release ?? null : pointer === undefined ? undefined : null;
const ID = value("--id", pointed ?? null);
if (!ID || !existsSync(path.join(SITE_DIR, "r", ID, "release.json"))) {
  console.error(`no release ${ID} in the site's r/ (give --id)`);
  process.exit(2);
}
// The release's own list (release.json), and its objects of the site's store (docs/HOSTING_AND_API.md, section 12). A
// release staged before the store (its release.json names none) was checked by the check of the commit it was staged at:
// this one holds the store's rows, and is not run on it.
const releaseFiles = JSON.parse(await readFile(path.join(SITE_DIR, "r", ID, "release.json"), "utf8"));
if (!releaseFiles.store?.objects?.length || !releaseFiles.shell) {
  console.error(`the release ${ID} was staged before the site's store (its release.json names no store objects, or no shell): it is checked by the check of the commit it was staged at`);
  process.exit(2);
}
if (TWIN !== null && (TWIN === ID || !existsSync(path.join(SITE_DIR, "r", TWIN, "release.json")))) {
  console.error(`--twin names another release of the same site (${TWIN} is ${TWIN === ID ? "this release" : "not in its r/"})`);
  process.exit(2);
}
const OBJECTS = releaseFiles.store.objects, SHELL = releaseFiles.shell;
/** The store object the release lists under a key (the path the page asks for it at), or by a role (the page's script, its scene). */
const objectOf = (key) => OBJECTS.find((object) => object.key === key) ?? null;
/** The file a store address names under a site's folder (the site's own, or a planted copy of it). */
const inStore = (site, address) => path.join(site, ...address.split("/").filter(Boolean));
/** Where the page finds a package's files: its folder object's address in the store, which the files block gives. */
const packagePath = (id) => objectOf(`${PACKAGES_FOLDER}/${id}/`)?.address ?? null;
/** A package's files, by their paths inside it, as release.json lists them. */
const packageFiles = (id) => objectOf(`${PACKAGES_FOLDER}/${id}/`)?.files ?? [];
const FONTS_AT = objectOf("vendor/fonts/")?.address ?? null;
/** A package's data file, by its path inside the package: what the keep holds, and what a visit should fetch once. */
const isData = (name) => /(^|\/)data\//.test(name);
// The root page is checked as it will stand once the pointer names this release: its root.html, which --release copies
// over SITE/index.html byte for byte, sent as its compressed copy where the release has one. So a release is checked before
// the pointer moves to it, and the pointer on disk, whatever it names, is not read.
const ROOT_PAGE = path.join(SITE_DIR, "r", ID, "root.html");
// The folder the server serves: the site, or a planted copy of it (the faults planted after staging, below).
let serving = SITE_DIR;
// An unlisted experiment's route (deploy/caddy/site.caddy, its route; docs/HOSTING_AND_API.md, section 11): the folder of
// unlisted experiments (a scratch one, made below), the pages served in place of the release's own where a fault is
// planted, and whether the route joins a package's path without holding it inside the package's folder (a fault planted).
let unlistedRoot = null, unlistedPageOverride = null, rootPageOverride = null, unlistedNaive = false;
const UNLISTED_HEADERS = { "x-robots-tag": UNLISTED_ROBOTS, "referrer-policy": "no-referrer" };
const missing = (response) => response.writeHead(404, { "content-type": "text/plain" }).end("not found");
/**
 * The route of an unlisted experiment, as the example server answers it: /experiments/<UUID>/ is the release's unlisted
 * page (the candidate's own, as --unlisted would copy it over SITE/.unlisted.html) where the folder of that UUID holds a
 * manifest; /experiments/<UUID>/package/<file> is that folder's file, a plain file inside it reached through no link;
 * anything else under /experiments/ (a UUID not in its form, or with no folder, a folder's own address, any path that
 * leaves the package's folder) is answered exactly as a missing page. Returns whether it answered.
 */
async function serveUnlisted(request, response, name, row) {
  if (!name.startsWith("/experiments/")) return false;
  const send = async (file, headers) => {
    const found = await stat(file).catch(() => null);
    if (!found?.isFile()) return missing(response);
    const accept = String(request.headers["accept-encoding"] || "");
    row.status = 200;
    row.raw = found.size;
    if (TEXTUAL.test(file) && /(^|[\s,])gzip($|[\s,;])/.test(accept)) {
      const body = zlib.gzipSync(await readFile(file), { level: 6 });
      row.encoding = "gzip, as sent";
      row.sent = body.length;
      return response.writeHead(200, { ...headers, "content-type": contentType(file), "content-encoding": "gzip", "content-length": body.length, vary: "Accept-Encoding" }).end(body);
    }
    row.sent = found.size;
    response.writeHead(200, { ...headers, "content-type": contentType(file), "content-length": found.size });
    createReadStream(file).pipe(response);
  };
  const page = /^\/experiments\/([^/]+)\/$/.exec(name), file = /^\/experiments\/([^/]+)\/package\/(.+)$/.exec(name);
  if (page && unlistedRoot && UUID_V4.test(page[1]) && (await stat(path.join(unlistedRoot, page[1], MANIFEST_FILE)).catch(() => null))?.isFile()) {
    await send(unlistedPageOverride ?? path.join(serving, "r", ID, UNLISTED_PAGE), { ...UNLISTED_HEADERS, "content-security-policy": sitePolicy({ unlisted: true }), "cache-control": "no-cache", "x-content-type-options": "nosniff" });
    return true;
  }
  if (file && unlistedRoot && UUID_V4.test(file[1])) {
    const parts = file[2].split("/");
    if (unlistedNaive) {
      // Planted: the path joined as it came, and whatever it reaches sent.
      await send(path.join(unlistedRoot, file[1], file[2]), { ...UNLISTED_HEADERS, "cache-control": "no-store" });
      return true;
    }
    if (!file[2].endsWith("/") && !parts.some((part) => !part || part === "." || part === ".." || part.startsWith(".") || part.includes("\\")) && !name.includes("\0")) {
      let here = path.join(unlistedRoot, file[1]), linked = false;
      for (const part of parts) {
        here = path.join(here, part);
        if ((await lstat(here).catch(() => null))?.isSymbolicLink()) linked = true;
      }
      if (!linked) {
        await send(here, { ...UNLISTED_HEADERS, "cache-control": "no-store", "x-content-type-options": "nosniff" });
        return true;
      }
    }
  }
  missing(response);
  return true;
}
const WIDTH = 1280, HEIGHT = 720;
const QUIET_MS = 3000, LEAST_MS = 4000; // as tools/check_fetches.mjs: settled when nothing more is asked for this long
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const results = [];
const check = (name, ok, detail = "") => {
  results.push({ name, ok: Boolean(ok) });
  console.log(`${ok ? "pass" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
};
const note = (text) => console.log(`note  ${text}`);
const kb = (bytes) => `${(bytes / 1e3).toFixed(1)} kB`;
const began = Date.now();

// ---------------------------------------------------------------- the whole check, or only what is new
const TREE = await treeOf(ROOT);
const passed = PASSED === null ? null : await readFile(PASSED, "utf8").then(JSON.parse).catch(() => null);
const reason = PASSED === null ? "no candidate's record was given (--passed)" : await wholeCheckNeeded({ site: SITE_DIR, id: ID, record: passed, tree: TREE });
/** Whether every row is run: of everyRow, those that only a release that is no candidate staged again must have anew. */
const whole = everyRow && reason !== null;
if (everyRow) note(whole ? `the whole check, every row: ${reason}` : `the short check, what is new alone: ${ID} is ${passed.release}, which passed the whole check, staged again (the same objects of the store, the same pages but for the name and the date, the same files of the viewer)`);

// ---------------------------------------------------------------- the site, served as a plain file server serves it
const asked = [];
// What the check's interception holds: each request it let through to the site's own server, until the server has it or the
// browser says it failed (tools/check_site.mjs, before each package's visit: none held, then the server's list is cleared).
const holding = new Map(); // the interception's request id -> { path, network: the network's id }
const answered = (pathname) => {
  for (const [id, held] of holding) if (held.path === pathname) return void holding.delete(id);
};
const encodings = new Set();
const sizeOf = async (file) => (existsSync(file) ? (await stat(file)).size : null);
const server = http.createServer(async (request, response) => {
  const url = new URL(request.url, "http://localhost");
  let name;
  try {
    name = decodeURIComponent(url.pathname);
  } catch {
    return response.writeHead(400).end();
  }
  if (name.startsWith("/experiments/")) {
    const row = { path: url.pathname, query: url.search, status: 404, raw: 0, sent: 0, encoding: null, br: null, gz: null };
    asked.push(row);
    answered(url.pathname);
    return serveUnlisted(request, response, name, row);
  }
  if (name.split("/").some((part) => part === ".." || part.startsWith(".")) || name.includes("\0")) return missing(response); // answered as any missing page
  if (name.endsWith("/")) name += "index.html";
  const isPointer = name === "/index.html";
  // The root files as --release will put them beside the pointer: the release's own.
  const file = isPointer ? (rootPageOverride ?? path.join(serving, "r", ID, "root.html")) : ROOT_FILES.includes(name.slice(1)) ? path.join(serving, "r", ID, name.slice(1)) : path.join(serving, name);
  const found = await stat(file).catch(() => null);
  const row = { path: url.pathname, query: url.search, status: 404, raw: 0, sent: 0, encoding: null, br: null, gz: null };
  asked.push(row);
  answered(url.pathname);
  if (!found?.isFile()) return response.writeHead(404, { "content-type": "text/plain" }).end("not found");
  const accept = String(request.headers["accept-encoding"] || "");
  encodings.add(accept);
  const accepts = (kind) => new RegExp(`(^|[\\s,])${kind}($|[\\s,;])`).test(accept);
  const headers = {
    "content-type": contentType(file),
    "cache-control": name.startsWith("/r/") ? "public, max-age=31536000, immutable" : "no-cache",
    "x-content-type-options": "nosniff",
  };
  if (name.endsWith(".html")) headers["content-security-policy"] = sitePolicy();
  row.status = 200;
  row.raw = found.size;
  // What brotli's and gzip's copies would send: the release's own copy, or for the pointer its root.html's.
  [row.br, row.gz] = [await sizeOf(`${file}.br`), await sizeOf(`${file}.gz`)];
  if (COMPRESSIBLE.test(name)) headers.vary = "Accept-Encoding";
  for (const kind of ["br", "gz"]) {
    const copy = `${file}.${kind}`;
    // The pointer too: --release copies the release's root.html.br and .gz beside it.
    if (COMPRESSIBLE.test(name) && accepts(kind === "gz" ? "gzip" : "br") && existsSync(copy)) {
      row.encoding = kind === "gz" ? "gzip" : "br";
      row.sent = (await stat(copy)).size;
      response.writeHead(200, { ...headers, "content-encoding": row.encoding, "content-length": row.sent });
      createReadStream(copy).pipe(response);
      return;
    }
  }
  if (TEXTUAL.test(name) && accepts("gzip")) {
    // No copy beside it (a release staged without --compress): compressed as it is sent, as a server's own compression does.
    const body = zlib.gzipSync(await readFile(file), { level: 6 });
    row.encoding = "gzip, as sent";
    row.sent = body.length;
    response.writeHead(200, { ...headers, "content-encoding": "gzip", "content-length": body.length }).end(body);
    return;
  }
  row.sent = found.size;
  response.writeHead(200, { ...headers, "content-length": found.size });
  createReadStream(file).pipe(response);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
note(`serving ${path.basename(SITE_DIR)} at ${origin}/ (release ${ID}), until the check ends`);
note(`the root page is r/${ID}/root.html, as --release would copy it; the pointer on disk ${pointed === undefined ? "is not there yet" : pointed === ID ? `names ${ID} already` : `names ${pointed ?? "no release"}, and is not read`}`);

// ---------------------------------------------------------------- what the site says of itself, as served (no browser)
const said = { pages: {}, root: {} };
const attribute = (html, key, name) => new RegExp(`<meta ${key}="${name.replace(/[.:]/g, "\\$&")}" content="([^"]*)">`).exec(html)?.[1] ?? null;
const unescape = (text) => String(text ?? "").replace(/&quot;/g, '"').replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
for (const [which, at] of [["the root page", "/"], ["the release's page", `/r/${ID}/`]]) {
  const html = await (await fetch(`${origin}${at}`)).text();
  const head = html.slice(0, html.indexOf("</head>"));
  const image = attribute(head, "property", "og:image");
  const picture = await readFile(path.join(SITE_DIR, "r", ID, SHARE)).catch(() => null);
  let data = null;
  try {
    data = JSON.parse(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/.exec(head)?.[1] || "null");
  } catch {}
  const graph = data?.["@graph"] || [];
  const site = graph.find((item) => item["@type"] === "WebSite"), code = graph.find((item) => item["@type"] === "SoftwareSourceCode");
  const title = /<title>([^<]*)<\/title>/.exec(head)?.[1] ?? null, description = attribute(head, "name", "description");
  check(`${which}: its head has a title and a description, and the site's address as canonical and og:url`, title && description && head.includes(`<link rel="canonical" href="${SITE}">`) && attribute(head, "property", "og:url") === SITE && attribute(head, "property", "og:title") === title && attribute(head, "property", "og:description") === description, JSON.stringify({ title, canonical: /<link rel="canonical" href="([^"]*)">/.exec(head)?.[1] }));
  check(`${which}: its link preview is the large-image card with the release's own picture, ${SHARE_SIZE.width} by ${SHARE_SIZE.height}, within ${SHARE_SIZE.most / 1000} kB`, image === `${SITE}r/${ID}/${SHARE}` && attribute(head, "name", "twitter:card") === "summary_large_image" && picture && picture.length <= SHARE_SIZE.most && JSON.stringify(jpegSize(picture)) === JSON.stringify({ width: SHARE_SIZE.width, height: SHARE_SIZE.height }) && attribute(head, "property", "og:image:width") === String(SHARE_SIZE.width) && attribute(head, "property", "og:image:height") === String(SHARE_SIZE.height) && !/twitter:(site|creator)/.test(head), JSON.stringify({ image, bytes: picture?.length, size: picture && jpegSize(picture) }));
  const by = JSON.stringify({ "@type": "Organization", name: CREDIT?.organisation });
  check(`${which}: its structured data names the site and its source code (name, description, repository, licence, address), and its one name of anyone is the credit's organisation, the site's publisher and the code's author`, site?.name && site.url === SITE && unescape(site.description) === unescape(description) && code?.name && code.description && /^https:\/\//.test(code.codeRepository || "") && /\/LICENSE$/.test(code.license || "") && JSON.stringify(site.publisher) === by && JSON.stringify(code.author) === by && !site.author && !code.publisher && !/"(creator|copyrightHolder|maintainer|contributor|funder|sponsor|email|telephone|sameAs|logo)"|"Person"/.test(JSON.stringify(data)), JSON.stringify({ types: graph.map((item) => item["@type"]), license: code?.license, publisher: site?.publisher, author: code?.author }));
  said.pages[at] = { title, description, image, data };
}
const served = {};
for (const name of ["robots.txt", "sitemap.xml", "llms.txt"]) {
  const answer = await fetch(`${origin}/${name}`);
  served[name] = { status: answer.status, type: answer.headers.get("content-type"), text: answer.status === 200 ? await answer.text() : "" };
}
const robots = served["robots.txt"].text;
check("robots.txt: every reader may read everything, /r/ is never closed, and the sitemap is named", served["robots.txt"].status === 200 && /^text\/plain/.test(served["robots.txt"].type || "") && /^User-agent: \*$/m.test(robots) && !/^Disallow:\s*\S/m.test(robots) && robots.includes(`Sitemap: ${SITE}sitemap.xml`), JSON.stringify({ status: served["robots.txt"].status, type: served["robots.txt"].type, lines: robots.split("\n").filter((line) => line && !line.startsWith("#")) }));
check("sitemap.xml: it lists the root", served["sitemap.xml"].status === 200 && /xml/.test(served["sitemap.xml"].type || "") && served["sitemap.xml"].text.includes(`<loc>${SITE}</loc>`), served["sitemap.xml"].type || String(served["sitemap.xml"].status));
const llms = served["llms.txt"].text, sitemapServed = served["sitemap.xml"].text;
// The cards, as the release serves them: from their address in the store.
const cardsObject = objectOf("cards.json");
const releaseCards = cardsObject ? await readFile(inStore(SITE_DIR, cardsObject.address), "utf8").then(JSON.parse, () => null) : null;
const titles = (releaseCards?.cards || []).map((card) => card.title).filter(Boolean);
check("llms.txt: the About words, the views, every card's title (at least one), the release's files at their addresses in the store and its contracts, and the source", served["llms.txt"].status === 200 && llms.startsWith("# Cells\n") && llms.includes(`${SITE}r/${ID}/release.json`) && llms.includes(`${SITE}?lens=`) && titles.length > 0 && titles.every((title) => llms.includes(title)) && llms.includes(`${SITE}${cardsObject.address.slice(1)}`) && !llms.includes(`${SITE}r/${ID}/cards.json`) && /\]\(https:\/\/github\.com\/[^)]*\/schema\/[A-Z_]+\.md\)/.test(llms) && llms.includes("## Source"), JSON.stringify({ status: served["llms.txt"].status, bytes: llms.length, cards: titles.length, missing: titles.filter((title) => !llms.includes(title)).slice(0, 3) }));
said.root = Object.fromEntries(Object.entries(served).map(([name, item]) => [name, { status: item.status, type: item.type, bytes: Buffer.byteLength(item.text) }]));
note(`the release's files: ${releaseFiles.files.length} of its own and ${OBJECTS.length} objects of the store; the root files as served: ${JSON.stringify(said.root)}`);

// ---------------------------------------------------------------- the site's store, as served (no browser)
/** One answer of the server, its bytes whole: the headers, the status, and the body as sent (for HEAD, none). */
const answerOf = (address, { encoding = "identity", method = "GET" } = {}) =>
  new Promise((resolve) => {
    const request = http.request({ host: "127.0.0.1", port: server.address().port, path: address, method, headers: { "accept-encoding": encoding } }, (response) => {
      const chunks = [];
      response.on("data", (chunk) => chunks.push(chunk));
      response.on("end", () => resolve({ status: response.statusCode, headers: response.headers, body: Buffer.concat(chunks) }));
    });
    request.on("error", (error) => resolve({ status: 0, headers: {}, body: Buffer.alloc(0), error: error.message }));
    request.end();
  });
const IMMUTABLE = "public, max-age=31536000, immutable";
const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");
const escaped = (text) => text.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
/** The files block a page carries, as the page reads it (null where it has none or it is no JSON). */
const blockOf = (html) => {
  try {
    return JSON.parse(/<script type="application\/json" id="cells-files">([\s\S]*?)<\/script>/.exec(html)?.[1] ?? "null");
  } catch {
    return null;
  }
};
const storeRecord = { objects: OBJECTS.length, block: null, shell: null, twin: null, browser: null, keep: null, about: null, unlistedAbout: null, twice: [] };
// The folder of the check's planted copies (removed at the end).
await mkdir(OUT, { recursive: true });
let plants = await mkdtemp(path.join(OUT, "plants-"));
if (everyRow) {
  // The release's own files: what its release.json says of it, each file with its bytes and SHA-256, and each compressed
  // copy unpacking to its file (a server sends the copy in the file's place).
  const notItself = await verifyRelease(path.join(SITE_DIR, "r", ID));
  for (const file of releaseFiles.files) {
    const bytes = await readFile(path.join(SITE_DIR, "r", ID, file.path)).catch(() => null);
    for (const [kind, unpack] of [["br", zlib.brotliDecompressSync], ["gz", zlib.gunzipSync]]) {
      if (!file[kind] || !bytes) continue;
      try {
        if (!unpack(await readFile(path.join(SITE_DIR, "r", ID, `${file.path}.${kind}`))).equals(bytes)) notItself.push(`${file.path}.${kind} unpacks to another file`);
      } catch {
        notItself.push(`${file.path}.${kind} does not unpack`);
      }
    }
  }
  check("the release's own files: release.json gives its name, its day and its commit, a tree with no change in it; every file and every object of the store has its bytes and SHA-256, and each compressed copy unpacks to its file", releaseFiles.release === ID && /^\d{4}-\d{2}-\d{2}$/.test(releaseFiles.date) && /^[0-9a-f]{40}$/.test(releaseFiles.viewer?.commit ?? "") && releaseFiles.viewer.clean === true && !notItself.length, notItself.slice(0, 3).join("; ") || `${releaseFiles.date}, ${releaseFiles.viewer?.commit?.slice(0, 12)}, clean ${releaseFiles.viewer?.clean}; ${releaseFiles.files.length} files, ${OBJECTS.length} objects`);
  // Each key of the files block, as the pages serve it: at its address in the store it answers, as every file under /r/
  // (a year, immutable), and at the release's folder it answers as missing: the release no longer holds it. A folder key
  // (a package) is asked by its manifest. The root page's block is the release page's, and the unlisted page's the same
  // files with no package.
  const pageOf = async (address) => (await answerOf(address)).body.toString("utf8");
  const [page, rootPage, unlistedPage] = [await pageOf(`/r/${ID}/`), await pageOf("/"), await pageOf(`/r/${ID}/${UNLISTED_PAGE}`)];
  const block = blockOf(page), rootBlock = blockOf(rootPage), unlistedBlock = blockOf(unlistedPage);
  const entries = Object.entries(block?.files ?? {});
  const holdsKey = async ([key, hash], store = block?.store) => {
    const folder = key.endsWith("/");
    const address = `${store}${hash}/${(folder ? key.slice(0, -1) : key).split("/").pop()}${folder ? "/" : ""}`;
    const asked = folder ? `${address}${MANIFEST_FILE}` : address;
    const [atStore, atRelease] = [await answerOf(asked, { method: "HEAD" }), await answerOf(`/r/${ID}/${folder ? `${key}${MANIFEST_FILE}` : key}`, { method: "HEAD" })];
    const listed = objectOf(key);
    const wrong = !listed || listed.address !== address ? "not the address release.json lists" : atStore.status !== 200 ? `${atStore.status} at the store` : atStore.headers["cache-control"] !== IMMUTABLE ? `${atStore.headers["cache-control"]} at the store` : atRelease.status !== 404 ? `${atRelease.status} at the release's folder` : null;
    return wrong ? `${key}: ${wrong}` : null;
  };
  const wrong = [];
  for (const entry of entries) {
    const said_ = await holdsKey(entry);
    if (said_) wrong.push(said_);
  }
  const sameBlock = JSON.stringify(rootBlock) === JSON.stringify(block) && JSON.stringify(unlistedBlock?.files) === JSON.stringify(Object.fromEntries(entries.filter(([key]) => !key.startsWith(`${PACKAGES_FOLDER}/`))));
  check(`the files block: each of its ${entries.length} keys answers at its address in the store (a year, immutable) and as missing at the release's folder; the root page's block is the release page's, and the unlisted page's the same files and no package`, block?.format === "cells.visualizer.files@1" && block.store === "/r/store/" && entries.length > 0 && entries.length === releaseFiles.block.keys && !wrong.length && sameBlock, JSON.stringify({ keys: entries.length, listed: releaseFiles.block.keys, wrong: wrong.slice(0, 4), sameBlock }));
  const plantedKey = await holdsKey([entries[0][0], "0".repeat(32)]);
  check("planted, caught by the same rule: a key of the block at another hash", plantedKey !== null, plantedKey ?? "not caught");
  storeRecord.block = { keys: entries.length, unlisted_keys: Object.keys(unlistedBlock?.files ?? {}).length, wrong };

  // The shell: each page holds no module script and no scene of its own, but names the store's (release.json's shell),
  // each answering at its address with the listed bytes. Its bytes, raw and as sent.
  const holdsShell = (html) => !/<script type="module">/.test(html) && html.split(`<script type="module" src="${SHELL.script}"></script>`).length === 2 && new RegExp(`<cells-viewer [^>]*src="${escaped(SHELL.scene)}"`).test(html) && !/<cells-viewer[^>]*>(?:(?!<\/cells-viewer>)[\s\S])*<script type="application\/json">/.test(html);
  const parts = {};
  for (const [role, address] of [["the page's module script", SHELL.script], ["the page's scene", SHELL.scene]]) {
    const answer = await answerOf(address), listed = OBJECTS.find((object) => object.role === role);
    parts[role] = { address, status: answer.status, cache: answer.headers["cache-control"], bytes: answer.body.length, same: Boolean(listed) && listed.address === address && sha(answer.body) === listed.sha256 };
  }
  const pages = {};
  for (const [name, address] of [["root.html", "/"], ["index.html", `/r/${ID}/`], [UNLISTED_PAGE, `/r/${ID}/${UNLISTED_PAGE}`]]) {
    const [plain, br, gzip] = [await answerOf(address), await answerOf(address, { encoding: "br" }), await answerOf(address, { encoding: "gzip" })];
    pages[name] = { raw: plain.body.length, br: br.headers["content-encoding"] === "br" ? br.body.length : null, gzip: gzip.headers["content-encoding"] === "gzip" ? gzip.body.length : null, listed: SHELL.pages?.[name] ?? null, shell: holdsShell(plain.body.toString("utf8")) };
  }
  check("the shell: each page (the root, the release's, the unlisted) holds no module script and no scene of its own and names the store's (release.json's shell), each answering there (a year, immutable) with the listed bytes; each page's raw bytes are its listed bytes", Object.values(pages).every((one) => one.shell && one.raw === one.listed) && Object.values(parts).every((one) => one.status === 200 && one.cache === IMMUTABLE && one.same), JSON.stringify({ pages, parts }));
  // Planted: the old whole page, the shell with its script and scene put back inline, served as the root page.
  const scriptText = (await answerOf(SHELL.script)).body.toString("utf8"), sceneText = (await answerOf(SHELL.scene)).body.toString("utf8");
  const whole = rootPage.replace(`<script type="module" src="${SHELL.script}"></script>`, () => `<script type="module">${scriptText}</script>`).replace(` src="${SHELL.scene}">`, ">").replace("</cells-viewer>", () => `<script type="application/json">${sceneText}</script></cells-viewer>`);
  rootPageOverride = path.join(plants, "root-whole.html");
  await writeFile(rootPageOverride, whole);
  const wholeServed = await answerOf("/", { encoding: "gzip" }), wholeRaw = await answerOf("/");
  rootPageOverride = null;
  check("planted, caught by the same rule: the old whole page (the script and the scene put back into the shell), served as the root page", !holdsShell(wholeRaw.body.toString("utf8")) && wholeRaw.body.length > pages["root.html"].raw, JSON.stringify({ raw: wholeRaw.body.length, sent: wholeServed.body.length, encoding: wholeServed.headers["content-encoding"] ?? null }));
  storeRecord.shell = { pages, parts, whole: { raw: wholeRaw.body.length, sent: wholeServed.body.length, encoding: wholeServed.headers["content-encoding"] ?? null } };
  note(`the shell, as sent: ${Object.entries(pages).map(([name, one]) => `${name} ${one.raw.toLocaleString("en-US")} bytes raw, ${one.br?.toLocaleString("en-US")} as brotli, ${one.gzip?.toLocaleString("en-US")} as gzip`).join("; ")}; its script ${parts["the page's module script"].bytes.toLocaleString("en-US")} bytes and its scene ${parts["the page's scene"].bytes.toLocaleString("en-US")} at their addresses in the store; the old whole page (planted) ${wholeRaw.body.length.toLocaleString("en-US")} bytes raw, ${wholeServed.body.length.toLocaleString("en-US")} as sent (${wholeServed.headers["content-encoding"] ?? "as it is"}: having no copy beside it, it is compressed as it is sent)`);

  // A release staged twice from one tree (--twin): every object at one address, the later staging having written none.
  if (TWIN !== null) {
    const twin = JSON.parse(await readFile(path.join(SITE_DIR, "r", TWIN, "release.json"), "utf8"));
    const mapOf = (one) => new Map((one.store?.objects ?? []).map((object) => [object.key ?? `the role: ${object.role}`, object.address]));
    const shares = (one, two) => one.size > 0 && one.size === two.size && [...one].every(([key, address]) => two.get(key) === address);
    const mine = mapOf(releaseFiles), theirs = mapOf(twin);
    const oneTree = Boolean(twin.viewer?.commit) && twin.viewer.commit === releaseFiles.viewer?.commit && twin.staged?.page?.sha256 === releaseFiles.staged?.page?.sha256;
    const written = [releaseFiles, twin].map((one) => one.totals?.store?.written?.objects ?? null);
    const twinSound = await verifyRelease(path.join(SITE_DIR, "r", TWIN));
    check(`a release staged twice from one tree (${ID} and ${TWIN}: one commit, one staged page) shares every object: each key and role at one address in both, the later staging having written none, and ${TWIN} held to its own list`, oneTree && shares(mine, theirs) && written.includes(0) && !twinSound.length, JSON.stringify({ commit: [releaseFiles.viewer?.commit, twin.viewer?.commit], page: [releaseFiles.staged?.page?.sha256, twin.staged?.page?.sha256], objects: [mine.size, theirs.size], differ: [...mine].filter(([key, address]) => theirs.get(key) !== address).slice(0, 3), written, twin: twinSound.slice(0, 2) }));
    const plantedTwin = new Map(theirs), [firstKey, firstAddress] = [...plantedTwin][0];
    plantedTwin.set(firstKey, firstAddress.replace(/^\/r\/store\/[0-9a-f]{32}\//, `/r/store/${"0".repeat(32)}/`));
    check("planted, caught by the same rule: the twin's list with one object at another address", !shares(mine, plantedTwin));
    storeRecord.twin = { release: TWIN, objects: theirs.size, written, shares: shares(mine, theirs) };
  } else note("--twin not given: the row of a release staged twice from one tree is not run");
}

// ---------------------------------------------------------------- the release's play packages, as served (no browser)
const carried = releaseFiles.packages?.carried ?? [];
const RELEASE_DIR = path.join(SITE_DIR, "r", ID);
let packagesRecord = null; // what the checks of the packages found, for site-check.json
const unlistedShared = {}; // what the unlisted experiments' checks without a browser made, for those in the browser
const fileOf = (name) => releaseFiles.files.find((file) => file.path === name) ?? null;
/** Whether a request's path is a file of a package: under a package's address in the store, or under a packages/ folder (the release's list aside). */
const PACKAGE_ADDRESSES = carried.map((pack) => packagePath(pack.id)).filter(Boolean);
const ofPackage = (at) => PACKAGE_ADDRESSES.some((address) => at.startsWith(address)) || (at.includes(`/${PACKAGES_FOLDER}/`) && !at.endsWith(`/${PACKAGES_FOLDER}/index.json`));
/** The list the local server's own function makes of the packages as they stand in the store (each folder object's folder), in its order. */
const storeListing = async (notListed = []) => {
  const all = [];
  for (const pack of carried) if (packagePath(pack.id)) all.push(...(await listPackages(path.dirname(inStore(SITE_DIR, packagePath(pack.id))), { notListed })));
  return all.sort((a, b) => a.id.localeCompare(b.id));
};
/** A package's folder as it stands in the store, under a site's folder. */
const packageFolder = (id, site = SITE_DIR) => inStore(site, packagePath(id));
/**
 * Copy a package's folder, each file written new (so that a planted change never reaches the release it was copied
 * from), and its own files alone: the release's compressed copies (.br, .gz) are the server's, not the package's.
 */
const copyFolder = async (from, to) => {
  await cp(from, to, { recursive: true, filter: (source) => !/\.(?:br|gz)$/.test(source) });
  const chmodAll = async (folder) => {
    for (const entry of await readdir(folder, { withFileTypes: true })) {
      const at = path.join(folder, entry.name);
      if (entry.isDirectory()) await chmodAll(at);
      else await chmod(at, 0o644);
    }
  };
  await chmodAll(to);
};
/**
 * Write a file anew in a planted copy: the copy's link to the release's file is undone first, so the release keeps its
 * own; and its compressed copies are taken away, so that the server sends the planted file and not the release's copy.
 */
const rewrite = async (file, bytes) => {
  for (const name of [file, `${file}.br`, `${file}.gz`]) await rm(name, { force: true });
  await writeFile(file, bytes);
};
const manifestOf = async (folder) => JSON.parse(await readFile(path.join(folder, MANIFEST_FILE), "utf8"));
if (carried.length && everyRow) {
  const index = await fetch(`${origin}/r/${ID}/${PACKAGES_FOLDER}/index.json`);
  const served = index.status === 200 ? await index.json().catch(() => null) : null;
  const own = await storeListing(carried.filter((pack) => pack.listed === false).map((pack) => pack.id));
  check(`${PACKAGES_FOLDER}/index.json, as served, is the local server's own list of the packages' folders as they stand in the store (tools/serve.mjs, listPackages), and names exactly the packages release.json says were carried, each at its address in the store`, JSON.stringify(served?.packages) === JSON.stringify(own) && JSON.stringify(own.map((item) => item.id).sort()) === JSON.stringify(carried.map((pack) => pack.id).sort()) && carried.every((pack) => packagePath(pack.id)), JSON.stringify({ status: index.status, served: served?.packages?.map((item) => item.id), own: own.map((item) => item.id), carried: carried.map((pack) => pack.id) }));
  const profiles = [];
  for (const at of ["/", `/r/${ID}/`]) profiles.push(JSON.parse(/<script type="application\/json" id="cells-host">([\s\S]*?)<\/script>/.exec(await (await fetch(`${origin}${at}`)).text())?.[1] || "null"));
  check(`both pages' host profile names the release's folder of packages (${PACKAGES_FOLDER}/), and no page of the release carries the local server's word`, profiles.every((profile) => profile?.packages === `${PACKAGES_FOLDER}/`) && !(await readFile(path.join(RELEASE_DIR, "index.html"), "utf8")).includes('<meta name="cells-packages"') && !(await readFile(ROOT_PAGE, "utf8")).includes('<meta name="cells-packages"'), JSON.stringify(profiles));
  check("llms.txt names each package the release lists by its title and its address on the site, and its manifest", carried.filter((pack) => pack.listed !== false).every((pack) => llms.includes(packageAddress(pack.id)) && llms.includes(pack.title) && llms.includes(`${PACKAGES_FOLDER}/${pack.id}/${MANIFEST_FILE}`)), JSON.stringify(carried.map((pack) => ({ id: pack.id, listed: pack.listed !== false, address: llms.includes(packageAddress(pack.id)), title: llms.includes(pack.title) }))));
  // A package carried and not listed: said as such where the release says what it serves, named nowhere a visitor or a
  // reader of the site is led. Its title counts where no package listed and no card has it.
  const hidden = carried.filter((pack) => pack.listed === false), sitemap = sitemapServed;
  const spokenTitles = new Set([...carried.filter((pack) => pack.listed !== false).map((pack) => pack.title), ...titles]);
  const leadsTo = (text, pack) => text.includes(packageAddress(pack.id)) || text.includes(`package=${pack.id}`) || text.includes(`${PACKAGES_FOLDER}/${pack.id}/`) || (Boolean(packagePath(pack.id)) && text.includes(packagePath(pack.id))) || (!spokenTitles.has(pack.title) && text.includes(pack.title));
  if (hidden.length) {
    check(`a package carried and not listed (${hidden.map((pack) => pack.id).join(", ")}): llms.txt and the sitemap name it nowhere (its address, its folder, its title); ${PACKAGES_FOLDER}/index.json gives it with listed false and release.json says it carried and not listed`, hidden.every((pack) => !leadsTo(llms, pack) && !leadsTo(sitemap, pack) && served?.packages?.find((item) => item.id === pack.id)?.listed === false) && typeof releaseFiles.packages.listed === "string" && carried.every((pack) => typeof pack.listed === "boolean"), JSON.stringify(hidden.map((pack) => ({ id: pack.id, llms: leadsTo(llms, pack), sitemap: leadsTo(sitemap, pack), index: served?.packages?.find((item) => item.id === pack.id) ?? null }))));
    const plantedLlms = `${llms}\n- [${hidden[0].title}](${packageAddress(hidden[0].id)}).\n`, plantedSitemap = sitemap.replace("</urlset>", `  <url><loc>${packageAddress(hidden[0].id)}</loc></url>\n</urlset>`);
    check("planted, each found by the same rule: the package not listed written into llms.txt, its address into the sitemap, and a line of its address in the store into llms.txt", leadsTo(plantedLlms, hidden[0]) && leadsTo(plantedSitemap, hidden[0]) && leadsTo(`${llms}\n- [a package](${SITE}${packagePath(hidden[0].id).slice(1)}${MANIFEST_FILE}).\n`, { ...hidden[0], title: "no such title" }));
  } else note("the release carries no package that it does not list: the rows of one are not run");
  const sound = await verifyRelease(RELEASE_DIR);
  check("the release matches its release.json, its store objects with it: every file of every package with its bytes and SHA-256 among them", !sound.length && carried.every((pack) => packageFiles(pack.id).some((file) => file.path === MANIFEST_FILE)) && Boolean(fileOf(`${PACKAGES_FOLDER}/index.json`)), sound.slice(0, 3).join("; "));
  note(`the release carries ${carried.length} packages: ${carried.map((pack) => `${pack.id} (${pack.files} files, ${pack.bytes.toLocaleString("en-US")} bytes, ${pack.example ? "an example" : "no example"}, ${pack.licence}, ${pack.visibility})`).join("; ")}; the cap ${releaseFiles.packages.cap_bytes.toLocaleString("en-US")} bytes a package, ${releaseFiles.packages.release_cap_bytes.toLocaleString("en-US")} a release`);
  // What the server sends of a package's files: its JSON documents compressed (the release's copies), its binary resources as they are.
  const kinds = { documents: [0, 0, 0], resources: [0, 0, 0] };
  for (const pack of carried) {
    for (const file of packageFiles(pack.id)) {
      const row = kinds[file.path.endsWith(".json") ? "documents" : "resources"];
      row[0] += 1;
      row[1] += file.bytes;
      row[2] += file.br?.bytes ?? file.bytes;
    }
  }
  note(`the packages' files: ${kinds.documents[0]} JSON documents, ${kinds.documents[1].toLocaleString("en-US")} bytes raw, ${kinds.documents[2].toLocaleString("en-US")} as their brotli copies; ${kinds.resources[0]} binary resources, ${kinds.resources[1].toLocaleString("en-US")} bytes raw, ${kinds.resources[2].toLocaleString("en-US")} as their brotli copies (each arrives as its own bytes, held to its digest by the reader)`);
  packagesRecord = { carried, kinds, staging: [], visits: [], plants: [], bodies: null };

  // Planted, each caught by the staging (sitePackages): copies of the release's own packages, each changed in one way.
  const list = { format: LIST_FORMAT, packages: carried.map((pack) => ({ id: pack.id, from: pack.from })) };
  const first = carried[0];
  const plantStaging = async (name, change, refusal, options = {}) => {
    const dir = path.join(plants, "staging", name);
    for (const pack of carried) await copyFolder(packageFolder(pack.id), path.join(dir, pack.id));
    await change(dir);
    let said = null;
    try {
      await sitePackages({ dir, list, ...options });
    } catch (error) {
      said = String(error.message || error);
    }
    check(`planted, the staging refuses it: ${name}`, said !== null && refusal.test(said), said ?? "nothing was refused");
    packagesRecord.staging.push({ name, said });
  };
  await plantStaging("a package marked private", async (dir) => rewrite(path.join(dir, first.id, MANIFEST_FILE), JSON.stringify({ ...(await manifestOf(path.join(dir, first.id))), visibility: "private" })), new RegExp(`packages/${first.id} is marked private`));
  await plantStaging("a package that states no licence", async (dir) => {
    const manifest = await manifestOf(path.join(dir, first.id));
    delete manifest.licence;
    await rewrite(path.join(dir, first.id, MANIFEST_FILE), JSON.stringify(manifest));
  }, new RegExp(`packages/${first.id} states no licence`));
  await plantStaging("a package over the cap (the cap given one byte less than the package)", async () => {}, new RegExp(`packages/${first.id} is [0-9,]+ bytes, over the cap of`), { cap: first.bytes - 1 });
  await plantStaging("a package not on the list", async (dir) => copyFolder(path.join(dir, first.id), path.join(dir, "unlisted-package")), /packages\/unlisted-package is not on the site's list of packages/);
  await plantStaging("a stray file in a package's folder", async (dir) => writeFile(path.join(dir, first.id, "notes.json"), "{}"), new RegExp(`packages/${first.id}/notes\\.json belongs to no package`));
  await plantStaging("a stray file beside the packages", async (dir) => writeFile(path.join(dir, "notes.json"), "{}"), /packages\/notes\.json belongs to no package on the site's list/);

  // ---------------------------------------------------------------- unlisted experiments (no browser)
  // A scratch folder of unlisted experiments beside the site, made by the owner's own tool (tools/unlisted_experiment.mjs),
  // each a copy of the first carried package's own files (the packager's play package, a packed fixture or run): the first
  // with its manifest marked private, the second as it was staged (public), and a third marked private that states no
  // licence (both validators say so: the contract asks every manifest for one); the page must play all three.
  unlistedRoot = path.join(plants, "unlisted");
  await mkdir(unlistedRoot, { recursive: true });
  const placed = async (made, { visibility = null, licence = true } = {}) => {
    await rm(made.folder, { recursive: true, force: true });
    await copyFolder(packageFolder(first.id), made.folder);
    const manifest = await manifestOf(made.folder);
    const changed = { ...manifest, ...(visibility ? { visibility } : {}) };
    if (!licence) delete changed.licence;
    await rewrite(path.join(made.folder, MANIFEST_FILE), JSON.stringify(changed));
    return made;
  };
  const unlistedA = await placed(await newUnlisted({ root: unlistedRoot }), { visibility: "private" });
  const unlistedB = await placed(await newUnlisted({ root: unlistedRoot }));
  const unlistedC = await placed(await newUnlisted({ root: unlistedRoot }), { visibility: "private", licence: false });
  const toolSays = [unlistedA, unlistedB, unlistedC].map(async (made) => checkUnlisted({ root: unlistedRoot, id: made.id }));
  for (let k = 0; k < toolSays.length; k++) toolSays[k] = await toolSays[k];
  check("unlisted: the owner's tool made three fresh version 4 UUIDs and their folders, and says the page would play each: the package marked private, the one marked public, and the one that states no licence", [unlistedA, unlistedB, unlistedC].every((made) => UUID_V4.test(made.id)) && new Set([unlistedA.id, unlistedB.id, unlistedC.id]).size === 3 && toolSays.every((said) => said.plays) && toolSays[0].visibility === "private" && toolSays[0].licence === first.licence && toolSays[1].visibility === "public" && toolSays[2].licence === null, JSON.stringify(toolSays.map((said) => ({ plays: said.plays, visibility: said.visibility, licence: said.licence }))));
  // The release's unlisted page: its head, as staged.
  const unlistedHtml = await readFile(path.join(RELEASE_DIR, UNLISTED_PAGE), "utf8");
  const unlistedHead = unlistedHtml.slice(0, unlistedHtml.indexOf("</head>"));
  const unlistedProfile = JSON.parse(/<script type="application\/json" id="cells-host">([\s\S]*?)<\/script>/.exec(unlistedHead)?.[1] || "null");
  /** Whether a page holds an analytics script or a word of one. */
  const holdsAnalytics = (html) => html.includes(PLAUSIBLE_SCRIPT) || html.includes("plausible.io") || html.includes("window.plausible");
  check(`unlisted: the release's ${UNLISTED_PAGE} has the release's folder as its base, a host profile of the kind unlisted that names no packages, \`${UNLISTED_ROBOTS}\` and \`no-referrer\` in its head, no canonical address or link preview, and no analytics script at all`, unlistedHead.includes(`<base href="/r/${ID}/">`) && unlistedHead.includes(`<meta name="robots" content="${UNLISTED_ROBOTS}">`) && unlistedHead.includes('<meta name="referrer" content="no-referrer">') && unlistedProfile?.kind === "unlisted" && unlistedProfile.release === ID && !("packages" in unlistedProfile) && !/rel="canonical"|og:/.test(unlistedHead) && !holdsAnalytics(unlistedHtml), JSON.stringify({ profile: unlistedProfile, analytics: holdsAnalytics(unlistedHtml) }));
  // The route, as the example server answers it: its page and its files with their headers; anything else as missing.
  const raw = (address) =>
    new Promise((resolve) => {
      const request = http.request({ host: "127.0.0.1", port: server.address().port, path: address, method: "GET", headers: { "accept-encoding": "identity" } }, (response) => {
        let body = "";
        response.on("data", (chunk) => (body += chunk));
        response.on("end", () => resolve({ status: response.statusCode, headers: response.headers, body }));
      });
      request.on("error", (error) => resolve({ status: 0, error: error.message }));
      request.end();
    });
  const missingAnswer = await raw(`/r/${ID}/no-such-file.json`);
  const answeredAsMissing = (answer) => answer.status === missingAnswer.status && answer.body === missingAnswer.body && answer.headers?.["content-type"] === missingAnswer.headers?.["content-type"];
  const pageAnswer = await raw(`/experiments/${unlistedA.id}/`), fileAnswer = await raw(`/experiments/${unlistedA.id}/package/${MANIFEST_FILE}`);
  check("unlisted: its address is answered with the release's unlisted page, with `noindex, nofollow`, `no-referrer`, a content policy that allows no analytics, and no caching beyond a check; its package's files with the same and `no-store`", pageAnswer.status === 200 && pageAnswer.body === unlistedHtml && pageAnswer.headers["x-robots-tag"] === UNLISTED_ROBOTS && pageAnswer.headers["referrer-policy"] === "no-referrer" && pageAnswer.headers["content-security-policy"] === sitePolicy({ unlisted: true }) && !/plausible/.test(pageAnswer.headers["content-security-policy"]) && pageAnswer.headers["cache-control"] === "no-cache" && fileAnswer.status === 200 && fileAnswer.headers["cache-control"] === "no-store" && fileAnswer.headers["x-robots-tag"] === UNLISTED_ROBOTS && fileAnswer.headers["referrer-policy"] === "no-referrer", JSON.stringify({ page: [pageAnswer.status, pageAnswer.headers?.["x-robots-tag"], pageAnswer.headers?.["referrer-policy"], pageAnswer.headers?.["cache-control"]], file: [fileAnswer.status, fileAnswer.headers?.["cache-control"]] }));
  const otherId = "0f0f0f0f-0f0f-4f0f-8f0f-0f0f0f0f0f0f";
  const notThere = {
    "a UUID in its form with no folder": `/experiments/${otherId}/`,
    "a malformed UUID": "/experiments/not-a-uuid/",
    "the UUID in capitals": `/experiments/${unlistedA.id.toUpperCase()}/`,
    "a UUID of another version": `/experiments/${unlistedA.id.slice(0, 14)}1${unlistedA.id.slice(15)}/`,
    "the address without its last slash": `/experiments/${unlistedA.id}`,
    "the prefix alone": "/experiments/",
    "the package folder's own address": `/experiments/${unlistedA.id}/package/`,
    "a folder of the package": `/experiments/${unlistedA.id}/package/runs/`,
    "a file of another unlisted experiment, reached from inside one": `/experiments/${unlistedA.id}/package/..%2F${unlistedB.id}%2F${MANIFEST_FILE}`,
    "a file above the package's folder, its slashes spelt out": `/experiments/${unlistedA.id}/package/..%2F${MANIFEST_FILE}`,
    "a file above the package's folder, by a backslash": `/experiments/${unlistedA.id}/package/..%5C..%5C${unlistedB.id}%5C${MANIFEST_FILE}`,
    "the pointer of unlisted pages by its own name": "/.unlisted.html",
  };
  const answers = {};
  for (const [label, address] of Object.entries(notThere)) answers[label] = await raw(address);
  const notMissing = Object.entries(answers).filter(([, answer]) => !answeredAsMissing(answer)).map(([label, answer]) => `${label}: ${answer.status}`);
  check(`unlisted: a wrong UUID, a malformed one, a folder's own address and any address above a package's folder are answered as any missing page (${Object.keys(notThere).length} addresses)`, !notMissing.length, notMissing.join("; "));
  // Nothing of the release names an unlisted experiment: no file of it, no root file, nor the list of its packages, nor
  // any object of the store it lists (its script, its scene, its files, its packages).
  const namesOf = async (folder) => {
    const named = [];
    const look = async (file, name) => {
      if (!/\.(?:html|json|txt|xml|js|css)$/.test(file)) return;
      const text = await readFile(file, "utf8");
      if ([unlistedA.id, unlistedB.id, unlistedC.id].some((id) => text.includes(id)) || /\/experiments\/[0-9a-f]{8}-/.test(text)) named.push(name);
    };
    const walk = async (at, prefix = "") => {
      for (const entry of await readdir(at, { withFileTypes: true })) {
        const name = prefix ? `${prefix}/${entry.name}` : entry.name;
        if (entry.isDirectory()) await walk(path.join(at, entry.name), name);
        else await look(path.join(at, entry.name), name);
      }
    };
    await walk(folder);
    // The release's store objects, in the store beside the release's folder (the site's own, or a planted copy's).
    const site = path.dirname(path.dirname(folder));
    for (const object of OBJECTS) {
      if (object.kind === "file") await look(inStore(site, object.address), object.address);
      else for (const file of object.files) await look(path.join(inStore(site, object.address), file.path), `${object.address}${file.path}`);
    }
    return named;
  };
  const named = await namesOf(RELEASE_DIR);
  check(`unlisted: nothing of the release names an unlisted experiment: not its packages' list, release.json, the sitemap, llms.txt, robots.txt, any page, nor any of its ${OBJECTS.length} objects of the store`, !named.length, named.slice(0, 4).join(", "));
  Object.assign(unlistedShared, { unlistedA, unlistedB, unlistedC, unlistedHtml, first, raw, notThere, answeredAsMissing, namesOf });
  packagesRecord.unlisted = { ids: "two, made by the owner's tool in a scratch folder", tool: toolSays, answers: Object.fromEntries(Object.entries(answers).map(([label, answer]) => [label, answer.status])) };
}

// ---------------------------------------------------------------- the browser
const release = await acquireBrowser({ wait: Number(process.env.WAIT_MINUTES || 30) * 60 * 1000 });
const record = { format: CHECK_FORMAT, site: path.basename(SITE_DIR), release: ID, release_sha256: sha256Of(await readFile(path.join(SITE_DIR, "r", ID, "release.json"))), viewer_tree: TREE, whole, why: reason, ended: false, pictures: savePictures, policy: sitePolicy(), said, store: storeRecord, visits: [], text: [], packages: packagesRecord };
// Every request the page made in the browser while the site was served as staged (no fault planted): the rows of where
// each file was asked for are held over all of them.
const browserRows = [];
const planting = () => serving !== SITE_DIR || rootPageOverride !== null || unlistedPageOverride !== null || unlistedNaive;
let failed = null, browser = null;
try {
  const hosts = [], outside = [], errors = [];
  // When the interception held each request, and what the event says of who asked (for the package rows' records): its
  // Referer, the frame, the resource type and the network's id.
  const paused = [];
  // The check's own calls that let a held request on (continued, fulfilled or failed), by the call's id: a call answered
  // with an error is for a request already gone (cancelled while held), which ends it on the record.
  const letOn = new Map(), networkSeen = new Set(), goneWhenLetOn = [];
  // Every address the tab's main frame had, in order, with when: each document the check opened, and what its address
  // became after a press (a page that writes its own address). A package row sets apart a late file only by these.
  const addresses = [];
  // The network's own id of each request it said it sent, by the request's address: for a held request the interception
  // gave no network id, so that the network's word that it ended can end it on the record.
  const sentBy = new Map(); // network id -> path
  // The page's list of its packages, and how a row drops it: { times, hold, at }, `times` requests of it (or of the file `at`)
  // failed as they come, each at once or, where `hold` is given, when it says; null on every other visit.
  const LIST_AT = `${PACKAGES_FOLDER}/index.json`;
  let dropping = null;
  const hear = (message) => {
    if (message.method === "Page.frameNavigated" && !message.params.frame?.parentId) addresses.push({ url: message.params.frame.url, at: Date.now() });
    if (message.method === "Page.navigatedWithinDocument") addresses.push({ url: message.params.url, at: Date.now() });
    if (message.method === "Network.requestWillBeSent" && /^https?:/.test(message.params.request?.url || "")) {
      const path = new URL(message.params.request.url).pathname;
      sentBy.set(message.params.requestId, path);
      for (const held of holding.values()) if (held.network === null && held.path === path && !held.sentId) { held.sentId = message.params.requestId; break; }
    }
    if (message.id !== undefined && letOn.has(message.id)) {
      const held = letOn.get(message.id);
      letOn.delete(message.id);
      if (message.error) {
        if (holding.has(held)) goneWhenLetOn.push(holding.get(held).path);
        holding.delete(held);
      } else if (holding.has(held)) holding.get(held).letOn = true;
      return;
    }
    if (message.method?.startsWith("Network.") && message.params?.requestId) networkSeen.add(message.params.requestId);
    // A request the interception let through that the browser says ended without the server: no longer held.
    if (message.method === "Network.loadingFailed" || message.method === "Network.loadingFinished") {
      for (const [id, held] of holding) if (held.network === message.params.requestId || held.sentId === message.params.requestId) holding.delete(id);
    }
    // The site's requests go through. Stub the known analytics script and refuse every other external request.
    if (message.method === "Fetch.requestPaused") {
      const { requestId, request } = message.params;
      const own = request.url.startsWith(`${origin}/`);
      const headers = request.headers || {}, referer = headers.Referer ?? headers.referer ?? null;
      if (/^https?:/.test(request.url)) paused.push({ path: new URL(request.url).pathname, at: Date.now(), referer, frame: message.params.frameId ?? null, type: message.params.resourceType ?? null, network: message.params.networkId ?? null });
      // Let through to the site's own server: held on the record until the server has it, the browser says it ended, or
      // the call that lets it on is answered with an error (it was gone).
      if (own && request.url !== PLAUSIBLE_SCRIPT) {
        const path = new URL(request.url).pathname;
        // Where the interception gives no network id, the network's own id of a request it said it sent to that address.
        const sentId = message.params.networkId ? null : [...sentBy].reverse().find(([id, sent]) => sent === path && ![...holding.values()].some((held) => held.sentId === id))?.[0] ?? null;
        holding.set(requestId, { path, network: message.params.networkId ?? null, sentId, letOn: false });
        // A row drops the page's list of its packages (`dropping`), as a connection lost before the server had the request.
        if (dropping?.times > 0 && path.endsWith(`/${dropping.at ?? LIST_AT}`)) {
          dropping.times -= 1;
          const drop = () => letOn.set(browser.tell("Fetch.failRequest", { requestId, errorReason: "ConnectionReset" }, message.sessionId), requestId);
          if (dropping.hold) dropping.hold(drop);
          else drop();
          return;
        }
      }
      if (/^https?:/.test(request.url)) hosts.push(new URL(request.url).host);
      if (!own && /^https?:/.test(request.url)) outside.push(request.url);
      if (request.url === PLAUSIBLE_SCRIPT && request.method === "GET") {
        letOn.set(browser.tell("Fetch.fulfillRequest", { requestId, responseCode: 200, responseHeaders: [{ name: "Content-Type", value: "text/javascript" }], body: "" }, message.sessionId), requestId);
        return;
      }
      const through = own || !/^https?:/.test(request.url);
      letOn.set(browser.tell(through ? "Fetch.continueRequest" : "Fetch.failRequest", through ? { requestId } : { requestId, errorReason: "BlockedByClient" }, message.sessionId), requestId);
      return;
    }
    if (message.method === "Runtime.exceptionThrown") errors.push(`exception: ${String(message.params.exceptionDetails?.exception?.description || message.params.exceptionDetails?.text).slice(0, 300)}`);
    if (message.method === "Runtime.consoleAPICalled" && message.params.type === "error") errors.push(`console: ${message.params.args.map((arg) => arg.value ?? arg.description ?? "").join(" ").slice(0, 300)}`);
    if (message.method === "Log.entryAdded" && message.params.entry.level === "error") errors.push(`${message.params.entry.source}: ${String(message.params.entry.text).slice(0, 300)}${message.params.entry.url ? ` (${message.params.entry.url})` : ""}`);
  };
  browser = await launchPage({ profile: release.profile, width: WIDTH, height: HEIGHT, within: 60000, hideScrollbars: true, patience: 8000, force: false, emulate: {}, onMessage: hear });
  const { page: tab, evaluate } = browser;
  for (const domain of ["Page", "Runtime", "Network", "Log"]) await tab(`${domain}.enable`);
  await tab("Network.setCacheDisabled", { cacheDisabled: true });
  await tab("Fetch.enable", { patterns: [{ urlPattern: "*" }] });
  const V = "document.querySelector('cells-viewer')";
  /** Open an address cold and wait until it has settled: its view ready, nothing fetching, and the page quiet. */
  const open = async (address) => {
    await tab("Page.navigate", { url: "about:blank" });
    await sleep(300);
    for (const list of [asked, hosts, outside, errors]) list.length = 0;
    const opened = Date.now();
    await tab("Page.navigate", { url: `${origin}${address}` });
    let ready = false;
    for (let tries = 0; tries < 480 && !ready; tries++) {
      await sleep(250);
      ready = await evaluate(`Boolean(${V}?.model && (${V}.current || !${V}.stage))`).catch(() => false);
    }
    await evaluate(`Promise.race([Promise.resolve(${V}?.current?.ready), new Promise((done) => setTimeout(done, 60000))]).then(() => true)`).catch(() => null);
    await evaluate("document.fonts.ready.then(() => true)").catch(() => null);
    let count = -1, since = Date.now();
    while (Date.now() - opened < 120000) {
      const busy = await evaluate(`Boolean(${V}?.current?.loading || ${V}?.current?.fetching?.size)`).catch(() => false);
      if (asked.length !== count || busy) {
        count = asked.length;
        since = Date.now();
      } else if (Date.now() - since >= QUIET_MS && Date.now() - opened >= LEAST_MS) break;
      await sleep(250);
    }
    if (!planting()) browserRows.push(...asked.map((row) => ({ ...row, visit: address })));
    return ready;
  };
  /** A real press at the middle of what `element` finds in the viewer's shadow root. */
  const press = async (selector) => {
    const box = await evaluate(`(() => { const r = ${V}.shadowRoot.querySelector(${JSON.stringify(selector)})?.getBoundingClientRect(); return r && r.width ? { x: r.left + r.width / 2, y: r.top + r.height / 2 } : null; })()`);
    if (!box) return false;
    for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) await tab("Input.dispatchMouseEvent", { type, x: box.x, y: box.y, button: type === "mouseMoved" ? "none" : "left", clickCount: type === "mouseMoved" ? 0 : 1 });
    return true;
  };

  // The first page of a fresh browser is not judged (its first context on the card is lost and made again).
  await open(`/r/${ID}/?lens=laws`);
  await sleep(6000);
  const pages = [["the root page", "/"], ["the release's page", `/r/${ID}/`]];
  const queries = whole ? ["", "?lens=machines&species=human", "?lens=experiments"] : [""];
  for (const [which, at] of everyRow ? pages : []) {
    for (const query of queries) {
      const address = `${at}${query}`;
      const ready = await open(address);
      const rows = asked.map((row) => ({ ...row }));
      const files = rows.filter((row) => row.path !== "/favicon.ico");
      const byHost = hosts.reduce((map, host) => ({ ...map, [host]: (map[host] || 0) + 1 }), {});
      const sum = (key) => files.reduce((total, row) => total + (row[key] ?? row.raw), 0);
      const totals = { requests: files.length, raw: sum("raw"), sent: sum("sent"), br: sum("br"), gz: sum("gz") };
      const state = await evaluate(`(() => { const v = ${V}; return { lens: v?.state?.lens || null, host: v?.host ? { release: v.host.release, links: v.host.links, problem: v.host.problem } : null, base: document.baseURI, fonts: [...document.fonts].filter((face) => face.status === "loaded").map((face) => face.family.replace(/"/g, "") + " " + face.weight) }; })()`).catch(() => ({}));
      const label = `${which}, ${query || "the opening view"}`;
      check(`${label}: the page opened`, ready, JSON.stringify({ lens: state.lens }));
      const unexpected = outside.filter((url) => at !== "/" || url !== PLAUSIBLE_SCRIPT);
      check(`${label}: only the live entry page may request the Plausible script`, !unexpected.length, unexpected.length ? unexpected.join(", ") : `${hosts.length} requests`);
      const missing = files.filter((row) => row.status !== 200);
      check(`${label}: no file is missing`, !missing.length, missing.slice(0, 4).map((row) => `${row.status} ${row.path}`).join(", "));
      check(`${label}: no console error and no exception`, !errors.length, errors.slice(0, 3).join(" | "));
      const fonts = state.fonts || [];
      const fontRows = files.filter((row) => row.path.startsWith(FONTS_AT));
      check(`${label}: the page's two fonts arrived from the site, from the fonts' folder in the store`, fonts.some((face) => face.startsWith("Inter ")) && fonts.some((face) => face.startsWith("Space Grotesk ")) && fontRows.length >= 2, `${fonts.join(", ")}; ${fontRows.length} files`);
      check(`${label}: the viewer read its host profile, and its base address is the release's folder`, state.host?.release === ID && !state.host?.problem && new URL(state.base || origin).pathname === `/r/${ID}/`, JSON.stringify({ host: state.host, base: state.base && new URL(state.base).pathname }));
      // A press on another tab: the address keeps its folder, its query, and takes the tab's name.
      const tabName = state.lens === "engine" ? "laws" : "engine";
      const pressed = await press(`.switch [data-lens="${tabName}"]`);
      let now = null;
      for (let tries = 0; tries < 80 && pressed; tries++) {
        now = await evaluate(`({ lens: ${V}.state.lens, path: location.pathname, search: location.search, hash: location.hash })`).catch(() => null);
        if (now?.lens === tabName && now.hash === `#${tabName}`) break;
        await sleep(250);
      }
      const search = new URLSearchParams(query);
      search.delete("lens");
      search.delete("select");
      check(`${label}: a press on ${tabName} keeps the address at ${at} and names the tab`, pressed && now?.lens === tabName && now.path === at && now.hash === `#${tabName}` && new URLSearchParams(now.search).toString() === search.toString(), JSON.stringify(now));
      if (rows.some((row) => row.path === "/favicon.ico")) note(`  the browser asked for /favicon.ico (${rows.find((row) => row.path === "/favicon.ico").status}); no page names it`);
      const copies = files.some((row) => row.br !== null || row.gz !== null);
      note(`  requests by host: ${JSON.stringify(byHost)}; first visit: ${totals.requests} files, raw ${kb(totals.raw)}, as sent ${kb(totals.sent)}; ${copies ? `with every copy brotli's ${kb(totals.br)}, gzip's ${kb(totals.gz)}` : "the release holds no compressed copies (--compress)"}`);
      for (const row of files) note(`    ${row.status} ${row.path}${row.query}  raw ${row.raw}, sent ${row.sent}${row.encoding ? ` (${row.encoding})` : ""}`);
      record.visits.push({ page: which, address, ready, hosts: byHost, outside, errors: errors.slice(0, 20), totals, files: files.map((row) => [row.path, row.status, row.raw, row.sent, row.encoding]), fonts, host: state.host, press: { tab: tabName, address: now } });
    }
  }
  // Old shared links could carry both routes. Refreshing and moving the same element must keep the chosen tab.
  if (whole) {
  await open("/?lens=machines&species=human#engine");
  check("the fragment wins on a conflicting shared link", await evaluate(`${V}.state.lens === "engine"`));
  await tab("Page.reload");
  let restored = false;
  for (let tries = 0; tries < 80 && !restored; tries++) {
    await sleep(250);
    restored = await evaluate(`Boolean(${V}?.model && ${V}.state.lens === "engine" && performance.getEntriesByType("navigation")[0]?.type === "reload")`).catch(() => false);
  }
  check("a refresh restores the same tab", restored);
  const remounted = await evaluate(`(async () => {
    const viewer = ${V}, parent = viewer.parentNode, next = viewer.nextSibling;
    const root = viewer.shadowRoot, stage = viewer.stage;
    const ready = new Promise((done) => viewer.addEventListener("cells-ready", () => done(true), { once: true }));
    viewer.remove();
    const detached = !viewer.model && !viewer.stage;
    parent.insertBefore(viewer, next);
    const mounted = await Promise.race([ready, new Promise((done) => setTimeout(() => done(false), 5000))]);
    return mounted && detached && viewer.shadowRoot === root && (!stage || viewer.stage !== stage) &&
      viewer.shadowRoot.querySelectorAll(".frame").length === 1 && viewer.state.lens === "engine";
  })()`);
  check("the same viewer can be removed and mounted again", remounted);
  const part = await evaluate(`${V}.model.inLens("engine")[0].id`);
  await open(`/?select=${encodeURIComponent(part)}`);
  check("a link that names only a part keeps its selection when its tab opens", await evaluate(`${V}.state.lens === "engine" && ${V}.state.selected === new URL(location.href).searchParams.get("select") && ${V}.state.selected === ${JSON.stringify(part)}`));
  }
  // ---------------------------------------------------------------- the cover while the page loads
  const pictures = path.join(OUT, "pictures");
  if (savePictures) await mkdir(pictures, { recursive: true });
  const picture = async (name) => {
    if (!savePictures) return;
    const shot = await tab("Page.captureScreenshot", { format: "png" }).catch(() => null);
    if (shot?.data) await writeFile(path.join(pictures, `${name}.png`), Buffer.from(shot.data, "base64"));
  };
  const colours = pageColours(await readFile(path.join(SITE_DIR, "r", ID, "index.html"), "utf8"));
  const rgb = (hex) => `rgb(${[1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16)).join(", ")})`;
  const fast = { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 };
  const slow = (bytesPerSecond) => ({ offline: false, latency: 150, downloadThroughput: bytesPerSecond, uploadThroughput: bytesPerSecond });
  const setSize = (width, height, mobile = false) => tab("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile });
  const setMedia = (dark, still = false) => tab("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: dark ? "dark" : "light" }, { name: "prefers-reduced-motion", value: still ? "reduce" : "no-preference" }] });
  // What the window shows, read in one go with the page's own clock: the cover, its ring, the text, what stands under the
  // window's middle and under the text's first link, and whether the page has drawn (it puts the cover away as it draws).
  // The same reading serves a look taken from here (look) and one the page takes itself at a time of its own clock
  // (lookedAt, below).
  const LOOK = `(() => {
      const cover = document.getElementById("cells-cover"), text = document.getElementById("cells-text"), ring = cover?.querySelector(".cells-ring");
      const seen = (element) => { if (!element) return false; const style = getComputedStyle(element), r = element.getBoundingClientRect(); return style.display !== "none" && style.visibility === "visible" && r.width > 0 && r.height > 0; };
      const box = (element) => { const r = element?.getBoundingClientRect(); return r ? { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2), width: Math.round(r.width), height: Math.round(r.height) } : null; };
      const middle = document.elementFromPoint(innerWidth / 2, innerHeight / 2), link = text?.querySelector("a"), at = box(link);
      const under = at ? document.elementFromPoint(at.x, at.y) : null;
      const status = cover?.getAttribute("role") === "status" ? document.getElementById(cover.getAttribute("aria-labelledby") || "")?.textContent || null : null;
      return {
        here: location.origin === ${JSON.stringify(origin)}, t: Math.round(performance.now()), state: document.readyState, defined: Boolean(customElements.get("cells-viewer")), drawn: Boolean(cover?.hasAttribute("hidden") || text?.hasAttribute("hidden")),
        window: { width: innerWidth, height: innerHeight },
        cover: { seen: seen(cover), background: cover ? getComputedStyle(cover).backgroundColor : null, body: getComputedStyle(document.body).backgroundColor, status },
        ring: ring ? { ...box(ring), width: ring.offsetWidth, height: ring.offsetHeight, seen: seen(ring), colour: getComputedStyle(ring).borderTopColor, animation: getComputedStyle(ring).animationName } : null,
        waited: Math.round(document.getAnimations().find((item) => item.animationName === "cells-site-gone")?.startTime ?? -1),
        text: { seen: seen(text), visibility: text ? getComputedStyle(text).visibility : null, colour: text ? getComputedStyle(text).color : null },
        middle: middle ? (cover?.contains(middle) ? "cover" : text?.contains(middle) ? "text" : middle.tagName.toLowerCase()) : null,
        link: under ? (link === under || link?.contains(under) ? "the text's link" : cover?.contains(under) ? "cover" : under.tagName.toLowerCase()) : null,
      };
    })()`;
  const look = () => evaluate(LOOK);
  /**
   * Looks the page takes itself, each at a time of its own clock, as it loads: a script given to the browser for every
   * new document of the site (Page.addScriptToEvaluateOnNewDocument), which sets the page's own timers and, as each
   * fires, reads the window as `look` does into window.__cellsLooks[name]. Each mark is [name, ms] (ms on the page's
   * clock) or [name, ms, "cover"] (ms after the cover's animation began, on the page's clock). So a look is taken when the
   * page's clock says, however slow the way from here to the page is under load; its `t` says when it was taken, and
   * the rows hold it to their windows as before. Returns the script's identifier, to take it away again.
   */
  const lookedAt = async (marks, plant = "") =>
    (await tab("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        if (location.origin !== ${JSON.stringify(origin)}) return;
        ${plant}
        const looks = (window.__cellsLooks = {});
        const take = (name) => { try { looks[name] = ${LOOK}; } catch (error) { looks[name] = { error: String(error) }; } };
        const after = (name, ms) => { const wait = ms - performance.now(); if (wait > 0) setTimeout(() => after(name, ms), wait); else take(name); };
        const onCover = (name, ms) => { const began = document.getAnimations?.().find((item) => item.animationName === "cells-site-gone")?.startTime; if (began === undefined || began === null || began < 0) setTimeout(() => onCover(name, ms), 25); else after(name, began + ms); };
        // The first look, on the page's own frames and not on a count of milliseconds: the first frame after the cover
        // stands whole (its element, and the words of its status). It says how it ended (by), when the cover's element
        // stood (coverAt), when it was whole (wholeAt), when the page first painted (paint), and, where that paint came
        // before the cover was whole, what stood on the page then (before: whether a word of the text was seen, whether
        // the page had drawn, the body's background, whether the cover was seen). A page's text arrives in pieces, and
        // where a piece ends is not the page's to say: on 15 December 2026 one build's first piece ended after the cover's
        // element and before its status's words, and on 16 December another's ended before the cover's element, so that
        // the browser painted the page's own background, the text hidden, a few milliseconds before the cover stood. The
        // rows hold what a visitor must never see (a word of the text, or the page, before the cover; a background that
        // is not the page's own) and that the cover is whole as soon as its lines are read, not which piece they came in.
        // A cover that stood and was taken away before it was whole ends the look as gone; one not whole by 0.9 s of the
        // page's clock ends it as late, on what stands then.
        const onFirst = (name) => {
          let done = false, coverAt = null, wholeAt = null, before = null;
          const paintAt = () => performance.getEntriesByType("paint").find((entry) => entry.name === "first-paint")?.startTime ?? null;
          const finish = (by) => {
            if (done) return;
            done = true;
            take(name);
            const paint = paintAt();
            if (looks[name] && !looks[name].error) Object.assign(looks[name], { by, coverAt: coverAt === null ? null : Math.round(coverAt), wholeAt: wholeAt === null ? null : Math.round(wholeAt), paint: paint === null ? null : Math.round(paint), before });
          };
          const standing = () => { const cover = document.getElementById("cells-cover"); return Boolean(cover && !cover.hidden); };
          const whole = () => { const cover = document.getElementById("cells-cover"); return Boolean(cover && !cover.hidden && document.getElementById(cover.getAttribute("aria-labelledby") || "")?.textContent); };
          const watch = new MutationObserver(() => {
            if (coverAt === null) { if (standing()) coverAt = performance.now(); }
            else if (!standing()) { watch.disconnect(); return void finish("gone"); }
            if (coverAt !== null && wholeAt === null && whole()) { wholeAt = performance.now(); watch.disconnect(); requestAnimationFrame(() => finish("cover")); }
          });
          watch.observe(document, { childList: true, subtree: true, attributes: true, characterData: true });
          const atPaint = () => {
            if (before !== null || done || whole()) return;
            let seen;
            try { seen = ${LOOK}; } catch (error) { seen = { error: String(error) }; }
            before = seen.error ? { error: seen.error } : { t: seen.t, text: seen.text?.seen ?? null, drawn: seen.drawn, body: seen.cover?.body ?? null, cover: seen.cover?.seen ?? null, middle: seen.middle };
          };
          try { new PerformanceObserver((list) => { if (list.getEntries().some((entry) => entry.name === "first-paint")) atPaint(); }).observe({ type: "paint", buffered: true }); } catch {}
          setTimeout(() => finish("late"), Math.max(0, 900 - performance.now()));
        };
        for (const [name, ms, from] of ${JSON.stringify(marks)}) (from === "first" ? onFirst : from === "cover" ? onCover : after)(name, ms);
      })();`,
    })).identifier;
  /** The look the page took itself under `name`, once it has (or null after `until` ms). */
  const lookTaken = async (name, until = 8000) => {
    const start = Date.now();
    while (Date.now() - start < until) {
      const seen = await evaluate(`window.__cellsLooks?.[${JSON.stringify(name)}] ?? null`).catch(() => null);
      if (seen) return seen;
      await sleep(40);
    }
    return null;
  };
  /** A real Tab press from the top of the document: where the keyboard lands (in the text or not). */
  const tabbed = async () => {
    await evaluate("(document.activeElement?.blur?.(), true)");
    for (const type of ["rawKeyDown", "keyUp"]) await tab("Input.dispatchKeyEvent", { type, key: "Tab", code: "Tab", windowsVirtualKeyCode: 9, nativeVirtualKeyCode: 9 });
    await sleep(80);
    return evaluate(`(() => { const a = document.activeElement; return { tag: a?.tagName.toLowerCase() || null, inText: Boolean(document.getElementById("cells-text")?.contains(a)), href: a?.getAttribute?.("href") || null }; })()`);
  };
  /** Open an address on a slow line, without waiting: the navigation is under way when it returns. */
  const startSlow = async (address, conditions) => {
    await tab("Network.emulateNetworkConditions", fast);
    await tab("Page.navigate", { url: "about:blank" });
    await sleep(300);
    for (const list of [asked, hosts, outside, errors]) list.length = 0;
    await tab("Network.emulateNetworkConditions", conditions);
    tab("Page.navigate", { url: `${origin}${address}` }).catch(() => null);
  };
  /** After the line is fast again: the page drawn, its view ready. */
  const drawnAfter = async () => {
    await tab("Network.emulateNetworkConditions", fast);
    let ready = false;
    for (let tries = 0; tries < 480 && !ready; tries++) {
      await sleep(250);
      ready = await evaluate(`Boolean(${V}?.model && (${V}.current || !${V}.stage) && document.getElementById("cells-cover")?.hasAttribute("hidden"))`).catch(() => false);
    }
    await evaluate(`Promise.race([Promise.resolve(${V}?.current?.ready), new Promise((done) => setTimeout(done, 30000))]).then(() => true)`).catch(() => null);
    await sleep(1500);
    return ready;
  };
  const coverRows = whole || ROWS !== null;
  const coverRuns = !coverRows ? [] : [
    ["the root page", "/", "root", "wide", false, false],
    ["the root page", "/", "root", "wide", true, false],
    ["the root page", "/", "root", "phone", false, false],
    ["the root page", "/", "root", "phone", true, false],
    ["the release's page", `/r/${ID}/`, "release", "wide", false, false],
    ["the release's page", `/r/${ID}/`, "release", "wide", true, true],
  ];
  record.cover = [];
  const middle = (seen) => seen?.ring && Math.abs(seen.ring.x - seen.window.width / 2) <= 2 && Math.abs(seen.ring.y - seen.window.height / 2) <= 2 && seen.ring.width >= 96 && seen.ring.width <= 160 && Math.abs(seen.ring.width - Math.min(160, Math.max(96, 0.16 * Math.min(seen.window.width, seen.window.height)))) <= 2 && seen.ring.width === seen.ring.height;
  const covers = (seen) => seen && !seen.drawn && seen.cover.seen && seen.ring?.seen && middle(seen) && !seen.text.seen && seen.text.visibility === "hidden" && seen.middle === "cover" && seen.cover.status;
  // The windows the two looks are held to, on the page's own clock.
  // The first look: taken on the first frame the cover stands in, with no paint of the page before it (a bare page or the
  // text painted first would be one); the second, held to its window on the page's own clock.
  // The first look is the cover's, taken as it stood whole; and a first paint that came before it showed no word of the
  // text and no picture, on a background that is the page's own (`bg`: the theme's, as the browser gives a colour).
  const coverFirst = (seen) => Boolean(seen) && seen.by === "cover" && seen.coverAt !== null;
  const cleanBefore = (seen, bg) => Boolean(seen) && (!seen.before || (!seen.before.error && seen.before.text === false && seen.before.drawn === false && seen.before.body === bg));
  const inSecond = (seen) => seen && seen.t >= 900 && seen.t <= 1600;
  /**
   * One load of a page on the slow line, the page taking its own two looks (on the first frame the cover stands in, or its
   * first paint if that comes first; and at 1 s of its clock), a Tab press
   * once the second is taken, and the page then drawn on a fast line. `plant` is a fault planted in the page (a script
   * run first in each document of the site), for the row that shows the rule still catches one.
   */
  const coverRun = async (at, names, plant = "") => {
    const script = await lookedAt([["first", 0, "first"], ["1s", 1000]], plant);
    await startSlow(at, slow(128 * 1024));
    const looks = [];
    for (const name of ["first", "1s"]) {
      const seen = await lookTaken(name);
      const keys = name === "1s" ? await tabbed() : null;
      if (names) await picture(`cover-${names}-${name}`);
      looks.push({ name, seen, keys });
    }
    await tab("Page.removeScriptToEvaluateOnNewDocument", { identifier: script });
    return looks;
  };
  for (const [which, at, short, size, dark, still] of coverRuns) {
    const theme = dark ? "dark" : "light", own = colours[theme];
    const label = `${which}, ${size === "phone" ? "a phone of 360 px" : `${WIDTH} by ${HEIGHT}`}, ${theme}${still ? ", less motion asked for" : ""}`;
    if (size === "phone") await setSize(360, 780, true);
    await setMedia(dark, still);
    let looks = await coverRun(at, `${short}-${size}-${theme}`);
    // A look the page took late (its own timer held up past the row's window, the machine under load) is taken again
    // once, the page loaded anew; the rows are held to the second load's looks, by the same rule.
    const late = !inSecond(looks[1].seen);
    const firstLoad = late ? looks : null;
    if (late) {
      note(`  ${label}: a look came late on the page's own clock (${looks.map((item) => `${item.name} at ${item.seen?.t ?? "none"} ms`).join(", ")}): loaded again, and judged by the second load`);
      await drawnAfter();
      looks = await coverRun(at, `${short}-${size}-${theme}-again`);
    }
    const [first, second] = looks.map((item) => item.seen);
    check(`${label}: before the page has drawn, the cover stands with its ring in the window's middle and a status as soon as its lines are read, no word of the text is seen, and nothing is painted before it but the page's own background`, covers(first) && coverFirst(first) && cleanBefore(first, rgb(own.bg)), JSON.stringify(first));
    check(`${label}: at about one second, still before the page has drawn, the same, and a Tab press reaches nothing of the text`, covers(second) && inSecond(second) && !looks[1].keys?.inText, JSON.stringify({ ...second, keys: looks[1].keys }));
    check(`${label}: from the first paint, the page's own ${theme} background and accent (not the light ones)`, first?.cover.background === rgb(own.bg) && first.cover.body === rgb(own.bg) && first.ring?.colour === rgb(own.accent) && (!first.before || first.before.body === rgb(own.bg)), JSON.stringify({ background: first?.cover.background, body: first?.cover.body, before: first?.before?.body ?? null, ring: first?.ring?.colour, own }));
    if (still) check(`${label}: the ring does not turn (a slow fade)`, first?.ring?.animation === "cells-site-fade" && second?.ring?.animation === "cells-site-fade", JSON.stringify(first?.ring));
    const ready = await drawnAfter();
    const after = await look().catch((error) => ({ error: error.message }));
    await picture(`cover-${short}-${size}-${theme}-drawn`);
    check(`${label}: once the page has drawn, the cover and the text are both put away`, ready && after?.drawn && !after.cover.seen && !after.text.seen && after.middle !== "cover" && after.middle !== "text", JSON.stringify(after));
    record.cover.push({ page: which, size, theme, still, looks, ...(firstLoad ? { late_first_load: firstLoad } : {}), after });
    if (size === "phone") await setSize(WIDTH, HEIGHT);
  }
  // Planted: the cover taken away as soon as it stands, in the root page's first document: the looks the page takes
  // itself find no cover, and the rule above fails them, in either window.
  if (coverRows) {
    await setMedia(false);
    const plant = `new MutationObserver(() => { const c = document.getElementById("cells-cover"); if (c && !c.hidden) c.hidden = true; }).observe(document, { childList: true, subtree: true });`;
    const looks = await coverRun("/", null, plant);
    const [first, second] = looks.map((item) => item.seen);
    check("planted, caught by the same rule: the cover taken away as it stands, its looks at the page's first paint and at 1 s of its clock fail it", Boolean(first && second) && !covers(first) && !covers(second), JSON.stringify({ first, second }));
    await drawnAfter();
    record.cover.push({ page: "the root page, the cover taken away (planted)", looks });
  }
  // Never a spinner for ever: on a line too slow for the page to draw in COVER_WAIT seconds, the cover lets the words
  // through at that time, by the sheet alone; then the line is fast again, the page draws, and both are put away.
  if (coverRows) {
    const label = `the root page, on a line too slow to draw in ${COVER_WAIT} s`;
    await setMedia(false);
    // The wait is counted from the cover's first style (its animation's start, on the page's clock): the page takes its
    // own looks 1.5 s before the wait ends and 0.5 s after. One the page took late (past the wait's end, for the look
    // before it) is taken again once, the page loaded anew, and the rows are held to the second load.
    const slowRun = async () => {
      const script = await lookedAt([["before", COVER_WAIT * 1000 - 1500, "cover"], ["through", COVER_WAIT * 1000 + 500, "cover"]]);
      await startSlow("/", slow(12 * 1024));
      const before = await lookTaken("before", (COVER_WAIT + 30) * 1000);
      const through = await lookTaken("through", 15000);
      const keys = await tabbed();
      await tab("Page.removeScriptToEvaluateOnNewDocument", { identifier: script });
      return { before, through, keys };
    };
    let { before, through, keys } = await slowRun();
    if (before && before.waited >= 0 && before.t >= before.waited + COVER_WAIT * 1000) {
      note(`  ${label}: the look before the wait's end came late on the page's own clock (${before.t - before.waited} ms after the cover began): loaded again, and judged by the second load`);
      await drawnAfter();
      ({ before, through, keys } = await slowRun());
    }
    await picture(`cover-root-wide-light-${COVER_WAIT}s`);
    // The page's script has not run (its element, which it defines as it runs, not yet defined) and the page has not
    // ended loading: the line holds it back. (The page is a shell, its script a file of the store: its HTML is read at
    // once and the document is "interactive" while the script comes; on the whole page of before, "loading" said this.)
    const waiting = (seen) => !seen.defined && seen.state !== "complete";
    check(`${label}: just before, the cover still stands, the page's script has not yet run and the page has not drawn`, before && !before.drawn && waiting(before) && before.cover.seen && !before.text.seen && before.waited >= 0 && before.t < before.waited + COVER_WAIT * 1000, JSON.stringify(before));
    check(`${label}: after, the page's script still not run and not drawn, the cover is gone and the About words stand, their first link under its own place and the keyboard reaching it`, through && !through.drawn && waiting(through) && !through.cover.seen && through.text.seen && through.link === "the text's link" && keys.inText && keys.tag === "a", JSON.stringify({ ...through, keys }));
    const ready = await drawnAfter();
    const after = await look().catch((error) => ({ error: error.message }));
    check(`${label}: when the page then draws, the text and the cover are both put away`, ready && after?.drawn && !after.cover.seen && !after.text.seen, JSON.stringify(after));
    record.cover.push({ page: "the root page", wait: COVER_WAIT, before, through, keys, after });
  }
  await tab("Network.emulateNetworkConditions", fast);
  await setMedia(false);

  // The text a reader with no script gets: whole, as HTML, with nothing fetched from another host; and with script, put away once the page has drawn.
  for (const [which, at] of whole ? pages : []) {
    await tab("Emulation.setScriptExecutionDisabled", { value: true });
    await tab("Page.navigate", { url: "about:blank" });
    await sleep(300);
    for (const list of [asked, hosts, outside, errors]) list.length = 0;
    await tab("Page.navigate", { url: `${origin}${at}` });
    await sleep(2500);
    const text = await evaluate(`(() => { const t = document.getElementById("cells-text"); if (!t) return null; const r = t.getBoundingClientRect(), style = getComputedStyle(t); const links = [...t.querySelectorAll("a")]; return { shown: style.display !== "none" && style.visibility !== "hidden" && r.width > 0 && r.height > 0, heading: t.querySelector("h1")?.textContent || null, paragraphs: t.querySelectorAll("p").length, words: t.textContent.length, source: links.filter((a) => a.textContent.trim() === "Source code").map((a) => ({ href: a.href, target: a.target, rel: a.rel })), licence: links.filter((a) => /licen[cs]e/i.test(a.textContent + a.href)).length, credit: t.textContent.includes(${JSON.stringify(CREDIT?.text || "")}), views: links.filter((a) => /[?]lens=/.test(a.getAttribute("href"))).map((a) => a.textContent), scrolls: t.scrollHeight > t.clientHeight ? getComputedStyle(t).overflowY : "fits" }; })()`).catch((error) => ({ error: error.message }));
    check(`${which}, with script switched off: the About words stand as HTML, a heading, the paragraphs, the credit, the source code in a new tab and no licence link, each view a link`, text?.shown && text.heading === "Cells" && text.paragraphs >= 5 && text.credit && text.licence === 0 && text.source.length === 1 && text.source[0].target === "_blank" && text.source[0].rel === "noopener noreferrer" && text.views.length === 6 && ["auto", "scroll", "fits"].includes(text.scrolls), JSON.stringify(text));
    check(`${which}, with script switched off: no request to any host but the site's own`, !outside.length, outside.slice(0, 3).join(", ") || `${hosts.length} requests`);
    const bare = await evaluate(`(() => { const c = document.getElementById("cells-cover"); return { present: Boolean(c), shown: c ? getComputedStyle(c).display !== "none" : null }; })()`).catch((error) => ({ error: error.message }));
    check(`${which}, with script switched off: no cover stands, and no spinner`, bare.present && bare.shown === false, JSON.stringify(bare));
    if (at === "/") {
      for (const [size, dark] of [["wide", false], ["wide", true], ["phone", false], ["phone", true]]) {
        if (size === "phone") await setSize(360, 780, true);
        await setMedia(dark);
        await tab("Page.reload", {});
        await sleep(2500);
        const shown = await look().catch(() => null);
        if (dark) check(`${which}, with script switched off, dark${size === "phone" ? ", a phone of 360 px" : ""}: the words in the page's own dark colours`, shown?.text.seen && shown.cover.body === rgb(colours.dark.bg) && shown.text.colour === rgb(colours.dark.fg), JSON.stringify(shown?.text));
        await picture(`noscript-root-${size}-${dark ? "dark" : "light"}`);
        if (size === "phone") await setSize(WIDTH, HEIGHT);
      }
      await setMedia(false);
    }
    await tab("Emulation.setScriptExecutionDisabled", { value: false });
    const ready = await open(at);
    const away = await evaluate(`(() => { const t = document.getElementById("cells-text"); return { present: Boolean(t), hidden: t ? getComputedStyle(t).display === "none" : null, drawn: Boolean(document.querySelector("cells-viewer")?.model) }; })()`).catch((error) => ({ error: error.message }));
    check(`${which}, with script: the page put the text away once it had drawn`, ready && away.present && away.hidden && away.drawn, JSON.stringify(away));
    record.text.push({ page: which, address: at, without_script: text, with_script: away });
  }
  // ---------------------------------------------------------------- the page's data file, not arrived
  // The page's data file, its scene, that did not arrive: the page asks again by itself; dropped at every try, it says so
  // and offers “Try again”, which opens it. An ordinary opening asks for it once.
  if (whole || ROWS === "scene") {
    const asksFrom = (from) => paused.slice(from).filter((row) => row.path.endsWith("/scene.json")).length;
    // The asks of the page's own, over the browser's (the head's preload is the first, handed to the page as it ended).
    const tried = () => evaluate(`[...${V}.sceneWaits.asked.values()].join()`).catch(() => null);
    const said = () => evaluate(`(() => { const box = ${V}?.fallback, again = box?.querySelector(".fallback-again"); return { open: Boolean(${V}?.model && ${V}.current), words: box && !box.hidden ? box.firstElementChild?.textContent ?? box.textContent : "", again: Boolean(again && !again.hidden) }; })()`).catch(() => null);
    try {
      let from = paused.length;
      await open("/");
      const plain = asksFrom(from);
      from = paused.length;
      dropping = { times: 1, at: "scene.json" };
      const ready = await open("/"), once = await said(), twice = await tried();
      check("the page's data file dropped once by the browser: the page opens all the same, the file asked for again by itself, and says nothing of it once it is open; an ordinary opening asks for it once", plain === 1 && ready && once?.open && once.words === "" && !once.again && asksFrom(from) === 2 && twice === "2", JSON.stringify({ plain, tried: twice, asks: asksFrom(from), ...once }));
      from = paused.length;
      dropping = { times: 5, at: "scene.json" };
      const visit = open("/");
      let held = null;
      for (let k = 0; k < 100 && !held?.again; k++) {
        await sleep(250);
        held = await said();
      }
      await picture("scene-dropped");
      // The site's cover, which stands until the page has drawn, does not lie over the words and the button.
      const over = await evaluate(`(() => { const r = ${V}.fallback.querySelector(".fallback-again").getBoundingClientRect(); return document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)?.tagName ?? null; })()`).catch(() => null);
      dropping = null;
      const tries = asksFrom(from), pressed = await press(".fallback-again"), opened = await visit, after = await said();
      check("the page's data file dropped at every try: the page says that it did not arrive, with no cover over it, and “Try again” opens it", over === "CELLS-VIEWER" && held?.again && !held.open && held.words === "The map's data did not arrive." && pressed && opened && after?.open && after.words === "" && asksFrom(from) === tries + 1, JSON.stringify({ held, over, tries, pressed, after, asks: asksFrom(from) }));
    } finally {
      dropping = null;
    }
  }
  // ---------------------------------------------------------------- the play packages, in the browser
  if (carried.length && whole) {
    const LENS = `${V}.current`;
    const listed = carried.filter((pack) => pack.listed !== false).map((pack) => pack.id).sort(), notListed = carried.filter((pack) => pack.listed === false).map((pack) => pack.id);
    const sumOf = (rows, key) => rows.reduce((total, row) => total + (row[key] ?? 0), 0);
    const costOf = (rows) => ({ requests: rows.length, raw: sumOf(rows, "raw"), sent: sumOf(rows, "sent") });
    /** The view of the package an address opens, read in one go: its id, built, failed (its words), each run's check. */
    const packageState = () =>
      evaluate(`(() => { const v = ${V}, lens = v?.current; if (!lens || lens.id !== "spatial") return { lens: lens?.id ?? null, chosen: v?.state?.package?.id ?? null }; return { lens: "spatial", chosen: v.state.package?.id ?? null, built: Boolean(lens.built), failed: lens.failed ? String(lens.failed.words ?? lens.failed) : null, problems: (lens.failed?.problems ?? []).map((item) => item.says ?? item.code ?? String(item)).slice(0, 4), checks: (lens.arms ?? []).map((arm) => arm.run.check?.state ?? null), time: lens.player?.time ?? null, local: v.localPage(), base: v.packagesBase() }; })()`).catch(() => null);
    /** Open a package's address cold: the requests to its first picture, then to the end of every run's check (or its refusal). */
    const openPackage = async (address, { until = 180000, cold = true } = {}) => {
      await tab("Page.navigate", { url: "about:blank" });
      await sleep(300);
      // Cold: nothing of the site kept in the browser's Cache Storage (a public page keeps a package's data files there),
      // so that the visit fetches what a first visit fetches. A second visit in the same browser is asked with cold false.
      if (cold) await tab("Storage.clearDataForOrigin", { origin, storageTypes: "cache_storage" });
      // Every request the interception holds answered by the server or failed, on the record (a read-ahead of the page left
      // reaches the server before the list is cleared, never after); then the list cleared, then the page opened.
      const drainedFrom = Date.now();
      while (holding.size && Date.now() - drainedFrom < 120000) await new Promise((done) => setTimeout(done, 25));
      if (holding.size) note(`  ${address}: ${holding.size} request(s) still held after two minutes, the list cleared all the same: ${JSON.stringify([...holding.values()].slice(0, 3).map((held) => ({ path: held.path, letOn: held.letOn, network: held.network ?? held.sentId ?? null, networkEvent: Boolean((held.network ?? held.sentId) && networkSeen.has(held.network ?? held.sentId)), sentEvent: [...sentBy.values()].includes(held.path) })))}`);
      if (goneWhenLetOn.length) note(`  ${address}: ${goneWhenLetOn.length} request(s) held and gone when let on (the call answered with an error), ended on the record: ${goneWhenLetOn.splice(0).slice(0, 3).join(", ")}`);
      for (const list of [asked, hosts, outside, errors]) list.length = 0;
      const startedAt = Date.now();
      const { frameId } = await tab("Page.navigate", { url: `${origin}${address}` });
      note(`  the page under test: frame ${frameId}, ${origin}${address}`);
      let first = null, state = null;
      const opened = Date.now();
      while (Date.now() - opened < until) {
        state = await packageState();
        if (state?.lens === "spatial" && state.built && !first) first = asked.filter((row) => row.path !== "/favicon.ico").map((row) => ({ ...row }));
        if (state?.failed) break;
        if (state?.built && state.checks.length && state.checks.every((item) => item === "sound" || item === "refused")) break;
        if (state && state.lens !== "spatial" && Date.now() - opened > 30000) break;
        await sleep(250);
      }
      // Then quiet: nothing more asked for a while.
      let count = -1, since = Date.now();
      while (Date.now() - opened < until + 30000) {
        if (asked.length !== count) {
          count = asked.length;
          since = Date.now();
        } else if (Date.now() - since >= QUIET_MS) break;
        await sleep(250);
      }
      if (!planting()) browserRows.push(...asked.map((row) => ({ ...row, visit: address })));
      return { state: await packageState(), first, end: asked.filter((row) => row.path !== "/favicon.ico").map((row) => ({ ...row })), startedAt, frameId };
    };

    // The landing at both pages: exactly the carried packages, and nothing to open besides.
    for (const [which, at] of pages) {
      await open(`${at}?lens=experiments`);
      let landing = null;
      for (let tries = 0; tries < 120; tries++) {
        landing = await evaluate(`(() => { const v = ${V}, root = v.shadowRoot; return { staged: [...root.querySelectorAll(".landing-staged-open")].map((item) => item.dataset.package).sort(), says: [...root.querySelectorAll(".landing-staged-open")].map((item) => item.textContent), local: Boolean(root.querySelector(".landing-local")), folder: Boolean(root.querySelector(".landing-local-folder")), input: Boolean(root.querySelector('input[type="file"]')), words: root.querySelector(".landing")?.textContent ?? "", isLocal: v.localPage(), base: v.packagesBase(), lens: v.state.lens }; })()`).catch(() => null);
        if (landing?.staged?.length) break;
        await sleep(250);
      }
      const examples = carried.filter((pack) => pack.example);
      check(`${which}, the Experiments landing: it lists exactly the packages the release carries and lists${notListed.length ? ` (not ${notListed.join(", ")}, carried and not listed)` : ""}, each by its title and its example's words where its manifest says so`, JSON.stringify(landing?.staged) === JSON.stringify(listed) && !notListed.some((id) => landing.staged.includes(id)) && carried.filter((pack) => pack.listed !== false).every((pack) => landing.says.some((said) => said.startsWith(pack.title))) && examples.filter((pack) => pack.listed !== false).every((pack) => landing.says.some((said) => said.includes(pack.example))), JSON.stringify({ staged: landing?.staged, says: landing?.says }));
      check(`${which}, the Experiments landing: no open action (no folder of this machine, no file input, no words of this machine), and the page says it is no local page`, landing && !landing.local && !landing.folder && !landing.input && !/this machine|Open a folder/i.test(landing.words) && landing.isLocal === false && landing.base === `${PACKAGES_FOLDER}/`, JSON.stringify({ local: landing?.local, folder: landing?.folder, input: landing?.input, isLocal: landing?.isLocal, base: landing?.base }));
      await picture(`packages-landing-${at === "/" ? "root" : "release"}`);
      // A press on the first listed: that package opens in the tab's place; what the address then names is said.
      const target = listed[0];
      const pressed = await press(`.landing-staged-open[data-package="${target}"]`);
      let opened = null;
      for (let tries = 0; tries < 240 && pressed; tries++) {
        opened = await packageState();
        if (opened?.lens === "spatial" && opened.built) break;
        await sleep(250);
      }
      const address = await evaluate("({ pathname: location.pathname, search: location.search })").catch(() => null);
      check(`${which}, the Experiments landing: a press on “${target}” opens it in the tab's place`, pressed && opened?.lens === "spatial" && opened.chosen === target && opened.built && !opened.failed, JSON.stringify(opened));
      note(`  ${which}: after a press on “${target}” on the landing, the address is ${address?.pathname}${address?.search}`);
      packagesRecord.pressed = [...(packagesRecord.pressed ?? []), { page: which, package: target, address }];
    }

    // The page's list of its packages that did not arrive (the browser drops it, as a connection lost): a package's link
    // opens all the same, asked for again by itself; dropped at every try, the card and the landing each say so and offer
    // “Try again”, which brings it. Planted: the ask handed on at once, as it was before, refuses the package.
    {
      const smallest = [...carried].sort((a, b) => a.bytes - b.bytes)[0], address = `/?lens=experiments&package=${encodeURIComponent(smallest.id)}`;
      const asksFrom = (from) => paused.slice(from).filter((row) => row.path.endsWith(`/${LIST_AT}`)).length;
      const sound = (state) => state?.lens === "spatial" && state.chosen === smallest.id && state.built && !state.failed && state.checks.length > 0 && state.checks.every((item) => item === "sound");
      const lineOf = () => evaluate(`(() => { const line = ${V}?.shadowRoot?.querySelector(".sp-fetch"); return line ? { state: line.dataset.state, words: line.querySelector(".sp-fetch-words").textContent } : null; })()`).catch(() => null);
      const seen = async (read, wanted, tries = 80) => {
        let found = null;
        for (let k = 0; k < tries; k++) {
          found = await read();
          if (wanted(found)) break;
          await sleep(250);
        }
        return found;
      };
      try {
        let from = paused.length;
        dropping = { times: 1 };
        const once = await openPackage(address);
        check("the page's list of packages dropped once by the browser: a package's link opens all the same, the list asked for again by itself, and every run's whole check ends sound", sound(once.state) && asksFrom(from) === 2, JSON.stringify({ asks: asksFrom(from), ...once.state }));

        from = paused.length;
        dropping = { times: 4 };
        const visit = openPackage(address);
        const waiting = await seen(lineOf, (line) => line?.state === "held"), tries = asksFrom(from);
        await picture("packages-list-dropped-link");
        const pressed = await press(".sp-fetch-again");
        const after = await visit;
        check("the list dropped at every try: the package's card says it waits, with the browser's reason, and “Try again” opens the package", waiting?.state === "held" && /^The page's list of replays could not be fetched \(.+\): tried 4 times; it waits to be tried again/.test(waiting.words) && tries === 4 && pressed && sound(after.state) && asksFrom(from) === 5, JSON.stringify({ waiting, tries, pressed, asks: asksFrom(from), ...after.state }));

        from = paused.length;
        dropping = { times: 4 };
        await open("/?lens=experiments");
        const landingNow = () => evaluate(`(() => { const box = ${V}?.shadowRoot?.querySelector(".landing-staged"), note = box?.querySelector(".landing-note"), again = box?.querySelector(".landing-staged-again"); return box ? { note: note.hidden ? "" : note.textContent, again: Boolean(again && !again.hidden), staged: [...box.querySelectorAll(".landing-staged-open")].map((item) => item.dataset.package).sort() } : null; })()`).catch(() => null);
        const lost = await seen(landingNow, (now) => now?.again);
        await picture("packages-list-dropped-landing");
        const again = await press(".landing-staged-again");
        const back = await seen(landingNow, (now) => now?.staged.length);
        check("the list dropped at every try: the Experiments landing says that it did not arrive, and “Try again” lists the packages", lost?.again && lost.note === "The list of replays did not arrive." && !lost.staged.length && again && JSON.stringify(back?.staged) === JSON.stringify(listed) && !back.note && !back.again && asksFrom(from) === 5, JSON.stringify({ lost, again, back, asks: asksFrom(from) }));

        // Planted once the package's view is made, before its first ask is dropped.
        from = paused.length;
        let drop = null;
        dropping = { times: 1, hold: (go) => (drop = go) };
        const planted = openPackage(address, { until: 30000 });
        await seen(async () => Boolean(drop) && (await evaluate(`Boolean(${V}?.current?.fetches)`).catch(() => false)), Boolean);
        const set = await evaluate(`(${V}.current.fetches.constructor.plant = "hand on")`).catch(() => null);
        drop?.();
        const refused = await planted;
        check("planted, the list's ask that did not arrive handed on at once, as before: the package is refused, which the rows above find", set === "hand on" && Boolean(refused.state?.failed) && /could not be read, so “/.test(refused.state.problems.join(" ")) && !refused.state.built && asksFrom(from) === 1, JSON.stringify({ set, asks: asksFrom(from), ...refused.state }));
      } finally {
        dropping = null;
      }
    }

    // Each package, cold, at both pages. The one whose document of hints opens on the four additions (bodies-in-medium as
    // the list ships) is held to its whole picture by its hint alone.
    // What a package's own document of hints opens on, held to what that hint names and to no more of it: the level seen
    // through always (the row is reached only where a hint names a field drawn); the marks of what moved only where it
    // names an exchange, every body's trail only where it names one, a part chosen with its card only where it names one.
    const heldToHint = (w) => Boolean(w) && w.volume === true && (w.exchangeWanted !== null ? w.marks > 0 : w.marks === 0) && (w.trailsWanted ? w.trails > 0 : w.trails === 0) && w.selected === w.selectWanted && (w.selectWanted === null || w.card > 0);
    const wholes = [], fullWholes = [];
    let foreignPlanted = false, twicePlanted = false;
    for (const pack of carried) {
      const files = packageFiles(pack.id).map((file) => file.path);
      for (const [which, at] of pages) {
        const label = `${which}, the package ${pack.id}${pack.listed === false ? " (carried and not listed: by its address)" : ""}`;
        const visit = await openPackage(`${at}?lens=experiments&package=${encodeURIComponent(pack.id)}`);
        const state = visit.state;
        check(`${label}: opened cold, its first picture drawn, and every run's whole check ended sound`, state?.lens === "spatial" && state.chosen === pack.id && state.built && !state.failed && state.checks.length > 0 && state.checks.every((item) => item === "sound"), JSON.stringify(state));
        const rows = visit.end, mine = rows.filter((row) => row.path.startsWith(packagePath(pack.id)));
        const fetched = new Map();
        for (const row of mine) fetched.set(row.path.slice(packagePath(pack.id).length), (fetched.get(row.path.slice(packagePath(pack.id).length)) ?? 0) + 1);
        // Every file of another package the server answered while this page was open counts: what the page left had asked for
        // was answered before the list was cleared (openPackage).
        const notThis = rows.filter((row) => ofPackage(row.path) && !row.path.startsWith(packagePath(pack.id)));
        // The rule (the lane's lead, 14 December 2026): a late file of another package is the page left's, and set apart, only
        // when every hold of it while this page was open carries as its Referer exactly the address of a document the check
        // opened earlier in this run (or what that address became after a press), and that address is not one this page has
        // had. The Referer is evidence where the hold times were not: the browser writes it from the document that asked, so
        // it names the page that asked whatever the moment the request reached the interception. Everything else counts as
        // this page's own: a Referer that is this page's address, no Referer, one the check does not know.
        const before = new Set(addresses.filter((one) => one.at < visit.startedAt && !one.url.startsWith("about:")).map((one) => one.url));
        const own = new Set(addresses.filter((one) => one.at >= visit.startedAt).map((one) => one.url));
        const heldNow = (row) => paused.filter((one) => one.path === row.path && one.at >= visit.startedAt);
        const leftPage = (row) => heldNow(row).length > 0 && heldNow(row).every((one) => one.referer && before.has(one.referer) && !own.has(one.referer));
        const foreign = notThis.filter((row) => !leftPage(row));
        for (const row of notThis.filter(leftPage)) note(`  ${label}: set apart, the page left's (its Referer an address the check opened before, not this page's): ${row.path}, ${JSON.stringify(heldNow(row).map((one) => ({ at: one.at - visit.startedAt, referer: one.referer })))}`);
        // Every file a player reads: all of the package's but the packager's report (packaging_report.json), which the
        // staging's whole check reads and no player does.
        const played = files.filter((name) => name !== "packaging_report.json");
        check(`${label}: every file of it a player reads fetched at its address in the store, as the files block gives it (${packagePath(pack.id)}), nothing of another package, no file missing`, played.length > 0 && played.every((name) => fetched.has(name)) && [...fetched.keys()].every((name) => files.includes(name)) && !foreign.length && rows.every((row) => row.status === 200), JSON.stringify({ files: played.length, fetched: fetched.size, missing: played.filter((name) => !fetched.has(name)).slice(0, 3), foreign: foreign.slice(0, 3).map((row) => row.path), held: foreign.slice(0, 3).map((row) => paused.filter((one) => one.path === row.path).map((one) => ({ at: one.at - visit.startedAt, referer: one.referer, frame: one.frame, thisFrame: one.frame === visit.frameId, type: one.type, network: one.network }))), failed: rows.filter((row) => row.status !== 200).slice(0, 3).map((row) => `${row.status} ${row.path}`) }));
        // Planted once, caught by the same watch: the page under test itself fetching a file of another package is counted.
        const other = carried.find((one) => one.id !== pack.id);
        if (!foreignPlanted && other) {
          foreignPlanted = true;
          const otherFile = packageFiles(other.id).find((file) => file.path !== "packaging_report.json");
          const otherPath = `${packagePath(other.id)}${otherFile.path}`;
          const got = await evaluate(`fetch(${JSON.stringify(otherPath)}).then((reply) => reply.arrayBuffer()).then(() => true, () => false)`).catch(() => false);
          const countedNow = () => asked.filter((row) => row.path !== "/favicon.ico" && ofPackage(row.path) && !row.path.startsWith(packagePath(pack.id))).filter((row) => !leftPage(row)).map((row) => row.path);
          const counted = countedNow();
          check(`planted, caught by the same watch: ${label}, its page fetching a file of another package (${other.id}) is counted as its own`, got && counted.includes(otherPath), JSON.stringify({ fetched: got, path: otherPath, counted: counted.slice(0, 3) }));
          // And the same fetch with no Referer at all: counted too (a Referer the check does not know, or none, is this page's).
          const secondFile = packageFiles(other.id).filter((file) => file.path !== "packaging_report.json")[1];
          if (secondFile) {
            const bare = `${packagePath(other.id)}${secondFile.path}`;
            const gotBare = await evaluate(`fetch(${JSON.stringify(bare)}, { referrer: "" }).then((reply) => reply.arrayBuffer()).then(() => true, () => false)`).catch(() => false);
            const heldBare = paused.filter((one) => one.path === bare).map((one) => one.referer);
            check(`planted, caught by the same watch: ${label}, its page fetching a file of another package (${other.id}) with no Referer is counted as its own`, gotBare && heldBare.length > 0 && heldBare.every((referer) => !referer) && countedNow().includes(bare), JSON.stringify({ fetched: gotBare, path: bare, referers: heldBare }));
          }
        }
        // One visit fetches no data file twice (section 12): the reader holds each data file to its digest once, and the
        // page keeps it.
        const dataTwice = [...fetched].filter(([name, n]) => n > 1 && isData(name)).map(([name, n]) => `${name} x${n}`), dataCount = [...fetched.keys()].filter(isData).length;
        check(`${label}: one visit fetches no data file twice (${dataCount} data files fetched)`, dataCount > 0 && !dataTwice.length, JSON.stringify({ data: dataCount, twice: dataTwice.slice(0, 4) }));
        storeRecord.twice.push({ package: pack.id, page: which, data: dataCount, twice: dataTwice });
        // Planted once, caught by the same rule: the page under test fetching one of its data files a second time.
        if (!twicePlanted && dataCount > 0) {
          twicePlanted = true;
          const again = [...fetched.keys()].find(isData);
          const got = await evaluate(`fetch(${JSON.stringify(`${packagePath(pack.id)}${again}`)}).then((reply) => reply.arrayBuffer()).then(() => true, () => false)`).catch(() => false);
          const counted = new Map();
          for (const row of asked.filter((one) => one.path.startsWith(packagePath(pack.id)))) counted.set(row.path.slice(packagePath(pack.id).length), (counted.get(row.path.slice(packagePath(pack.id).length)) ?? 0) + 1);
          const found = [...counted].filter(([name, n]) => n > 1 && isData(name)).map(([name, n]) => `${name} x${n}`);
          check(`planted, caught by the same rule: ${label}, its page fetching a data file a second time (${again})`, got && found.includes(`${again} x2`), JSON.stringify({ fetched: got, found: found.slice(0, 3) }));
        }
        const unexpected = outside.filter((url) => at !== "/" || url !== PLAUSIBLE_SCRIPT);
        check(`${label}: no host asked but the site's own, no console error and no exception`, !unexpected.length && !errors.length, [...unexpected, ...errors].slice(0, 3).join(" | "));
        // Played: the playhead moves, and the address the page writes names this package.
        const playing = await evaluate(`(async () => { const lens = ${LENS}; const before = lens.player.time; lens.player.play(); await new Promise((done) => setTimeout(done, 1500)); lens.player.pause(); return { before, after: lens.player.time, package: new URLSearchParams(location.search).get("package"), pathname: location.pathname }; })()`).catch((error) => ({ error: error.message }));
        check(`${label}: it plays (the playhead moves), and the page's address names this package and stays at ${at}`, playing && !playing.error && playing.after !== playing.before && playing.package === pack.id && playing.pathname === at, JSON.stringify(playing));
        const first = visit.first ?? [], ownFirst = first.filter((row) => row.path.startsWith(packagePath(pack.id))), cost = { first: costOf(first), end: costOf(rows), packageFirst: costOf(ownFirst), packageEnd: costOf(mine), twice: [...fetched].filter(([, n]) => n > 1).map(([name, n]) => `${name} x${n}`), encodings: [...new Set(mine.map((row) => row.encoding ?? "none"))] };
        note(`  ${label}: to the first picture ${cost.first.requests} requests, raw ${kb(cost.first.raw)}, as sent ${kb(cost.first.sent)} (the package's own ${cost.packageFirst.requests}, raw ${kb(cost.packageFirst.raw)}, sent ${kb(cost.packageFirst.sent)}); to the check's end ${cost.end.requests} requests, raw ${kb(cost.end.raw)}, as sent ${kb(cost.end.sent)} (the package's own ${cost.packageEnd.requests}, raw ${kb(cost.packageEnd.raw)}, sent ${kb(cost.packageEnd.sent)}; sent as ${cost.encodings.join(", ")}${cost.twice.length ? `; fetched more than once: ${cost.twice.slice(0, 4).join(", ")}` : ""})`);
        packagesRecord.visits.push({ package: pack.id, page: which, address: `${at}?lens=experiments&package=${pack.id}`, state, played: playing, cost, files: rows.map((row) => [row.path, row.status, row.raw, row.sent, row.encoding]) });
        await picture(`package-${pack.id}-${at === "/" ? "root" : "release"}`);
        // The whole picture by its hint alone: what the package's own document of hints opens on.
        if (at === "/" && (await evaluate(`Boolean(${LENS}.hints?.found?.opening?.fields_drawn?.length)`).catch(() => false))) {
          wholes.push(pack.id);
          let whole = null;
          for (let tries = 0; tries < 120; tries++) {
            whole = await evaluate(`(() => {
              const lens = ${LENS}, hinted = lens.hints.found.opening, arm = lens.arms[0], guest = lens.exchanges.guests.get(arm.run), trails = lens.trails.held.get(arm.run)?.trails;
              return { field: lens.fields.id, wanted: hinted.fields_drawn[0].field_id, volume: lens.fields.of(arm)?.drawn?.()?.volume ?? null, exchange: lens.exchanges.id, exchangeWanted: hinted.exchange?.track_id ?? null, marks: guest?.cells?.cells.length ?? 0, trails: trails ? trails.bodies.length : 0, trailsWanted: Boolean(hinted.trails_of), selected: ${V}.state.selected, selectWanted: hinted.select ? "spatial:" + hinted.run_id + ":" + hinted.select.entity_id : null, card: (${V}.shadowRoot.querySelector("cells-panel")?.textContent ?? "").length, preset: lens.hints.camera.chosen?.preset.preset_id ?? null, presetWanted: hinted.camera_preset_id ?? null, address: location.search };
            })()`).catch(() => null);
            if (heldToHint(whole)) break;
            await sleep(250);
          }
          check(`${label}: it opens on what its hint names of the whole picture, and on no more of it (no word in the address but the package): the level seen through, its camera, and those its hint names of the marks of what moved, every body's trail and a body's card`, heldToHint(whole) && whole.field === whole.wanted && whole.exchange === whole.exchangeWanted && whole.preset === whole.presetWanted, JSON.stringify(whole));
          if (heldToHint(whole) && whole.exchangeWanted !== null && whole.trailsWanted && whole.selectWanted !== null) fullWholes.push(pack.id);
          await picture(`package-${pack.id}-whole`);
          // What the page offers of the bodies' picture (said, not judged: the owner decides): the body switch's choices,
          // the words it opens with, and what the page says once a visitor chooses an organism's model by the address.
          const bodies = await evaluate(`(() => { const lens = ${LENS}; return { choices: lens.bodies.choices(), opening: lens.bodies.opening(), drawn: lens.bodies.id ?? null }; })()`).catch((error) => ({ error: error.message }));
          const offered = (bodies?.choices ?? []).find((choice) => choice.offered);
          let chosen = null;
          if (offered) {
            const again = await openPackage(`/?lens=experiments&package=${encodeURIComponent(pack.id)}&body=${encodeURIComponent(offered.id)}`);
            chosen = await evaluate(`(() => { const lens = ${LENS}, root = ${V}.shadowRoot; return { drawn: lens.bodies.id ?? null, says: lens.bodies.says?.() ?? null, card: (root.querySelector("cells-panel")?.textContent ?? "").slice(0, 600) }; })()`).catch((error) => ({ error: error.message }));
            chosen.checks = again.state?.checks ?? null;
            await picture(`package-${pack.id}-body`);
          }
          packagesRecord.bodies = { package: pack.id, ...bodies, chosen: offered ? { id: offered.id, label: offered.label, ...chosen } : null };
          note(`  the bodies' picture (said, not judged): offered ${JSON.stringify((bodies?.choices ?? []).map((choice) => `${choice.label}${choice.offered ? "" : " (not offered)"}`))}; it opens ${bodies?.opening?.id ? `drawn by ${bodies.opening.id}` : `with its own shapes: ${bodies?.opening?.why}`}${offered ? `; chosen by the address (body=${offered.id}): ${JSON.stringify(chosen?.says ?? null)}` : ""}`);
        }
      }
    }

    const fixtures = carried.filter((pack) => pack.from?.fixture === "bodies-in-medium").map((pack) => pack.id);
    if (fixtures.length) check("the whole picture's package (the fixture bodies-in-medium) was held to its whole picture by its hint alone: all four, the level seen through, the marks of what moved, every body's trail and a body's card", fixtures.every((id) => fullWholes.includes(id)), JSON.stringify({ fixtures, held: wholes, all_four: fullWholes }));

    // ---------------------------------------------------------------- faults planted after staging: a copy of the release
    const plantedSite = path.join(plants, "site"), planted = path.join(plantedSite, "r", ID), plantedPackages = path.join(planted, PACKAGES_FOLDER);
    const linkTree = async (from, to) => {
      await mkdir(to, { recursive: true });
      for (const entry of await readdir(from, { withFileTypes: true })) {
        const a = path.join(from, entry.name), b = path.join(to, entry.name);
        if (entry.isDirectory()) await linkTree(a, b);
        else await link(a, b).catch(() => copyFile(a, b, constants.COPYFILE_EXCL));
      }
    };
    await linkTree(RELEASE_DIR, planted);
    // The release's objects of the store, beside it in the planted copy as in the site: each file linked (copied where it
    // cannot be), and a planted change writes a file anew (rewrite), never through a link.
    const linkedObjects = new Set();
    for (const object of OBJECTS) {
      if (linkedObjects.has(object.address)) continue;
      linkedObjects.add(object.address);
      const from = inStore(SITE_DIR, object.address), to = inStore(plantedSite, object.address);
      if (object.kind === "folder") await linkTree(from, to);
      else {
        await mkdir(path.dirname(to), { recursive: true });
        for (const suffix of ["", ".br", ".gz"]) if (existsSync(`${from}${suffix}`)) await link(`${from}${suffix}`, `${to}${suffix}`).catch(() => copyFile(`${from}${suffix}`, `${to}${suffix}`, constants.COPYFILE_EXCL));
      }
    }
    // A file of a package changed after staging: one byte of a binary resource of the last package (or of its manifest), in
    // its folder object in the store.
    const changedPack = carried[carried.length - 1];
    const changedFile = packageFiles(changedPack.id).find((file) => file.path.endsWith(".bin"))?.path ?? MANIFEST_FILE;
    const changedName = `${packagePath(changedPack.id)}${changedFile}`;
    const changedBytes = Buffer.from(await readFile(path.join(packageFolder(changedPack.id), changedFile)));
    changedBytes[changedBytes.length - 1] ^= 0x01;
    await rewrite(path.join(packageFolder(changedPack.id, plantedSite), changedFile), changedBytes);
    // Two packages put into packages/ and its list by hand: one marked private, one that states no licence (copies of the
    // first package); and one put beside them that the list does not name.
    const firstPack = carried[0];
    const plantedManifest = {
      kept: (manifest) => ({ ...manifest, visibility: "private" }),
      bare: (manifest) => Object.fromEntries(Object.entries(manifest).filter(([key]) => key !== "licence")),
      unlisted: (manifest) => manifest,
    };
    for (const [name, change] of Object.entries(plantedManifest)) {
      await copyFolder(packageFolder(firstPack.id), path.join(plantedPackages, name));
      await rewrite(path.join(plantedPackages, name, MANIFEST_FILE), JSON.stringify(change(await manifestOf(path.join(plantedPackages, name)))));
    }
    // The list by hand, as the local server makes one: so a package the release carries and does not list loses its mark
    // (the landing then lists it: found below); and the private copy is marked not listed (still refused by its address).
    const plantedList = [...(await storeListing()), ...(await listPackages(plantedPackages, { notListed: ["kept"] })).filter((item) => item.id !== "unlisted")].sort((a, b) => a.id.localeCompare(b.id));
    await rewrite(path.join(plantedPackages, "index.json"), `${JSON.stringify({ packages: plantedList })}\n`);
    // The local server's word written into the release's root page; and the artifact's page beside it (the release's page
    // without its host profile and its files block: no profile, no block and no word of a server, as the artifact's page is).
    const rootHtml = await readFile(path.join(RELEASE_DIR, "root.html"), "utf8");
    await rewrite(path.join(planted, "root.html"), rootHtml.replace("</head>", '<meta name="cells-packages" content="/packages/"></head>'));
    const indexHtml = await readFile(path.join(RELEASE_DIR, "index.html"), "utf8");
    await writeFile(path.join(planted, "artifact.html"), indexHtml.replace(/<script type="application\/json" id="cells-host">[\s\S]*?<\/script>/, "").replace(/<script type="application\/json" id="cells-files">[\s\S]*?<\/script>/, ""));
    const problems = await verifyRelease(planted);
    check("planted after staging, the release's own check finds each: a file of a package changed (in its object in the store), the packages put into packages/ by hand, their list changed, the root page changed", problems.includes(`${changedName} is not the file its release.json lists`) && Object.keys(plantedManifest).every((name) => problems.some((problem) => problem.startsWith(`${PACKAGES_FOLDER}/${name}/`) && problem.endsWith("stands in the release and its release.json does not list it"))) && problems.includes(`${PACKAGES_FOLDER}/index.json is not the file its release.json lists`) && problems.includes("root.html is not the file its release.json lists"), problems.slice(0, 6).join("; "));
    serving = plantedSite;
    try {
      const refusedBy = async (address, wanted, label) => {
        const visit = await openPackage(address, { until: 60000 });
        const words = `${visit.state?.failed ?? ""} ${(visit.state?.problems ?? []).join(" ")}`;
        check(`planted after staging, the page refuses it: ${label}`, Boolean(visit.state?.failed) && wanted.test(words) && !visit.state.built, JSON.stringify({ failed: visit.state?.failed, problems: visit.state?.problems, built: visit.state?.built }));
        packagesRecord.plants.push({ label, address, state: visit.state });
        return visit;
      };
      await refusedBy(`/r/${ID}/?lens=experiments&package=kept`, /is marked private/, "a package marked private, put into packages/ and its list by hand (the page's own refusal: the second door)");
      await refusedBy(`/r/${ID}/?lens=experiments&package=bare`, /states no licence/, "a package that states no licence, put into packages/ and its list by hand");
      const unlisted = await refusedBy(`/r/${ID}/?lens=experiments&package=unlisted`, /carries no package “unlisted”/, "a package standing in packages/ that the release's list does not name (refused unread)");
      check("planted after staging, a package the list does not name: nothing of it is fetched", !unlisted.end.some((row) => row.path.startsWith(`/r/${ID}/${PACKAGES_FOLDER}/unlisted/`)), unlisted.end.filter((row) => row.path.includes("/unlisted/")).map((row) => row.path).slice(0, 3).join(", "));
      const changed = await openPackage(`/r/${ID}/?lens=experiments&package=${encodeURIComponent(changedPack.id)}`);
      check(`planted after staging, a file of a package changed (${changedName}): the page's reader refuses the run`, Boolean(changed.state?.failed) || (changed.state?.checks ?? []).includes("refused"), JSON.stringify(changed.state));
      packagesRecord.plants.push({ label: "a file of a package changed", address: changedName, state: changed.state });
      // The local server's word in the release's root page: the page is not local for it.
      await open("/?lens=experiments");
      let turned = null;
      for (let tries = 0; tries < 120; tries++) {
        turned = await evaluate(`(() => { const v = ${V}, root = v.shadowRoot; return { meta: Boolean(document.querySelector('meta[name="cells-packages"]')), isLocal: v.localPage(), base: v.packagesBase(), local: Boolean(root.querySelector(".landing-local")), folder: Boolean(root.querySelector(".landing-local-folder")), input: Boolean(root.querySelector('input[type="file"]')), staged: [...root.querySelectorAll(".landing-staged-open")].map((item) => item.dataset.package).sort() }; })()`).catch(() => null);
        if (turned?.staged?.length) break;
        await sleep(250);
      }
      check("planted after staging, the local server's word written into the release's root page: the page does not turn local (no folder of this machine offered, its packages still the release's own)", turned?.meta === true && turned.isLocal === false && turned.base === `${PACKAGES_FOLDER}/` && !turned.local && !turned.folder && !turned.input && JSON.stringify(turned.staged) === JSON.stringify(plantedList.filter((item) => item.listed !== false).map((item) => item.id).sort()), JSON.stringify(turned));
      if (notListed.length) check(`planted after staging, the mark of ${notListed.join(", ")} (carried and not listed) taken out of a copy of the release's list: the landing then lists it, which its row above finds`, notListed.every((id) => turned?.staged?.includes(id)), JSON.stringify(turned?.staged));
      await refusedBy("/?lens=experiments&package=kept", /is marked private/, "with the local server's word in the root page, the package marked private (and not listed) is still refused by its address");
      // The artifact's page: no host profile and no word of a server, so no package is offered or opened.
      await open(`/r/${ID}/artifact.html?lens=experiments&package=${encodeURIComponent(firstPack.id)}`);
      await sleep(1500);
      const artifact = await evaluate(`(() => { const v = ${V}, root = v.shadowRoot; return { host: v.host.format, base: v.packagesBase(), isLocal: v.localPage(), chosen: v.state.package?.id ?? null, lens: v.current?.id ?? null, staged: Boolean(root.querySelector(".landing-staged")), local: Boolean(root.querySelector(".landing-local")) }; })()`).catch((error) => ({ error: error.message }));
      const artifactRows = asked.filter((row) => ofPackage(row.path));
      check("the artifact's page (the release's page without its host profile and its files block): no package offered or opened, and nothing of packages fetched", artifact && artifact.host === null && artifact.base === null && artifact.isLocal === false && artifact.chosen === null && artifact.lens !== "spatial" && !artifact.staged && !artifact.local && !artifactRows.length, JSON.stringify({ ...artifact, fetched: artifactRows.map((row) => row.path).slice(0, 3) }));
    } finally {
      serving = SITE_DIR;
    }

    // ---------------------------------------------------------------- the keep (section 12)
    // On a site's public page the reader keeps a package's data files in the visitor's browser (Cache Storage), one cache a
    // package named by its hash in the store; never on the unlisted page. A package opened twice in the same browser, Cache
    // Storage cleared before the first visit alone (`between`, if given, run in the page after the first): what each visit
    // fetched of the package's data files, and what Cache Storage holds of the site's after the second. The browser's own
    // cache stays switched off, so a file the second visit does not fetch can only have come from the keep.
    const dataFiles = (rows) => rows.map((row) => row.path).filter((one) => /\/data\//.test(one));
    const cachesHeld = async () => (await tab("CacheStorage.requestCacheNames", { securityOrigin: origin }).catch(() => ({ caches: [] }))).caches?.map((one) => one.cacheName) ?? [];
    // The keep's own account of the page's life (src/lenses/spatial_keep.js, account): `found`, the copies it gave the
    // reader; `stored`, the files it kept; null where the page gave the package no keep.
    const accountOf = () => evaluate(`(() => { const keep = ${V}?.state?.package?.keep; return keep ? keep.account() : null; })()`).catch(() => null);
    const twice = async (address, between = null) => {
      const first = await openPackage(address), firstAccount = await accountOf();
      if (between) await evaluate(between);
      const second = await openPackage(address, { cold: false }), secondAccount = await accountOf();
      return { first, second, data: [dataFiles(first.end), dataFiles(second.end)], accounts: [firstAccount, secondAccount], caches: await cachesHeld() };
    };
    const noKeep = async (address, between = null) => {
      const { data: [first, second], caches, accounts } = await twice(address, between);
      return { held: first.length > 0 && first.every((one) => second.includes(one)) && caches.length === 0, first: first.length, second: second.length, caches, keep: accounts };
    };
    {
      const id = listed[0], address = `/?lens=experiments&package=${encodeURIComponent(id)}`, keepName = `${KEEP_PREFIX}${packagePath(id).split("/")[3]}`;
      const sound = (visit) => Boolean(visit.state?.built) && visit.state.checks.length > 0 && visit.state.checks.every((item) => item === "sound");
      // Held: the first visit fetched its data files and kept each (its keep's `stored`, none `found`); the second fetched
      // none, its keep giving the reader every one (`found`), none let go; every run's check sound both times; and the
      // site's Cache Storage holds that package's keep alone.
      // The keep keeps a file by its digest: files of the same bytes are one copy (their SHA-256, from release.json).
      const digestOf = new Map(packageFiles(id).map((file) => [`${packagePath(id)}${file.path}`, file.sha256]));
      const keeps = (one) => {
        const [first, second] = one.accounts, fetched = new Set(one.data[0]).size, digests = new Set(one.data[0].map((at) => digestOf.get(at))).size;
        return fetched > 0 && one.data[0].every((at) => digestOf.has(at)) && one.data[1].length === 0 && first?.name === keepName && second?.name === keepName && !first.off && !second.off && first.found === 0 && first.stored === digests && second.found === fetched && second.letGo === 0 && sound(one.first) && sound(one.second) && JSON.stringify(one.caches) === JSON.stringify([keepName]);
      };
      const kept = await twice(address);
      check(`the keep: the public page's second visit of the package ${id} in the same browser fetches no data file (its first fetched ${kept.data[0].length} and kept each), the keep's own account giving every one from Cache Storage (found), every run's check sound both times, and the site's Cache Storage holds that package's keep (${keepName}) alone`, keeps(kept), JSON.stringify({ data: kept.data.map((one) => one.length), second: kept.data[1].slice(0, 3), accounts: kept.accounts, caches: kept.caches, checks: [kept.first.state?.checks, kept.second.state?.checks] }));
      const planted = await twice(address, `caches.delete(${JSON.stringify(keepName)}).then(() => true)`);
      check("planted, caught by the same rule: the package's keep let go between the two visits (the second visit fetches its data files again, and its keep finds none)", !keeps(planted) && planted.data[1].length > 0 && planted.accounts[1]?.found === 0, JSON.stringify({ data: planted.data.map((one) => one.length), accounts: planted.accounts, caches: planted.caches }));
      storeRecord.keep = { package: id, keep: keepName, first: kept.data[0].length, second: kept.data[1].length, accounts: kept.accounts, caches: kept.caches, planted: { data: planted.data.map((one) => one.length), accounts: planted.accounts } };

      // About's part on what this browser keeps (src/ui/about.js, KeptPart), on the public page with the package open and
      // its data kept: the staged About words' `kept` sentence, the line of what is kept now (the keep's own total, in the
      // page's words for a size) and the button that forgets it, seen. Pressed: the line says it is forgotten, the
      // browser lists no cache of the keep, and the package open goes on playing.
      const sceneAbout = JSON.parse(await readFile(inStore(SITE_DIR, SHELL.scene), "utf8")).about ?? null, keptText = sceneAbout?.kept?.text ?? null;
      const KEPT = `${V}.shadowRoot.querySelector("cells-panel .about-kept")`, READING = "Reading what this browser keeps…";
      const FORGOTTEN = "Forgotten: nothing is kept now, and nothing more is kept until the page is opened again.";
      const sizeWords = (bytes) => (bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MiB` : bytes >= 1024 ? `${Math.round(bytes / 1024)} KiB` : `${bytes} ${bytes === 1 ? "byte" : "bytes"}`);
      const keptPart = () => evaluate(`(() => { const part = ${KEPT}, button = part?.querySelector(".about-forget"); return { about: Boolean(${V}.state.about), part: part ? { text: part.textContent, line: part.querySelector(".about-kept-now")?.textContent ?? null, button: button ? { words: button.textContent, hidden: button.hidden, disabled: button.disabled, seen: button.getBoundingClientRect().width > 0 && button.getBoundingClientRect().height > 0 } : null } : null }; })()`).catch((error) => ({ error: error.message }));
      /** The line once it says more than that it is reading (or once it changes from `from`), within 20 s. */
      const settled = async (from = READING) => {
        let seen = null;
        for (let tries = 0; tries < 80; tries++) {
          seen = await keptPart();
          if (seen?.part?.line && seen.part.line !== READING && seen.part.line !== from) break;
          await sleep(250);
        }
        return seen;
      };
      const pressIn = async (selector) => {
        await evaluate(`${V}.shadowRoot.querySelector(${JSON.stringify(selector)})?.scrollIntoView({ block: "center" })`).catch(() => null);
        await sleep(300);
        return press(selector);
      };
      const playsOn = () => evaluate(`(async () => { const lens = ${LENS}; const before = lens.player.time; lens.player.play(); await new Promise((done) => setTimeout(done, 1500)); lens.player.pause(); return { before, after: lens.player.time, package: lens.viewer?.state?.package?.id ?? ${V}.state.package?.id ?? null }; })()`).catch((error) => ({ error: error.message }));
      // The package opened cold (its data kept as it is read), then `between` run in the page, then About opened by its button.
      const aboutKept = async (between = null) => {
        const visit = await openPackage(address), account = await accountOf();
        if (between) await evaluate(between);
        const pressed = await press(".about-button");
        return { sound: sound(visit), account, pressed, seen: await settled() };
      };
      const holdsPart = (one) => Boolean(keptText) && one.sound && one.pressed && one.seen?.about && one.account?.total > 0 && one.seen.part?.text.includes(keptText) && one.seen.part.line === `Kept now: ${sizeWords(one.account.total)} of replay data.` && one.seen.part.button?.words === "Forget kept replay data" && !one.seen.part.button.hidden && one.seen.part.button.seen;
      const shown = await aboutKept();
      check(`About on the public page, the package ${id} open and its data kept: its part on what this browser keeps holds the About words' sentence, the line "Kept now: ${shown.account ? sizeWords(shown.account.total) : "?"} of replay data." (the keep's own total) and the button "Forget kept replay data", seen`, holdsPart(shown), JSON.stringify({ sentence: keptText, ...shown }));
      // Pressed: forgotten, no cache of the keep in the browser, and the package goes on playing.
      const forgetNow = async (plant = null) => {
        if (plant) await evaluate(plant);
        const before = (await keptPart())?.part?.line ?? null, pressed = await pressIn("cells-panel .about-forget");
        const seen = await settled(before);
        return { pressed, before, seen, caches: await cachesHeld(), playing: await playsOn() };
      };
      const forgets = (one) => one.pressed && one.seen?.part?.line === FORGOTTEN && !one.caches.some((name) => name.startsWith(KEEP_PREFIX)) && one.playing && !one.playing.error && one.playing.after !== one.playing.before;
      const forgot = await forgetNow();
      check(`About's button pressed: the line reads "${FORGOTTEN}", the browser lists no cache whose name begins ${KEEP_PREFIX}, and the package open goes on playing`, forgets(forgot), JSON.stringify(forgot));
      // Planted, each caught by its row's rule: Cache Storage cleared before About opens (the line then says nothing is
      // kept, and no button); and a browser whose Cache Storage refuses every delete (the keep is not let go).
      const cleared = await aboutKept(`caches.keys().then((names) => Promise.all(names.map((name) => caches.delete(name)))).then(() => true)`);
      check("planted, caught by the same rule: Cache Storage cleared before About opens (its part then says nothing is kept, and offers no button)", !holdsPart(cleared), JSON.stringify(cleared.seen));
      await aboutKept();
      const refused = await forgetNow(`(CacheStorage.prototype.delete = () => Promise.resolve(false), true)`);
      check("planted, caught by the same rule: a Cache Storage that refuses every delete (the keep's cache stays, and the line does not say it is forgotten)", !forgets(refused), JSON.stringify({ line: refused.seen?.part?.line, caches: refused.caches }));
      storeRecord.about = { sentence: keptText, shown: { account: shown.account, seen: shown.seen }, forgot: { line: forgot.seen?.part?.line, caches: forgot.caches, playing: forgot.playing }, planted: { cleared: cleared.seen?.part?.line ?? null, refused: { line: refused.seen?.part?.line ?? null, caches: refused.caches } } };
    }

    // ---------------------------------------------------------------- where the page asked for each file (section 12)
    // Over every request of this run's visits made while the site was served as staged (each opening view, the landing,
    // each package at both pages, the keep's visits, the unlisted pages' visits come later and are held by their own rows):
    // a request under /r/<id>/ is one of the release's own files (its pages, its list of packages, its root files), one
    // under /r/store/ is at an address release.json lists (the files block's, three.js's, the fonts', the script's, the
    // scene's), and there is none elsewhere; so no file the block names is asked at the release's folder.
    const ownFiles = new Set([...releaseFiles.files.map((file) => file.path), "release.json"]);
    const listedAt = OBJECTS.map((object) => object.address);
    const whereAsked = (rows) =>
      rows
        .filter((row) => row.path !== "/favicon.ico")
        .map((row) => {
          const at = row.path;
          if (at === "/" || at === "/index.html" || at.startsWith("/experiments/")) return null;
          if (at.startsWith(`/r/${ID}/`)) return at === `/r/${ID}/` || ownFiles.has(at.slice(`/r/${ID}/`.length)) ? null : `${at}: in the release's folder, and no file of its own`;
          if (at.startsWith("/r/store/")) return listedAt.some((address) => (address.endsWith("/") ? at.startsWith(address) : at === address)) ? null : `${at}: in the store, at no address release.json lists`;
          return `${at}: neither the release's nor the store's`;
        })
        .filter(Boolean);
    {
      const strays = whereAsked(browserRows), storeAsked = browserRows.filter((row) => row.path.startsWith("/r/store/"));
      const threeAt = THREE_FILES.map((name) => OBJECTS.find((object) => object.key?.endsWith(`/${name}`))?.address);
      const atAddress = (address) => storeAsked.some((row) => (address.endsWith("/") ? row.path.startsWith(address) : row.path === address));
      const seen = { "the script": atAddress(SHELL.script), "the scene": atAddress(SHELL.scene), "three.js": threeAt.every((address) => address && atAddress(address)), "the fonts": Boolean(FONTS_AT) && atAddress(FONTS_AT), "the cards": Boolean(cardsObject) && atAddress(cardsObject.address), "a package's files": PACKAGE_ADDRESSES.some(atAddress) };
      check(`every file the files block names is asked at its address in the store and none at the release's: over the ${browserRows.length} requests of this run's visits, each under /r/${ID}/ is a file of the release's own, each under /r/store/ at an address release.json lists, none elsewhere; the script, the scene, three.js, the fonts, the cards and a package's files each asked there`, browserRows.length > 0 && !strays.length && Object.values(seen).every(Boolean) && storeAsked.every((row) => row.status === 200), JSON.stringify({ requests: browserRows.length, store: storeAsked.length, strays: strays.slice(0, 4), seen, failed: storeAsked.filter((row) => row.status !== 200).slice(0, 3).map((row) => `${row.status} ${row.path}`) }));
      // Planted: the root page with its files block taken out: it then asks for every file at the release's folder.
      const stripped = path.join(plants, "root-no-block.html");
      await writeFile(stripped, (await readFile(ROOT_PAGE, "utf8")).replace(/<script type="application\/json" id="cells-files">[\s\S]*?<\/script>/, ""));
      rootPageOverride = stripped;
      try {
        await open("/?lens=experiments");
      } finally {
        rootPageOverride = null;
      }
      const found = whereAsked(asked);
      check("planted, caught by the same rule: the root page with its files block taken out (it asks for the cards at the release's folder)", found.some((said_) => said_.startsWith(`/r/${ID}/cards.json`)), found.slice(0, 3).join("; "));
      storeRecord.browser = { requests: browserRows.length, store: storeAsked.length, strays, seen, planted: found.slice(0, 5) };
    }

    // ---------------------------------------------------------------- unlisted experiments, in the browser
    const { unlistedA, unlistedB, unlistedC, unlistedHtml, first, raw, notThere, answeredAsMissing, namesOf } = unlistedShared;
    const unlistedPath = (made) => `/experiments/${made.id}/`;
    /** The page's own state of an unlisted address: its kind, the package it chose, the card's words, the head's words, any analytics. */
    const unlistedState = () =>
      evaluate(`(() => { const v = ${V}; return { kind: v.pageKind(), chosen: v.state.package?.id ?? null, base: v.state.package?.resolver ? null : null, card: [...v.shadowRoot.querySelectorAll(".sp-unlisted")].map((item) => item.textContent).join(" "), robots: document.querySelector('meta[name="robots"]')?.content ?? null, referrer: document.querySelector('meta[name="referrer"]')?.content ?? null, analytics: Boolean(document.querySelector('script[src*="plausible"]')) || typeof window.plausible !== "undefined", lens: v.state.lens, path: location.pathname, hash: location.hash, landing: { unlisted: v.shadowRoot.querySelector(".landing-unlisted")?.textContent ?? null, button: Boolean(v.shadowRoot.querySelector(".landing-unlisted-open")), staged: Boolean(v.shadowRoot.querySelector(".landing-staged")), local: Boolean(v.shadowRoot.querySelector(".landing-local")) } }; })()`).catch((error) => ({ error: error.message }));
    /** No analytics script in the page and no request of analytics of any kind (the check's stub sees none), and no host but the site's own. */
    const noAnalytics = (visit, state) => !visit.outside.length && !visit.hosts.some((host) => host !== new URL(origin).host) && !state.analytics;
    /** Every request of a package made under the unlisted experiment's own folder, and none of the release's packages. */
    const ownFolderOnly = (rows, made) => rows.filter((row) => ofPackage(row.path) && !row.path.startsWith(`/experiments/`)).length === 0 && rows.some((row) => row.path.startsWith(`${unlistedPath(made)}package/`)) && rows.filter((row) => row.path.startsWith("/experiments/")).every((row) => row.path === unlistedPath(made) || row.path.startsWith(`${unlistedPath(made)}package/`));
    const visitUnlisted = async (address) => {
      const visit = await openPackage(address);
      return { ...visit, outside: [...outside], hosts: [...hosts], errors: [...errors], page: await unlistedState() };
    };
    const playsHere = (visit) => visit.state?.lens === "spatial" && visit.state.chosen === "unlisted" && visit.state.built && !visit.state.failed && visit.state.checks.length > 0 && visit.state.checks.every((item) => item === "sound");
    for (const [made, licence, visibility] of [[unlistedA, first.licence, "private"], [unlistedB, first.licence, "public"], [unlistedC, null, "private"]]) {
      const visit = await visitUnlisted(unlistedPath(made));
      const label = `unlisted: a package marked ${visibility}${licence ? "" : " that states no licence"}, at its own address`;
      check(`${label}: it opens cold, its first picture drawn, every run's check ended sound`, playsHere(visit), JSON.stringify(visit.state));
      check(`${label}: its card says what it is, an unlisted experiment opened by its link and not part of the public site, and its visibility and licence as its manifest gives them`, /An unlisted experiment, opened by its link: it is not part of the public site/.test(visit.page.card) && visit.page.card.includes(`marks it ${visibility}`) && visit.page.card.includes(licence ? `states the licence ${licence}` : "states no licence"), visit.page.card);
      check(`${label}: no analytics script in the page and no analytics request of any kind, no host but the site's own, no console error`, noAnalytics(visit, visit.page) && !visit.errors.length, JSON.stringify({ outside: visit.outside, hosts: [...new Set(visit.hosts)], analytics: visit.page.analytics, errors: visit.errors.slice(0, 2) }));
      check(`${label}: its head says \`${UNLISTED_ROBOTS}\` and \`no-referrer\`, and it fetched its package from its own folder alone (nothing of the release's packages)`, visit.page.robots === UNLISTED_ROBOTS && visit.page.referrer === "no-referrer" && ownFolderOnly(visit.end, made), JSON.stringify({ robots: visit.page.robots, referrer: visit.page.referrer, packages: visit.end.filter((row) => row.path.includes("/package")).slice(0, 3).map((row) => row.path) }));
      const playing = await evaluate(`(async () => { const lens = ${LENS}; const before = lens.player.time; lens.player.play(); await new Promise((done) => setTimeout(done, 1500)); lens.player.pause(); return { before, after: lens.player.time, path: location.pathname, search: location.search }; })()`).catch((error) => ({ error: error.message }));
      check(`${label}: it plays, and the address it writes stays at its own path and names no package`, playing && !playing.error && playing.after !== playing.before && playing.path === unlistedPath(made) && !new URLSearchParams(playing.search).has("package"), JSON.stringify(playing));
      packagesRecord.unlisted.visits = [...(packagesRecord.unlisted.visits ?? []), { visibility, state: visit.state, page: visit.page, cost: { first: costOf(visit.first ?? []), end: costOf(visit.end) } }];
      await picture(`unlisted-${visibility}${licence ? "" : "-no-licence"}`);
    }
    // No keep on the unlisted page (the keep's section above), the row as it was: Cache Storage cleared before its first
    // visit, so its planted cache is opened between the two visits (opened before the first, the clearing would take it).
    {
      const kept = await noKeep(unlistedPath(unlistedA));
      check("no keep: the unlisted page's second visit fetches again every data file its first fetched, and the browser's Cache Storage holds nothing of the site's", kept.held, JSON.stringify(kept));
      const planted = await noKeep(unlistedPath(unlistedA), `caches.open("cells-packages").then(() => true)`);
      check("a planted fault is caught: an unlisted page that opened Cache Storage (a keep's own store)", !planted.held && planted.caches.includes("cells-packages") && (await noKeep(unlistedPath(unlistedA))).held, JSON.stringify(planted));
    }
    // About on the unlisted page (its package open, played twice): no part on what this browser keeps, and Cache Storage
    // holds nothing of the site's. Planted, each caught: such a part put into the open panel; a keep's cache opened.
    {
      const aboutHere = async (plant = null) => {
        const pressed = await press(".about-button");
        let about = false;
        for (let tries = 0; tries < 40 && !about; tries++) {
          about = await evaluate(`Boolean(${V}.state.about)`).catch(() => false);
          if (!about) await sleep(250);
        }
        await sleep(1000);
        if (plant) await evaluate(plant);
        const part = await evaluate(`Boolean(${V}.shadowRoot.querySelector("cells-panel .about-kept"))`).catch(() => null);
        const caches = await cachesHeld();
        await press(".about-button");
        return { pressed, about, part, caches };
      };
      const noPart = (one) => one.pressed && one.about && one.part === false && one.caches.length === 0;
      const here = await aboutHere();
      check("unlisted: About opens, with no part on what this browser keeps, and Cache Storage holds nothing of the site's", noPart(here), JSON.stringify(here));
      const withPart = await aboutHere(`(${V}.shadowRoot.querySelector("cells-panel").append(Object.assign(document.createElement("section"), { className: "about-kept" })), true)`);
      check("planted, caught by the same rule: a part on what this browser keeps put into the unlisted page's About", !noPart(withPart), JSON.stringify(withPart));
      const withCache = await aboutHere(`caches.open(${JSON.stringify(`${KEEP_PREFIX}planted`)}).then(() => true)`);
      check("planted, caught by the same rule: a keep's cache opened on the unlisted page", !noPart(withCache) && withCache.caches.includes(`${KEEP_PREFIX}planted`), JSON.stringify(withCache));
      await tab("Storage.clearDataForOrigin", { origin, storageTypes: "cache_storage" });
      storeRecord.unlistedAbout = { here, planted: { part: withPart.part, caches: withCache.caches } };
    }
    // A word of the address names a package of the release: the page plays its own all the same.
    const worded = await visitUnlisted(`${unlistedPath(unlistedA)}?lens=experiments&package=${encodeURIComponent(first.id)}`);
    const takesNoWord = (visit) => playsHere(visit) && ownFolderOnly(visit.end, unlistedA);
    check(`unlisted: a word of the address that names a package (package=${first.id}) is not taken: the page plays its own, from its own folder`, takesNoWord(worded), JSON.stringify({ state: worded.state, rows: worded.end.filter((row) => row.path.includes("package")).slice(0, 3).map((row) => row.path) }));
    // Its other tabs work as on the site, and the address stays under its own path.
    const pressedTab = await press('.switch [data-lens="engine"]');
    let tabbed = null;
    for (let tries = 0; tries < 80 && pressedTab; tries++) {
      tabbed = await unlistedState();
      if (tabbed?.lens === "engine" && tabbed.hash === "#engine") break;
      await sleep(250);
    }
    check("unlisted: a press on the Engine tab works as on the site, and the address stays at the experiment's own path", pressedTab && tabbed?.lens === "engine" && tabbed.path === unlistedPath(unlistedA) && tabbed.hash === "#engine", JSON.stringify(tabbed));
    await open(`${unlistedPath(unlistedA)}?lens=engine`);
    const cold = await unlistedState();
    check("unlisted: a shared address with the viewer's words (?lens=engine) opens cold at the experiment's path, an unlisted page", cold.kind === "unlisted" && cold.lens === "engine" && cold.path === unlistedPath(unlistedA), JSON.stringify(cold));
    // In the landing's place: what the page is, its one experiment to open again, nothing listed.
    await open(unlistedPath(unlistedA));
    await evaluate(`(${V}.showLanding(), true)`).catch(() => null);
    let landed = null;
    for (let tries = 0; tries < 40; tries++) {
      landed = await unlistedState();
      if (landed?.landing?.unlisted) break;
      await sleep(250);
    }
    check("unlisted: in the landing's place it says what it is (an unlisted experiment, opened by its link, not part of the public site), offers its one experiment again, and lists no package", /An unlisted experiment/.test(landed?.landing?.unlisted ?? "") && /not part of the public site/.test(landed.landing.unlisted) && landed.landing.button && !landed.landing.staged && !landed.landing.local, JSON.stringify(landed?.landing));
    // The release's unlisted page at an address that is no experiment's (its own file): nothing is opened, and it says so.
    const astray = await visitUnlisted(`/r/${ID}/${UNLISTED_PAGE}?lens=experiments&package=${encodeURIComponent(first.id)}`);
    check("unlisted: the unlisted page at an address that is not an experiment's opens nothing (not even a package a word names), and says so", astray.page.kind === "unlisted" && astray.page.chosen === null && /names no unlisted experiment/.test(astray.page.landing.unlisted ?? "") && !astray.end.some((row) => ofPackage(row.path) || row.path.startsWith("/experiments/")), JSON.stringify({ page: astray.page, rows: astray.end.filter((row) => row.path.includes("package")).map((row) => row.path).slice(0, 3) }));
    // The public pages refuse the same package however it is asked for, and fetch nothing of the folder of unlisted experiments.
    const publicAsks = [`/?lens=experiments&package=${unlistedA.id}`, `/r/${ID}/?lens=experiments&package=${unlistedA.id}`, "/?lens=experiments&package=unlisted", `/?lens=experiments&package=${encodeURIComponent(`../../experiments/${unlistedA.id}/package`)}`];
    const publicRefusals = [];
    for (const address of publicAsks) {
      const visit = await openPackage(address, { until: 45000 });
      publicRefusals.push({ address, state: visit.state, reached: visit.end.filter((row) => row.path.startsWith("/experiments/")).map((row) => row.path) });
    }
    const refusedAll = (list) => list.every((item) => !item.state?.built && !item.reached.length);
    check("unlisted: the public pages refuse the unlisted experiment's package however it is asked for (its UUID, the word unlisted, a path to its folder), and fetch nothing of the folder of unlisted experiments", refusedAll(publicRefusals), JSON.stringify(publicRefusals.map((item) => ({ address: item.address, lens: item.state?.lens, failed: item.state?.failed, reached: item.reached }))));

    // Faults planted on the unlisted page and its route, each caught by the judgement above it.
    serving = plantedSite;
    try {
      // The analytics script on the unlisted page.
      const plantedAnalytics = path.join(plants, "unlisted-analytics.html");
      await writeFile(plantedAnalytics, unlistedHtml.replace("</head>", `<script async src="${PLAUSIBLE_SCRIPT}"></script></head>`));
      unlistedPageOverride = plantedAnalytics;
      const tracked = await visitUnlisted(unlistedPath(unlistedA));
      check("planted: the analytics script on the unlisted page is caught (the page holds a script of analytics)", !noAnalytics(tracked, tracked.page), JSON.stringify({ analytics: tracked.page.analytics, outside: tracked.outside, errors: tracked.errors.slice(0, 1) }));
      // The page's script stands in the store (its shell names it): a fault in it is planted in a changed copy of the
      // script at a path of its own in the planted copy, which the planted page names in its place.
      const scriptText = await readFile(inStore(SITE_DIR, SHELL.script), "utf8"), scriptTag = `<script type="module" src="${SHELL.script}"></script>`;
      const withScript = async (html, name, text) => {
        const at = `/r/store/planted-${name}/viewer.js`;
        await mkdir(path.dirname(inStore(plantedSite, at)), { recursive: true });
        await writeFile(inStore(plantedSite, at), text);
        if (!html.includes(scriptTag)) check(`planted: the page names its script (${SHELL.script}), to plant its fault (${name})`, false, scriptTag);
        return html.replace(scriptTag, () => `<script type="module" src="${at}"></script>`);
      };
      // The unlisted page taking its package from a word of its address.
      const plantedWord = path.join(plants, "unlisted-word.html");
      // The script is served written short (docs/HOSTING_AND_API.md, section 12): the line is known by its words and by what it reads, with whatever name its variable has.
      const ownBase = /`\/experiments\/\$\{[\w$]+\}\/package`/;
      if ([...scriptText.matchAll(new RegExp(ownBase, "g"))].length !== 1) check("planted: the unlisted page's own address is found once in the page's script, to plant its fault", false, String(ownBase));
      await writeFile(plantedWord, await withScript(unlistedHtml, "word", scriptText.replace(ownBase, (own) => `(new URLSearchParams(location.search).get("package") ? "packages/" + new URLSearchParams(location.search).get("package") : ${own})`)));
      unlistedPageOverride = plantedWord;
      const wordTaken = await visitUnlisted(`${unlistedPath(unlistedA)}?lens=experiments&package=${encodeURIComponent(first.id)}`);
      check("planted: the unlisted page opening a package named by a word of its address is caught (it fetched the release's package)", !takesNoWord(wordTaken), JSON.stringify({ state: wordTaken.state, rows: wordTaken.end.filter((row) => row.path.includes("package")).slice(0, 2).map((row) => row.path) }));
      unlistedPageOverride = null;
      // A public page that plays a private manifest: the root page with its reader's refusal taken out, asked for the private package put into packages/.
      const refusalLine = /this\.local\s*\|\|\s*this\.unlisted\s*\?\s*null\s*:\s*[\w$]+\(this\.pkg\.manifest,\s*"This package"\)/;
      const plantedRoot = path.join(plants, "root-no-refusal.html");
      if ([...scriptText.matchAll(new RegExp(refusalLine, "g"))].length !== 1) check("planted: the public page's refusal is found once in the page's script, to plant its fault", false, String(refusalLine));
      await writeFile(plantedRoot, await withScript(rootHtml, "no-refusal", scriptText.replace(refusalLine, () => "null")));
      rootPageOverride = plantedRoot;
      const playedPrivate = await openPackage("/?lens=experiments&package=kept");
      const refusesPrivate = (state) => Boolean(state?.failed) && /is marked private/.test(state.failed) && !state.built;
      check("planted: a public page that plays a manifest marked private is caught (the package marked private was played)", !refusesPrivate(playedPrivate.state), JSON.stringify(playedPrivate.state));
      rootPageOverride = null;
      // The route answering an address above a package's folder.
      unlistedNaive = true;
      const above = await raw(notThere["a file of another unlisted experiment, reached from inside one"]);
      check("planted: the route answering an address above a package's folder is caught (another experiment's manifest was sent)", !answeredAsMissing(above), `${above.status}`);
      unlistedNaive = false;
      // The experiment named in a list: its UUID written into the planted release's list of packages.
      await rewrite(path.join(plantedPackages, "index.json"), `${JSON.stringify({ packages: [...plantedList, { id: unlistedA.id, title: "An unlisted experiment", level: "play", example: null }] })}\n`);
      const plantedNames = await namesOf(planted);
      check("planted: the experiment named in a list is caught (a file of the release names its UUID)", plantedNames.length > 0, plantedNames.join(", "));
    } finally {
      serving = SITE_DIR;
      unlistedPageOverride = rootPageOverride = null;
      unlistedNaive = false;
    }
  }

  record.accept_encoding = [...encodings];
  note(`the browser asked with Accept-Encoding: ${[...encodings].join(" | ")}`);
} catch (error) {
  failed = error;
} finally {
  await browser?.end();
  release();
  server.close();
  // The planted copies (links to the release's files, and the few files planted): the check's own, removed.
  if (plants) await rm(plants, { recursive: true, force: true });
}
if (failed) {
  console.error(failed.stack || String(failed));
  check("the checks ran to their end", false, String(failed.message || failed).slice(0, 200));
}
Object.assign(record, { ended: !failed, rows: results, seconds: Math.round((Date.now() - began) / 1000) });
await mkdir(OUT, { recursive: true });
await writeFile(path.join(OUT, "site-check.json"), JSON.stringify(record, null, 1) + "\n");
note(`wrote ${path.relative(ROOT, path.join(OUT, "site-check.json"))}; ${record.seconds} s`);
console.log(`${results.filter((row) => row.ok).length} of ${results.length} checks passed`);
process.exit(results.every((row) => row.ok) ? 0 : 1);
