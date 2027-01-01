#!/usr/bin/env node
// The site's own release of the viewer (docs/HOSTING_AND_API.md, sections 9, 10 and 12), made from the folder staged for
// the artifact (tools/stage_publish.py), which it only reads. One build, two targets: the artifact's page stays as it is.
//
//   node tools/stage_site.mjs --staged out/publish-v49 --site SITE --id v49 (--packages DIR | --no-packages) [--compress [--compress-cache DIR]] [--files LIST] [--fine-shapes DIR] [--bodies DIR] [--date YYYY-MM-DD] [--viewer-commit SHA]
//   node tools/stage_site.mjs --site SITE --id v49 --release     the pointer (SITE/index.html) is moved to that release
//   node tools/stage_site.mjs --site SITE --id v49 --unlisted    the unlisted page's pointer (SITE/.unlisted.html) is moved to it
//   node tools/stage_site.mjs --site SITE --id v49 --verify      the release held to its release.json, its store objects too
//   node tools/stage_site.mjs --site SITE --retain 3 [--remove]  the releases beyond the newest three, never the pointer's
//   node tools/stage_site.mjs --site SITE --store                the store's objects that no release standing in r/ names
//
// The store (section 12): SITE/r/store/, shared by every release, where each file a page fetches is held at an address
// made of its content, so that a file that does not change between releases keeps its address, and a reader's cache keeps
// it. An object is written once and never changed or removed by any step of this tool:
//   a file object    /r/store/<hash>/<name>: <hash> the first 32 lower-case hex characters of the SHA-256 of its bytes,
//                    <name> its own last segment.
//   a folder object  /r/store/<hash>/<folder>/…: <hash> the same of the SHA-256 of its listing (LISTING_WORDS): one line
//                    "<sha256 of the file>  <path in the folder>" per file, in the order of the paths' UTF-8 bytes, each
//                    line ending in a line feed, compressed copies left out; as `sha256sum` writes it, sorted bytewise.
// The staging holds every object the release needs before it writes anything: one that stands is held to its bytes (a
// folder's every file, nothing more but compressed copies, each copy unpacking to its file) and not written again; an
// address taken by other bytes is refused, never written over. A new object is written under a hidden name and moved into
// place whole (a file by a link, which never replaces what stands; its compressed copies placed before it), so that it is
// there complete or not at all. Its objects:
//   each file the staged folder holds beside the page (the runs, the shapes, the proteins, the machines, the models, the
//                 catalogue, the cards and their details, the claims, the stills), a file object, its bytes as staged. The
//                 staging's own upload-N.json files are left out; anything the export does not publish is refused (--files
//                 LIST, the export's own cells-architecture.files.json, holds the folder to exactly that list).
//   each finer shape of --fine-shapes DIR (schema/MACHINE_SHAPES.md, "Drawn finer"), a file object the page asks for at
//                 shapes-fine/<name>, each held to the tree's shape it stands for. The artifact never has them.
//   each figure of an organ and a body, with --bodies DIR (lib/body_files.mjs), a file object the page asks for at
//                 bodies/<name>.<grain>.bin: made from the tree's forms into DIR, which keeps them by what they are made of, so
//                 that the next staging makes only what has changed. The artifact never has them: it draws the outline.
//   each play package of the spatial replay the release carries (section 11), a folder object: with --packages DIR,
//                 exactly the packages the tracked list names (data/site/packages.json), as tools/make_site_packages.mjs
//                 made them into DIR, each held first by tools/lib/site_packages.mjs (sitePackages: on the list, public and
//                 licensed, a play package within the cap, sound by both validators, and holding exactly the files the
//                 reader's whole check reads). A package anywhere else (in the staged folder) is refused by name.
//                 --no-packages stages a release that carries none; one of the two is asked for wherever the list names
//                 packages. A package the list marks `"listed": false` is carried as every other and plays by its address;
//                 packages/index.json gives it with `"listed": false` (the landing leaves it out), release.json says it
//                 carried and not listed, and llms.txt and the sitemap name it nowhere.
//   three.js      its two files (build_page.mjs, THREE_FILES), written short, and its licence, file objects, from node_modules/three at
//                 the version the page names; the one names the other by its address in the store.
//   the fonts     the tracked vendor/fonts/ (the families' own released files, their licences and fonts.css), a folder object.
//   the page's script and scene   the staged page's one module script (viewer.js) and its scene (scene.json), file objects. The
//                 script is written short (build_page.mjs, minified), three.js's licence before it, for it holds add-on modules
//                 of three.js: what is read from it or checked in it by its text is read from the staged page, which stays as it is.
// The files block (cells.visualizer.files@1, in each page's head directly after the host profile): each file the page
// fetches beside it, by the path it asks for it at (a key in one form: no leading ./ or /, no .., no empty segment, no query
// or fragment), and each package by packages/<id>/, with its object's hash. The page resolves a key at
// /r/store/<hash>/<last segment>; a path with no key is asked as it is (src/core/files.js).
//
// Staging then writes SITE/r/<id>/, once: a release folder that exists is refused, and the folder is written beside under
// another name and moved into place whole, so it is there complete or not at all. In it:
//   index.html    the staged page as a shell, wrapped in a document (build_page.mjs, wrap), with a head for a site (lang, a
//                 title, a description, the site's address as canonical, link-preview tags with the share picture,
//                 structured data for the site and its source code, the style of the text and the cover below, in the
//                 page's own light and dark colours, and what a reader with no script gets in place of the cover), the
//                 host profile (src/core/host.js), the files block, the text a reader with no script gets (the About words
//                 as HTML, ahead of the page in the body), the cover a visitor with script sees while the page loads (the
//                 page's background and one turning ring; the About words let through after 20 seconds if the page has not
//                 drawn), both put away by the page once it has drawn (src/ui/about.js). Its module script is named by
//                 <script type="module" src> and its scene by the viewer's element's src, each at its address in the store, and
//                 both, with three.js's two, by the head too (firstFiles), so that the browser asks for all four as soon as it reads it;
//                 and two rewrites, each counted: every occurrence of three.js's cdnjs address becomes three's address in
//                 the store, and the one Google Fonts link becomes the fonts' sheet in the store. Nothing else of the page
//                 changes. The words are the page's own: the About words its scene carries (data/site/about.json, which they
//                 must equal) and its views' names as its script lists them, so the site's words cannot drift from it.
//   root.html     the same with <base href="/r/<id>/">: copied to SITE/index.html by --release, so that the root page
//                 fetches its own release's files, and keeps fetching them after the pointer moves on.
//   unlisted.html the page of an unlisted experiment (docs/HOSTING_AND_API.md, section 11; the owner's decision of 11 December
//                 2026): the same page with <base href="/r/<id>/">, a host profile of the kind "unlisted", `noindex, nofollow`
//                 and `no-referrer` in its head, and no analytics script at all (its address is the secret); its files
//                 block names no package. It plays the one package at its own address, /experiments/<UUID>/package/, which
//                 no tool of the site touches and which is never in the store: the owner puts its files in a folder of
//                 unlisted experiments outside the site's folder, and the server answers /experiments/<UUID>/ with
//                 SITE/.unlisted.html, a copy of a release's unlisted.html that --unlisted moves.
//   share.jpg     the picture of links shared elsewhere (og:image): the tracked data/site/share.jpg, 1200 by 630, no words.
//   robots.txt, sitemap.xml, llms.txt   the site's root files (every reader may read everything, the root page, and the
//                 site in plain Markdown for an agent, with this release's cards and each file at its address in the
//                 store), copied to SITE/ by --release.
//   packages/index.json   the list of the play packages the page reads, made by the local server's own function
//                 (tools/serve.mjs, listPackages) from the packages the release carries. The pages' host profile then
//                 names the folder (`packages`), and the page lists and plays those packages alone.
//   release.json  what the release is (cells.visualizer.release@1): each of its own files with its bytes, SHA-256 and, for
//                 JSON, the format it names; the files block; and every store object it uses (`store.objects`: its key,
//                 or its role for the page's script and scene; its address, kind, bytes, SHA-256 or, for a folder, its
//                 listing's SHA-256 and each of its files; its compressed copies; whether this staging wrote it); no path
//                 of this machine.
//   --compress    a .br and a .gz copy beside each HTML, JSON, JavaScript and CSS file and each package's binary resource,
//                 where it is smaller, for a server to send as they are: the release's own and each new store object's (an
//                 object that stands keeps the copies it was written with). --compress-cache DIR keeps each file's copies
//                 there by its SHA-256 and the compressors' settings (COMPRESSION), so that a file whose bytes were
//                 compressed before takes its copies from there, each unpacked first and held to the file's bytes.
// store is the store's name and never a release's id. Releases staged before the store (their files in their own folder,
// their release.json naming no store) stand as they are and are held to their own lists as before.
// --viewer-commit SHA: where the staging runs in a clean tree that is no repository (made by `git archive` of a commit), the
// commit it was made from, which release.json then records (clean, by how the tree was made). In a checkout it must be the
// checkout's own commit, or the staging is refused.
// --release checks every file of the release and every store object it lists against its release.json, then copies its
// root files to SITE/ (robots.txt, sitemap.xml, llms.txt, each written beside and moved into place; a release that has
// none, an older one, leaves none: those of the release before are removed) and its root.html over SITE/index.html, with
// its compressed copies where the release has them (index.html.br, .gz), and says what it wrote and which release the
// pointer left. Nothing else is touched. --unlisted checks the same before it moves its pointer.
// --retain counts the releases in r/ and never the store, which it neither counts nor removes; --store lists the objects
// no release standing in r/ names, with their bytes, and removes nothing.
//
// Node's own modules only, besides the viewer's own build_page.mjs and git_state.mjs, and its page's own readers of the
// About words (src/ui/about.js) and of the landing's cards (src/replay/landing.js), which need no document.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { chmod, copyFile, link, lstat, mkdir, readFile, readdir, rename, rm, stat, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import zlib from "node:zlib";
import { ROOT, SHAPE_PACK, FINE_SHAPES, BUNDLER, THREE_FILES, fineShapeFiles, minified, threeBeside, threeFiles, wrap } from "./lib/build_page.mjs";
import { bodyFiles } from "./lib/body_files.mjs";
import { changedLines, treeOf } from "./lib/git_state.mjs";
import { PACKAGES_FOLDER, PACKAGE_CAP_BYTES, PACKAGE_LIST, RELEASE_PACKAGES_CAP_BYTES, readPackageList, sitePackages } from "./lib/site_packages.mjs";
import { listPackages } from "./serve.mjs";
import { aboutOf, licenceUrl, pageFacts, NEW_TAB, TEXT_ELEMENT, COVER_ELEMENT } from "../src/ui/about.js";
import { MANIFEST_FILE } from "../src/spatial/contract.js";
import { isSpatialManifest, stagingRefusal } from "../src/spatial/staging.js";
import { landingOf, levelOf, verdictsOf, answerOf, standingWords, opensOf } from "../src/replay/landing.js";
import { formatDate } from "../src/ui/dom.js";

export const RELEASE_FORMAT = "cells.visualizer.release@1";
export const HOST_FORMAT = "cells.visualizer.host@1";
export const PAGE = "cells-architecture.html";
/** The site's address: the canonical of its pages, and the one place it is stated (link previews, structured data, root files). */
export const SITE = "https://cells.eidosoma.ai/";

// The public tracking snippet used by eidosoma.ai for its shared Plausible site.
export const PLAUSIBLE_SCRIPT = "https://plausible.io/js/pa-rcCekAxoHyTs-oB2wq3t9.js";
const PLAUSIBLE_EVENT = "https://plausible.io/api/event";
const PLAUSIBLE_HEAD = [
  `<script async src="${PLAUSIBLE_SCRIPT}"></script>`,
  '<script>window.plausible = window.plausible || function(){(plausible.q = plausible.q || []).push(arguments)};',
  'plausible.init = plausible.init || function(i){plausible.o = i || {}};',
  'plausible.init();</script>',
].join("\n");
/** The About words, tracked once (data/site/about.json): a staged page must carry the same in its scene. */
export const ABOUT_FILE = path.join(ROOT, "data", "site", "about.json");
const TRACKED = JSON.parse(readFileSync(ABOUT_FILE, "utf8"));
export const TITLE = TRACKED.title.text;
export const DESCRIPTION = TRACKED.description.text;
/** The picture of a link shared elsewhere: the tracked file and its record, and its name in a release. */
export const SHARE_FILE = path.join(ROOT, "data", "site", "share.jpg");
export const SHARE_RECORD = path.join(ROOT, "data", "site", "share.json");
export const SHARE = "share.jpg";
export const SHARE_SIZE = { width: 1200, height: 630, most: 200_000 };
/** The site's root files, written into each release and put at the site's root with the pointer (--release). */
export const ROOT_FILES = ["robots.txt", "sitemap.xml", "llms.txt"];
export const FONTS_SHEET = "vendor/fonts/fonts.css";
export const threeLocal = (version) => `./vendor/three/${version}/${THREE_FILES[0]}`;
const THREE_ADDRESS = /https:\/\/cdnjs\.cloudflare\.com\/ajax\/libs\/three\.js\/([0-9][0-9a-z.-]*)\//g;
const FONTS_LINK = /<link rel="stylesheet" href="(https:\/\/fonts\.googleapis\.com\/css2\?[^"]*)">/g;
const OUTSIDE_FONTS = /https:\/\/fonts\.(?:googleapis|gstatic)\.com/g;
const STAGING_OWN = /^upload-\d+\.json$/;
// What the export publishes beside the page (tools/export_page.mjs and lib/build_page.mjs), by the path it stands at.
const PUBLISHED = [
  /^runs\/[a-z0-9][a-z0-9._-]*\.json$/,
  /^proteins\/[a-z0-9][a-z0-9_-]*\/(?:shelves|names|members-\d+|unit-evidence)\.json$/,
  // The published structures the protein atlas's units stand in, one file for them all (tools/shape_units.py).
  /^proteins\/units\/shapes\.json$/,
  /^machines\/[a-z0-9][a-z0-9_-]*\.[a-z0-9][a-z0-9_-]*\.json$/,
  // The machines' shapes, in the packs the export publishes them in (lib/build_page.mjs, shapePacks), and not one file a
  // machine: those are the tree's, and no export since 13 December 2026 publishes them.
  SHAPE_PACK,
  /^catalogue\/[a-z0-9][a-z0-9_-]*\.json$/,
  // The Laws library's Lean claims, which the export publishes beside the page (lib/build_page.mjs, claimsFiles): the
  // one file, by its name; nothing else stands under laws/.
  /^laws\/claims\.json$/,
  /^models\/[a-z0-9-]+\/[a-z0-9_.-]+\.json$/,
  /^cards\.json$/,
  /^cards\.details\.json$/,
  /^stills\/[a-z0-9][a-z0-9._-]*\.(?:jpg|jpeg|png|webp)$/,
];
/** Whether a path beside the page is one the site takes. */
export const isPublished = (path) => PUBLISHED.some((pattern) => pattern.test(path));
const ID = /^[a-z0-9][a-z0-9.-]{0,63}$/;
/**
 * The files worth a compressed copy: HTML, JSON, JavaScript and CSS, and a replay package's binary resources (.bin), not
 * pictures or fonts, which are compressed already. A copy is sent with its Content-Encoding, so the browser hands the page
 * the file's own bytes: a package's resource arrives as the bytes the reader holds to its digest, compressed or not.
 */
export const COMPRESSIBLE = /\.(?:html|json|js|mjs|css|bin)$/;
/** What a server compresses as it sends where no copy stands beside a file (text; deploy/caddy/site.caddy, `encode gzip`). */
export const TEXTUAL = /\.(?:html|json|js|mjs|css)$/;

/**
 * The content policy the site's server sends with every page (deploy/caddy/site.caddy holds the same line, and the
 * test holds the two equal). It allows the site's own resources and Plausible's tracker and event endpoint.
 * Other sites may frame the viewer. Inline scripts are allowed, because the page is one document with its script inside it; each release's
 * inline scripts are named by their hashes in its release.json, for a policy that allows only those.
 */
export function sitePolicy({ unlisted = false } = {}) {
  return [
    "default-src 'none'",
    // An unlisted experiment's page holds no analytics script, and its policy allows none (deploy/caddy/site.caddy, its route).
    unlisted ? "script-src 'self' 'unsafe-inline'" : `script-src 'self' 'unsafe-inline' ${PLAUSIBLE_SCRIPT}`,
    "style-src 'self' 'unsafe-inline'",
    "font-src 'self'",
    "img-src 'self' data: blob:",
    unlisted ? "connect-src 'self'" : `connect-src 'self' ${PLAUSIBLE_EVENT}`,
    "worker-src 'self' blob:",
    "base-uri 'self'",
  ].join("; ");
}

/** An unlisted experiment's page in a release, its pointer at the site's root (a hidden name: served by its route alone), and its words to robots. */
export const UNLISTED_PAGE = "unlisted.html";
export const UNLISTED_POINTER = ".unlisted.html";
export const UNLISTED_ROBOTS = "noindex, nofollow";

/** The content type a file is served with, by its name. */
export function contentType(name) {
  const ext = path.extname(name).toLowerCase();
  return (
    { ".html": "text/html; charset=utf-8", ".json": "application/json", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css; charset=utf-8", ".woff2": "font/woff2", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".txt": "text/plain; charset=utf-8", ".xml": "application/xml; charset=utf-8" }[ext] ||
    (path.basename(name) === "LICENSE" ? "text/plain; charset=utf-8" : "application/octet-stream")
  );
}

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
const count = (text, pattern) => (text.match(pattern) || []).length;
const escapeRegExp = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const fail = (message) => {
  throw Object.assign(new Error(message), { refused: true });
};

/** Every regular file under `folder`, as paths relative to it with "/"; a link or anything else that is not a file is refused. */
async function filesUnder(folder, prefix = "") {
  const found = [];
  for (const entry of (await readdir(path.join(folder, prefix), { withFileTypes: true })).sort((a, b) => (a.name < b.name ? -1 : 1))) {
    const name = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) found.push(...(await filesUnder(folder, name)));
    else if (entry.isFile()) found.push(name);
    else fail(`${name} is neither a file nor a folder (a link?): a release holds files only`);
  }
  return found;
}

/** The families and weights a Google Fonts css2 address asks for: [{ family, weights: [400, …] }]; a style it cannot serve is refused. */
export function fontsAsked(address) {
  const asked = [];
  for (const spec of new URL(address).searchParams.getAll("family")) {
    const [family, axes = ""] = spec.split(":");
    if (axes && !/^wght@\d+(?:;\d+)*$/.test(axes)) fail(`the page asks Google Fonts for ${spec}: only upright weights (wght@…) are served by the site's sheet`);
    asked.push({ family, weights: axes ? axes.slice(5).split(";").map(Number) : [400] });
  }
  if (!asked.length) fail("the page's Google Fonts link names no family");
  return asked;
}

/** The faces a sheet of @font-face rules declares: [{ family, style, from, to, files: [relative address] }]. */
export function fontFaces(css) {
  const faces = [];
  for (const [, body] of css.matchAll(/@font-face\s*\{([^}]*)\}/g)) {
    const family = /font-family:\s*"([^"]+)"/.exec(body)?.[1];
    const weight = /font-weight:\s*(\d+)(?:\s+(\d+))?/.exec(body);
    const style = /font-style:\s*([a-z]+)/.exec(body)?.[1] || "normal";
    const files = [...body.matchAll(/url\("([^"]+)"\)/g)].map((match) => match[1]);
    if (!family || !weight || !files.length) fail(`a rule of the fonts' sheet names no family, weight or file: ${body.trim().slice(0, 120)}`);
    faces.push({ family, style, from: Number(weight[1]), to: Number(weight[2] || weight[1]), files });
  }
  return faces;
}

/**
 * The page as the site serves it, before its document is wrapped around it: every occurrence of three.js's cdnjs address
 * rewritten to the site's own copy, and the Google Fonts link to the site's sheet. Each is counted, and the page is
 * refused where a count is not what it must be: the address of three.js must stand exactly as often as the page's module
 * script imports it (one occurrence missed would load a second copy of three.js), and the fonts' address exactly once,
 * in its link. `three` and `fonts` are the addresses written: since the store (section 12), three.js's file object and
 * the sheet in the fonts' folder object, each an absolute path on the site (a module's import and a sheet's link are
 * the page's own, and the files block does not reach them); a release's own folder (threeLocal, FONTS_SHEET) unless given.
 * three.js comes in several files (THREE_FILES): `three` is then the list of their addresses, in that order, and each is counted alone.
 * Returns { text, three: { version, files: [{ from, to, count }] }, fonts: { from, to, count, asked } }.
 */
export function rewritePage(content, { faces = null, three = null, fonts = null } = {}) {
  const versions = new Set([...content.matchAll(THREE_ADDRESS)].map((match) => match[1]));
  if (versions.size !== 1) fail(versions.size ? `the page names three.js at more than one version (${[...versions].join(", ")})` : "the page names no three.js on cdnjs");
  const version = [...versions][0];
  const to = three ?? threeBeside(threeLocal(version));
  const files = threeBeside(`https://cdnjs.cloudflare.com/ajax/libs/three.js/${version}/${THREE_FILES[0]}`).map((from, k) => ({ from, to: to[k], count: count(content, new RegExp(escapeRegExp(from), "g")) }));
  const sheetAt = fonts ?? FONTS_SHEET;
  const modules = [...content.matchAll(/<script type="module">([\s\S]*?)<\/script>/g)].map((match) => match[1]);
  for (const { from, to: at, count: found } of files) {
    const imports = modules.reduce((sum, code) => sum + count(code, new RegExp(`(?:\\bfrom\\s*|\\bimport\\s*\\(\\s*|\\bimport\\s+)(["'])${escapeRegExp(from)}\\1`, "g")), 0);
    if (!imports) fail(`the page's module script does not import three.js from its cdnjs address (${path.posix.basename(from)})`);
    if (found !== imports) fail(`the page names three.js's address ${found} times, and its module script imports it ${imports} times: every occurrence must be an import, or the page could load two copies of three.js`);
    if (content.includes(at)) fail(`the page already names ${at}`);
  }
  const elsewhere = count(content, /cdnjs\.cloudflare\.com/g) - files.reduce((sum, file) => sum + file.count, 0);
  if (elsewhere) fail(`the page names cdnjs ${elsewhere} more times, for something other than three.js ${version}`);

  const links = [...content.matchAll(FONTS_LINK)];
  const outside = count(content, OUTSIDE_FONTS);
  if (links.length !== 1 || outside !== 1) fail(`the page names Google Fonts ${outside} times and links its style sheet ${links.length} times: one link, and no other mention, is what the site's staging rewrites`);
  const fontsFrom = links[0][1];
  const asked = fontsAsked(fontsFrom);
  if (faces) {
    for (const { family, weights } of asked) {
      for (const weight of weights) {
        if (!faces.some((face) => face.family === family && face.style === "normal" && face.from <= weight && weight <= face.to)) fail(`the page asks for ${family} at ${weight}, and the site's fonts hold no such face`);
      }
    }
  }
  let text = files.reduce((so, file) => so.replaceAll(file.from, file.to), content);
  text = text.replace(links[0][0], `<link rel="stylesheet" href="${sheetAt}">`);
  // What was rewritten is all that changed, and nothing of the two other parties is left.
  if (count(text, /cdnjs\.cloudflare\.com/g) || count(text, OUTSIDE_FONTS)) fail("an address of cdnjs or Google Fonts is left after the rewrites");
  if (files.some((file) => count(text, new RegExp(escapeRegExp(file.to), "g")) !== file.count)) fail("the release's address of three.js does not stand where cdnjs's stood");
  if (files.reduce((so, file) => so.replaceAll(file.to, file.from), text).replace(`<link rel="stylesheet" href="${sheetAt}">`, links[0][0]) !== content) fail("undoing the two rewrites does not give back the staged page");
  return { text, three: { version, files }, fonts: { from: fontsFrom, to: sheetAt, count: 1, asked } };
}

/** The names of the page's own script and scene as file objects of the store (section 12). */
export const SCRIPT_NAME = "viewer.js";
export const SCENE_NAME = "scene.json";

/**
 * The page as a shell (section 12): its module script and its scene taken out of it, each to be a file object of the
 * store, the script named by `<script type="module" src="…">` and the scene by the viewer's element's `src`, which the
 * viewer reads where its element holds no scene (src/ui/viewer.js, loadScene). The page must hold exactly one module
 * script, one viewer's element and in it one JSON block (its scene), or it is refused. Returns { script, scene,
 * shell(scriptAt, sceneAt) }: the code and the scene's text as they stood, and the shell that names them at their
 * addresses, held to give back the page when they are put back.
 */
export function shellParts(text) {
  const modules = [...text.matchAll(/<script type="module">([\s\S]*?)<\/script>/g)];
  if (modules.length !== 1) fail(`the page holds ${modules.length} module scripts: one is what the site's staging writes to the store as ${SCRIPT_NAME}`);
  const viewers = [...text.matchAll(/<cells-viewer([^>]*)>([\s\S]*?)<\/cells-viewer>/g)];
  if (viewers.length !== 1) fail(`the page holds ${viewers.length} viewer's elements: one is what the site's staging gives its scene by address`);
  const [whole, attributes, inner] = viewers[0];
  if (/\ssrc\s*=/.test(attributes)) fail("the page's viewer's element already names a scene by its address (src)");
  const blocks = [...inner.matchAll(/<script type="application\/json">([\s\S]*?)<\/script>/g)];
  if (blocks.length !== 1) fail(`the page's viewer's element holds ${blocks.length} JSON blocks: one, its scene, is what the site's staging writes to the store as ${SCENE_NAME}`);
  const shell = (scriptAt, sceneAt) => {
    const element = `<cells-viewer${attributes} src="${sceneAt}">${inner.replace(blocks[0][0], () => "")}</cells-viewer>`;
    const page = text.replace(modules[0][0], () => `<script type="module" src="${scriptAt}"></script>`).replace(whole, () => element);
    if (page.replace(`<script type="module" src="${scriptAt}"></script>`, () => modules[0][0]).replace(element, () => whole) !== text) fail("putting the script and the scene back into the shell does not give back the page");
    return page;
  };
  return { script: modules[0][1], scene: blocks[0][1], shell };
}

/**
 * The host profile a release's pages carry (src/core/host.js reads it). `packages`: where the release holds the play
 * packages it carries, relative to its page (`packages/`), named only where it carries some: the page then lists and
 * plays those alone, and is no local page for it.
 */
export const hostProfileOf = (id, { packages = null, kind = null } = {}) => ({ format: HOST_FORMAT, release: id, links: "query", api: null, ...(packages ? { packages } : {}), ...(kind ? { kind } : {}) });

const escapeHtml = (text) => String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
/** A view's address on the site, as the page reads it (the query: `lens=`). */
export const viewAddress = (id) => `${SITE}?lens=${encodeURIComponent(id)}`;
/** A play package's address on the site, as the page reads it (`package=`, in the Experiments view). */
export const packageAddress = (id) => `${SITE}?lens=experiments&package=${encodeURIComponent(id)}`;

/** The scene a page carries: its first JSON block inside the viewer's element, or null. */
function sceneIn(content) {
  try {
    return JSON.parse(/<cells-viewer[^>]*>[\s\S]*?<script type="application\/json">([\s\S]*?)<\/script>/.exec(content)?.[1] || "null");
  } catch {
    return null;
  }
}

/**
 * The words the site says, read from the staged page itself, each counted: the About words its scene carries (which must be
 * the tracked data/site/about.json), its views' ids and names as its script lists them (`LENSES`, once, holding every view
 * the words name), and the map's own record (its revision, date and source base). Returns { about, raw, views, meta }.
 */
export function pageWords(content, { tracked = TRACKED } = {}) {
  const scene = sceneIn(content);
  if (!scene) fail("the staged page carries no scene that can be read");
  if (!scene.about) fail("the staged page carries no About words (data/site/about.json, in its scene as `about`): stage a page exported with them");
  if (JSON.stringify(scene.about) !== JSON.stringify(tracked)) fail("the staged page's About words are not data/site/about.json as it stands: stage a page built from these words, or the site would say other words than its page");
  const about = aboutOf(scene);
  if (!about || !about.title || !about.description || !about.lead.length) fail(`the staged page's About words are not whole ${tracked.format}`);
  const lists = content.split("LENSES = [").length - 1;
  if (lists !== 1) fail(`the page's script lists its views ${lists} times (LENSES): once is what the staging reads`);
  const list = content.slice(content.indexOf("LENSES = ["), content.indexOf("\n];", content.indexOf("LENSES = [")));
  const views = [...list.matchAll(/\{ id: "([a-z]+)", label: "([^"]+)"/g)].map((match) => ({ id: match[1], label: match[2] }));
  for (const view of about.views) if (!views.some((item) => item.id === view.id)) fail(`the About words name the view ${view.id}, and the page's script lists no such view`);
  const meta = scene.meta || {};
  const licence = licenceUrl(about, meta);
  if (about.source.licence && !licence) fail(`the page's scene gives no source base inside ${about.source.url}: its licence cannot be linked at the map's revision`);
  const loading = /<p class="boot" id="cells-boot">([^<]+)<\/p>/.exec(content)?.[1]?.trim();
  if (!loading) fail("the page says nothing while it loads (its #cells-boot): the cover's words for a screen reader are the page's own");
  return { about, raw: scene.about, views: views.filter((view) => about.views.some((item) => item.id === view.id)), meta, licence, colours: pageColours(content), loading };
}

/**
 * The colours of the page's first paint, read from the page's own sheet (src/page.css: the first style that sets the
 * page's tokens, in a staged page or in a release's page alike): light (its :root) and dark (its :root[data-theme="dark"]).
 */
export const COLOUR_TOKENS = ["bg", "fg", "muted", "accent"];
export function pageColours(content) {
  const sheet = [...content.matchAll(/<style>([\s\S]*?)<\/style>/g)].map((match) => match[1]).find((text) => text.includes("--bg:")) || "";
  const block = (selector) => {
    const at = sheet.indexOf(`${selector} {`);
    return at < 0 ? "" : sheet.slice(at, sheet.indexOf("}", at));
  };
  const read = (text) => Object.fromEntries(COLOUR_TOKENS.map((token) => [token, new RegExp(`--${token}:\\s*(#[0-9a-f]{6})\\s*;`, "i").exec(text)?.[1]?.toLowerCase() || null]));
  const colours = { light: read(block(":root")), dark: read(block(':root[data-theme="dark"]')) };
  const lacking = Object.entries(colours).flatMap(([theme, values]) => COLOUR_TOKENS.filter((token) => !values[token]).map((token) => `${theme} --${token}`));
  if (lacking.length) fail(`the page's own sheet gives no ${lacking.join(", ")}: the site's first paint is in the page's own colours`);
  return colours;
}

/** The width and height a JPEG states in its frame header; null where the bytes are not a JPEG. */
export function jpegSize(bytes) {
  if (!(bytes?.length > 4) || bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  for (let at = 2; at + 9 < bytes.length; ) {
    if (bytes[at] !== 0xff) return null;
    const marker = bytes[at + 1], length = bytes.readUInt16BE(at + 2);
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) return { width: bytes.readUInt16BE(at + 7), height: bytes.readUInt16BE(at + 5) };
    at += 2 + length;
  }
  return null;
}

/** The share picture and its record, as the tracked files hold them: a JPEG of 1200 by 630 within 200 kB, with words that say what it shows. */
export async function sharePicture({ file = SHARE_FILE, record = SHARE_RECORD } = {}) {
  const bytes = await readFile(file).catch(() => null);
  if (!bytes) fail(`the share picture ${path.relative(ROOT, file)} is not there`);
  const size = jpegSize(bytes);
  if (!size || size.width !== SHARE_SIZE.width || size.height !== SHARE_SIZE.height) fail(`the share picture is not a JPEG of ${SHARE_SIZE.width} by ${SHARE_SIZE.height}${size ? ` (it is ${size.width} by ${size.height})` : ""}`);
  if (bytes.length > SHARE_SIZE.most) fail(`the share picture is ${bytes.length} bytes, more than ${SHARE_SIZE.most}`);
  let said;
  try {
    said = JSON.parse(await readFile(record, "utf8"));
  } catch {
    fail(`the share picture's record ${path.relative(ROOT, record)} cannot be read`);
  }
  if (said.sha256 !== sha256(bytes) || !/\S/.test(said.alt || "")) fail("the share picture's record does not name this picture (its SHA-256), or says nothing of what it shows (alt)");
  return { bytes, ...size, alt: said.alt.trim(), sha256: said.sha256 };
}

/**
 * The structured data of the site and of its source code (schema.org, as JSON-LD). The one name of anyone in it is the
 * credit's organisation (data/site/about.json, `credit`): the site's publisher and the source code's author, by name alone.
 */
export function structuredData(words) {
  const { about } = words;
  const by = about.credit?.organisation ? { "@type": "Organization", name: about.credit.organisation } : null;
  const graph = [
    { "@type": "WebSite", name: about.name, url: SITE, description: about.description, inLanguage: "en", ...(by ? { publisher: by } : {}) },
    { "@type": "SoftwareSourceCode", name: about.name, description: about.lead[0], codeRepository: about.source.url, url: about.source.url, ...(words.licence ? { license: words.licence } : {}), ...(by ? { author: by } : {}) },
  ];
  return { "@context": "https://schema.org", "@graph": graph };
}

/** How long the cover waits for the page before it lets the About words through, without script (seconds). */
export const COVER_WAIT = 20;

/**
 * The look of the text without script and of the cover, in the page's own colours (pageColours) from the first paint:
 * light, or dark where the visitor's system asks for it, and as the page's own sheet has it where a host names a theme
 * on the root (data-theme). The text is hidden (not seen, not reached by the keyboard) while the cover stands; the cover
 * holds the page's background and one big ring in its accent (a sixth of the window's shorter side, between 96 and 160 px:
 * the owner asked for a big one on 20 November 2026), which turns (a slow fade where less motion is asked for). After
 * COVER_WAIT seconds the cover goes and the text stands, by the sheet alone; the page puts both away once it has drawn.
 */
export function siteStyle({ light, dark }) {
  const tokens = (values) => `--site-bg:${values.bg};--site-fg:${values.fg};--site-muted:${values.muted};--site-accent:${values.accent};--site-track:${values.accent}33`;
  const T = `#${TEXT_ELEMENT}`, C = `#${COVER_ELEMENT}`;
  return [
    `:root{${tokens(light)}}`,
    `@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){${tokens(dark)};color-scheme:dark}}`,
    `:root[data-theme="dark"]{${tokens(dark)};color-scheme:dark}`,
    `body{background:var(--site-bg);color:var(--site-fg)}`,
    `${T}{position:fixed;top:0;right:0;bottom:0;left:0;z-index:10;overflow:auto;box-sizing:border-box;padding:28px max(20px,env(safe-area-inset-right,0px)) 48px max(20px,env(safe-area-inset-left,0px));background:var(--site-bg);color:var(--site-fg);font:15px/1.55 var(--font-body,system-ui,-apple-system,"Segoe UI",sans-serif);visibility:hidden;animation:cells-site-through 0s ${COVER_WAIT}s forwards}`,
    `${T}>*{max-width:42rem;margin:0 auto 12px}${T} h1{font:700 30px/1.2 var(--font-display,system-ui,sans-serif);margin-bottom:14px}${T} h2{font:600 13px/1.3 var(--font-display,system-ui,sans-serif);letter-spacing:.07em;text-transform:uppercase;color:var(--site-muted);margin-top:28px;margin-bottom:8px}${T} ul{padding-left:1.2em}${T} li{margin-bottom:8px}${T} a{color:var(--site-accent)}${T} .lead{font-size:17px}${T} .quiet{color:var(--site-muted)}`,
    `${C}{position:fixed;top:0;right:0;bottom:0;left:0;z-index:11;display:grid;place-items:center;background:var(--site-bg);animation:cells-site-gone 0s ${COVER_WAIT}s forwards}`,
    `${C} .cells-ring{box-sizing:border-box;width:clamp(96px,16vmin,160px);height:clamp(96px,16vmin,160px);border-radius:50%;border:clamp(8px,1.3vmin,13px) solid var(--site-track);border-top-color:var(--site-accent);animation:cells-site-turn 1.1s linear infinite}`,
    `${C} .cells-words{position:absolute;width:1px;height:1px;margin:-1px;padding:0;overflow:hidden;clip:rect(0 0 0 0);clip-path:inset(50%);white-space:nowrap;border:0}`,
    `@media (prefers-reduced-motion:reduce){${C} .cells-ring{border-color:var(--site-accent);animation:cells-site-fade 2.4s ease-in-out infinite alternate}}`,
    `@keyframes cells-site-turn{to{transform:rotate(360deg)}}@keyframes cells-site-fade{to{opacity:.35}}`,
    `@keyframes cells-site-through{to{visibility:visible}}@keyframes cells-site-gone{to{visibility:hidden}}`,
  ].join("");
}

/** What a reader with no script gets in place of the cover (a style inside <noscript>, read only where script is off): the text at once, no cover. */
export const NOSCRIPT_STYLE = `#${TEXT_ELEMENT}{visibility:visible;animation:none}#${COVER_ELEMENT}{display:none}`;

/**
 * The files no picture is drawn without, named in the head for the browser to ask for at once: the page's script, three.js's own and
 * the scene. Else each is found by the one before it: three.js once the script is read, the scene once both run. Each is
 * asked for as the page then asks for it, so that the browser hands the page the copy it has and fetches none twice: a module by
 * `modulepreload`, and the scene as the viewer fetches it (src/ui/viewer.js, loadScene: the `fetch` of a page to its own site, which a browser
 * takes for the same only with `crossorigin`).
 */
export const firstFiles = ({ script, three, scene }) => `${[script, ...three].map((at) => `<link rel="modulepreload" href="${at}">`).join("")}<link rel="preload" as="fetch" crossorigin="anonymous" href="${scene}">`;

/**
 * What the site's staging puts in a page's head, in this order; the root page has its base address first. `files`: the
 * files block's entries (filesBlock), written directly after the host profile, where the release has a store. `first`: the
 * addresses of the files asked for at once (firstFiles).
 */
export function siteHead(id, words, { root = false, share, packages = null, files = null, first = null } = {}) {
  const { about } = words;
  const profile = JSON.stringify(hostProfileOf(id, { packages }));
  const meta = (key, name, value) => `<meta ${key}="${name}" content="${escapeHtml(value)}">`;
  const image = `${SITE}r/${id}/${SHARE}`;
  const data = JSON.stringify(structuredData(words)).replaceAll("<", "\\u003c");
  return [
    root ? `<base href="/r/${id}/">` : "",
    root ? PLAUSIBLE_HEAD : "",
    `<title>${escapeHtml(about.title)}</title>`,
    meta("name", "description", about.description),
    `<link rel="canonical" href="${SITE}">`,
    first ? firstFiles(first) : "",
    // A link's preview: the title, the description, the address and the picture; no words over the picture.
    meta("property", "og:type", "website"),
    meta("property", "og:site_name", about.name),
    meta("property", "og:title", about.title),
    meta("property", "og:description", about.description),
    meta("property", "og:url", SITE),
    meta("property", "og:image", image),
    meta("property", "og:image:type", "image/jpeg"),
    meta("property", "og:image:width", String(share.width)),
    meta("property", "og:image:height", String(share.height)),
    meta("property", "og:image:alt", share.alt),
    meta("name", "twitter:card", "summary_large_image"),
    `<script type="application/ld+json">${data}</script>`,
    `<style>${siteStyle(words.colours)}</style>`,
    `<noscript><style>${NOSCRIPT_STYLE}</style></noscript>`,
    `<script type="application/json" id="cells-host">${profile}</script>`,
    files ? filesBlock(files) : "",
  ].join("");
}

/** A link out of the site, in a new tab (as the page's own: src/ui/about.js). */
const away = (url, words) => `<a href="${escapeHtml(url)}" target="${NEW_TAB.target}" rel="${NEW_TAB.rel}">${escapeHtml(words)}</a>`;

/** The text a reader with no script gets: the About words as HTML, ahead of the page, put away by the page once it has drawn. */
export function siteText(id, words) {
  const { about, views, meta } = words;
  const facts = pageFacts(meta, { release: id }, formatDate);
  const extra = [...about.links, ...(about.contact ? [about.contact] : [])];
  return [
    `<section id="${TEXT_ELEMENT}" aria-labelledby="${TEXT_ELEMENT}-title">`,
    `<h1 id="${TEXT_ELEMENT}-title">${escapeHtml(about.name)}</h1>`,
    ...about.lead.map((words_, k) => `<p${k ? "" : ' class="lead"'}>${escapeHtml(words_)}</p>`),
    // The source code in a new tab, as the page's About has it (its licence is not linked there).
    `<p>${away(about.source.url, about.source.label)}</p>`,
    about.credit ? `<p>${escapeHtml(about.credit.text)}</p>` : "",
    extra.length ? `<ul>${extra.map((link) => `<li>${/^mailto:/.test(link.url) ? `<a href="${escapeHtml(link.url)}">${escapeHtml(link.label)}</a>` : away(link.url, link.label)}</li>`).join("")}</ul>` : "",
    `<h2>Views</h2>`,
    `<ul>${views.map((view) => `<li><a href="${viewAddress(view.id)}">${escapeHtml(view.label)}</a>: ${escapeHtml(about.views.find((item) => item.id === view.id).text)}</li>`).join("")}</ul>`,
    about.reading.length ? `<h2>How to read it</h2>${about.reading.map((words_) => `<p>${escapeHtml(words_)}</p>`).join("")}` : "",
    facts.length ? `<h2>This page</h2><p class="quiet">${facts.map(([label, value]) => `${escapeHtml(label)}: ${escapeHtml(value)}`).join(". ")}. <a href="${SITE}llms.txt">llms.txt</a> · <a href="${SITE}r/${id}/release.json">release.json</a></p>` : "",
    `</section>`,
  ].join("");
}

/**
 * What a visitor with script sees while the page loads (siteStyle): the page's background and one ring in its middle, and
 * a status that says in the page's own words (its #cells-boot) that the 3D map is loading. No word of the About text.
 */
export const siteCover = (words) =>
  `<div id="${COVER_ELEMENT}" role="status" aria-labelledby="${COVER_ELEMENT}-words"><div class="cells-ring" aria-hidden="true"></div><span class="cells-words" id="${COVER_ELEMENT}-words">${escapeHtml(words.loading)}</span></div>`;

/**
 * What an unlisted experiment's page puts in its head: the release's folder as its base (as the root page's), a request
 * not to be indexed or followed and to send no referrer, a title, the style of the text and the cover, and the host
 * profile of the kind "unlisted". No analytics script, no canonical address, no link preview and no structured data: it
 * is no page of the public site, and nothing on it is for a search engine or a preview.
 */
export function unlistedHead(id, words, { files = null, first = null } = {}) {
  return [
    `<base href="/r/${id}/">`,
    `<meta name="robots" content="${UNLISTED_ROBOTS}">`,
    `<meta name="referrer" content="no-referrer">`,
    `<title>${escapeHtml(`${words.about.name}: an unlisted experiment`)}</title>`,
    first ? firstFiles(first) : "", // after `no-referrer`: else what is asked for here would say by which page, and this page's address is its secret
    `<style>${siteStyle(words.colours)}</style>`,
    `<noscript><style>${NOSCRIPT_STYLE}</style></noscript>`,
    `<script type="application/json" id="cells-host">${JSON.stringify(hostProfileOf(id, { kind: "unlisted" }))}</script>`,
    files ? filesBlock(files) : "",
  ].join("");
}

/** The release's unlisted experiment's page (unlisted.html), from the rewritten page; its files block names no package. */
export const unlistedPage = (text, id, words, { files = null, first = null } = {}) => wrap(text, { lang: "en", head: unlistedHead(id, words, { files, first }), before: `${siteText(id, words)}\n${siteCover(words)}` });

/** The release's page (index.html) or its root page (root.html), from the rewritten page. */
export const sitePage = (text, id, words, { root = false, share, packages = null, files = null, first = null } = {}) => wrap(text, { lang: "en", head: siteHead(id, words, { root, share, packages, files, first }), before: `${siteText(id, words)}\n${siteCover(words)}` });

/** robots.txt: every reader may read everything (the release folders under /r/ hold the page's own files), and where the sitemap is. */
export const robotsText = (id) => `# The site of the Cells viewer, release ${id} (written by tools/stage_site.mjs). Every reader may read everything:\n# the page's own files stand under /r/.\nUser-agent: *\nAllow: /\n\nSitemap: ${SITE}sitemap.xml\n`;

/** sitemap.xml: the root, the one page the site has, as of the release's day. */
export const sitemapText = (date) => `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n  <url><loc>${SITE}</loc><lastmod>${date}</lastmod></url>\n</urlset>\n`;

/**
 * llms.txt: the site for an agent, in plain Markdown (the llms.txt form: a title, a summary, then sections of links): the
 * About words, the views, the Experiments view's cards as this release's cards.json has them (each title, its level where
 * the file states one, what it found, its verdicts), the release's files by format, the contracts of the formats in the
 * repository, and the source. `files`: the release's files with their formats; `schemas`: the contracts' file names.
 * `packages`: the play packages the release carries (sitePackages), each with its address, its own words, its terms and
 * its manifest, as the cards are said; their files are said by format with the rest. A package carried and not listed
 * (`listed` false) is named nowhere here, nor are its files: release.json lists them, as it lists every file.
 * `addresses`: where a file the release holds in the store stands (by the path the release held it at, its address on the
 * site), so that every file is named at its address as it now is; a file not in it is the release's own.
 */
export function llmsText(id, words, { cards = null, files = [], schemas = [], packages = null, addresses = null } = {}) {
  const { about, views, meta } = words;
  const md = (text) => String(text).replace(/\s+/g, " ").trim();
  const at = (name) => (addresses?.has(name) ? `${SITE}${addresses.get(name).slice(1)}` : `${SITE}r/${id}/${name}`);
  const lines = [`# ${about.name}`, "", `> ${md(about.description)}`, "", ...about.lead.flatMap((words_) => [md(words_), ""]), ...about.reading.flatMap((words_) => [md(words_), ""])];
  if (about.credit) lines.push(md(about.credit.text), "");
  for (const [label, value] of pageFacts(meta, { release: id }, formatDate)) lines.push(`- ${label}: ${value}`);
  lines.push(`- Address: ${SITE} (the views below are addresses of it)`, "");
  lines.push("## Views", "", ...views.map((view) => `- [${view.label}](${viewAddress(view.id)}): ${md(about.views.find((item) => item.id === view.id).text)}`), "");
  if (cards) {
    const whole = files.some((file) => file.path === "cards.details.json") ? ` Each card whole (its standing's sources, the record's items, the rows' references) is in [cards.details.json](${at("cards.details.json")}).` : "";
    lines.push("## Experiments", "", `The ${views.find((view) => view.id === "experiments")?.label || "Experiments"} view's cards, band by band, as this release's [cards.json](${at("cards.json")}) has them: each card's title, its level from the Engine map where the file states one, what it found, and its verdicts.${whole}`, "");
    for (const band of landingOf(cards).bands) {
      lines.push(`### ${md(band.label)}`, "");
      if (band.says) lines.push(md(band.says), "");
      for (const card of band.cards) {
        const level = levelOf(card), answer = answerOf(card), first = standingWords(card).first;
        const verdicts = verdictsOf(card).map((verdict) => [verdict.passed === null ? null : verdict.passed ? "passed" : "failed", verdict.count, verdict.day ? formatDate(verdict.day) : null].filter(Boolean).join(", ")).filter(Boolean);
        const parts = [`Level: ${level ? level.label : "none stated"}`, first ? md(first).replace(/\.$/, "") : null, answer ? `Found: ${md(answer.label)}` : null, verdicts.length ? `${verdicts.length === 1 ? "Verdict" : "Verdicts"}: ${verdicts.join("; ")}` : null].filter(Boolean);
        lines.push(`- ${md(card.title || card.id)}. ${parts.join(". ")}.`);
      }
      lines.push("");
    }
  }
  const shown = (packages ?? []).filter((pack) => pack.listed !== false), kept = (packages ?? []).filter((pack) => pack.listed === false);
  if (shown.length) {
    lines.push("## Replay packages", "", `The play packages of the spatial replay this release carries, each opened in 3D in the ${views.find((view) => view.id === "experiments")?.label || "Experiments"} view at its address, every file of it checked by the page as it plays; [${PACKAGES_FOLDER}/index.json](${at(`${PACKAGES_FOLDER}/index.json`)}) lists them. Each is as its own manifest states it: its title, whether it is an example, and its terms.`, "");
    for (const pack of shown) {
      const parts = [pack.example ? `An example: ${md(pack.example).replace(/\.$/, "")}` : null, `Terms: ${md(pack.licence)}, marked ${pack.visibility}`, `Its manifest: [${PACKAGES_FOLDER}/${pack.id}/${MANIFEST_FILE}](${at(`${PACKAGES_FOLDER}/${pack.id}/${MANIFEST_FILE}`)})`, `${pack.files.length} files, ${pack.bytes.toLocaleString("en-US")} bytes`].filter(Boolean);
      lines.push(`- [${md(pack.title)}](${packageAddress(pack.id)}). ${parts.join(". ")}.`);
    }
    lines.push("");
  }
  // The files, by their format: a few listed by name; many counted, each in release.json.
  const byFormat = new Map(), apart = (name) => kept.some((pack) => name.startsWith(`${PACKAGES_FOLDER}/${pack.id}/`));
  for (const file of files) if (file.format && file.path !== "release.json" && !apart(file.path)) byFormat.set(file.format, [...(byFormat.get(file.format) || []), file.path]);
  const shared = files.some((file) => addresses?.has(file.path));
  lines.push("## Data", "", `This release's files, by format. [release.json](${at("release.json")}) (${RELEASE_FORMAT}) lists every one, with its bytes, SHA-256 and format${shared ? `, those it shares with other releases in the site's store (${SITE}${STORE_ADDRESS.slice(1)}) each at its address there, which is made of its content` : ""}.${kept.length ? " The files of a package it carries and does not list are left out here, and listed there with the rest." : ""}`, "");
  for (const [format, paths] of [...byFormat].sort((a, b) => a[0].localeCompare(b[0]))) {
    const folders = [...new Set(paths.map((name) => (name.includes("/") ? `${name.slice(0, name.indexOf("/"))}/` : name)))].join(", ");
    lines.push(paths.length <= 12 ? `- ${format}: ${paths.map((name) => `[${name}](${at(name)})`).join(", ")}` : `- ${format}: ${paths.length} files under ${folders}, each in release.json`);
  }
  lines.push("");
  const own = meta.own_source_base_url && /\/blob\/[^/]+\/$/.test(meta.own_source_base_url) ? meta.own_source_base_url : null;
  if (own && schemas.length) {
    lines.push("## Contracts", "", `What each format holds, one page each, under [schema/](${own.replace("/blob/", "/tree/")}visualizer/schema) in the repository:`, "", ...schemas.map((name) => `- [${name}](${own}visualizer/schema/${name})`), "");
  }
  lines.push("## Source", "", `- [${about.source.label}](${about.source.url})${about.source.licence ? `, under the ${about.source.licence.name} licence` : ""}`);
  for (const link of [...about.links, ...(about.contact ? [about.contact] : [])]) lines.push(`- [${md(link.label)}](${link.url})`);
  return `${lines.join("\n")}\n`;
}

/** The SHA-256 of each inline script a page runs (not its JSON blocks), as a content policy names them. */
export function inlineScripts(html) {
  const found = [];
  for (const [, attributes = "", code] of html.matchAll(/<script(\s[^>]*)?>([\s\S]*?)<\/script>/g)) {
    if (/(^|\s)src\s*=/i.test(attributes)) continue;
    const type = /type="([^"]+)"/.exec(attributes)?.[1] || "";
    if (type && type !== "module" && type !== "text/javascript") continue;
    found.push({ type: type === "module" ? "module" : "classic", bytes: Buffer.byteLength(code), csp: `'sha256-${createHash("sha256").update(code).digest("base64")}'` });
  }
  return found;
}

/** The scene the page carries (its first JSON block inside the viewer's element): its engine revision and whether that tree was clean. */
function sceneOf(content) {
  try {
    const meta = JSON.parse(/<cells-viewer[^>]*>[\s\S]*?<script type="application\/json">([\s\S]*?)<\/script>/.exec(content)?.[1] || "{}").meta || {};
    return { revision: meta.revision || null, dirty: typeof meta.dirty === "boolean" ? meta.dirty : null };
  } catch {
    return { revision: null, dirty: null };
  }
}

/** The viewer's commit, where the staging ran, and whether its folder held no uncommitted change of the page. */
function viewerState() {
  try {
    const commit = execFileSync("git", ["-C", ROOT, "rev-parse", "HEAD"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
    const status = execFileSync("git", ["-C", ROOT, "status", "--porcelain", "--", "."], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
    return { commit, clean: changedLines(status).length === 0 };
  } catch {
    return { commit: null, clean: null };
  }
}

/** A release's ids in order: by the numbers in them, so that v9 comes before v10. */
const byId = (a, b) => a.localeCompare(b, "en", { numeric: true });

/** The release the page at `file` names in its host profile; null where it names none, undefined where there is no file. */
async function releaseNamed(file) {
  if (!existsSync(file)) return undefined;
  const block = /<script type="application\/json" id="cells-host">([\s\S]*?)<\/script>/.exec(await readFile(file, "utf8"))?.[1];
  try {
    return block ? JSON.parse(block).release ?? null : null;
  } catch {
    return null;
  }
}

/**
 * Whether a release's files are still what its release.json says: every file listed, the same bytes, and nothing more;
 * and, where it lists objects of the site's store (`store.objects`, since section 12), each of them in the store beside
 * it (the folder's ../store/) as verifyStore holds it. Returns the problems.
 */
export async function verifyRelease(folder) {
  const problems = [];
  let record;
  try {
    record = JSON.parse(await readFile(path.join(folder, "release.json"), "utf8"));
  } catch {
    return ["its release.json cannot be read"];
  }
  if (record.format !== RELEASE_FORMAT) return [`its release.json is not ${RELEASE_FORMAT}`];
  const expected = new Map();
  for (const file of record.files || []) {
    expected.set(file.path, file);
    for (const kind of ["br", "gz"]) if (file[kind]) expected.set(`${file.path}.${kind}`, file[kind]);
  }
  const standing = new Set((await filesUnder(folder)).filter((name) => name !== "release.json"));
  for (const name of standing) if (!expected.has(name)) problems.push(`${name} stands in the release and its release.json does not list it`);
  for (const [name, file] of expected) {
    if (!standing.has(name)) {
      problems.push(`${name} is listed and not there`);
      continue;
    }
    const bytes = await readFile(path.join(folder, name));
    if (bytes.length !== file.bytes || sha256(bytes) !== file.sha256) problems.push(`${name} is not the file its release.json lists`);
  }
  if (record.store) problems.push(...(await verifyStore(path.join(path.dirname(path.resolve(folder)), STORE), record.store.objects)));
  return problems;
}

/** Whether a file is compressed as text (brotli's text mode) or as anything else. */
const textMode = (name) => name.endsWith(".json") || name.endsWith(".html") || name.endsWith(".css") || name.endsWith(".js");
/**
 * The settings compressed copies are made with, and the compressors that make them (Node's own zlib and brotli, by
 * version): a copy kept in a cache of compressed copies is used only under the same.
 */
export const COMPRESSION = JSON.stringify({ gzip: { level: 9 }, brotli: { quality: 11, size_hint: "the file's bytes", mode: "text for .json, .html, .css, .js; generic else" }, zlib: process.versions.zlib, brotli: process.versions.brotli });

/** Compressed copies of `bytes`: gzip at level 9, brotli at quality 11, each kept only where it is smaller. */
async function compressedAnew(bytes, name) {
  const gzip = await promisify(zlib.gzip)(bytes, { level: 9 });
  const brotli = await promisify(zlib.brotliCompress)(bytes, {
    params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11, [zlib.constants.BROTLI_PARAM_SIZE_HINT]: bytes.length, [zlib.constants.BROTLI_PARAM_MODE]: textMode(name) ? zlib.constants.BROTLI_MODE_TEXT : zlib.constants.BROTLI_MODE_GENERIC },
  });
  return { gz: gzip.length < bytes.length ? gzip : null, br: brotli.length < bytes.length ? brotli : null };
}

/**
 * Compressed copies of `bytes` (as compressedAnew makes them), from `cache` where it keeps them: a folder the caller
 * names, holding each file's copies once made, by the file's SHA-256, its mode and the settings (COMPRESSION), so that
 * a file whose bytes were compressed before is not compressed again. A kept copy is used only where it unpacks to the
 * file's own bytes (each is unpacked and its digest held); anything else is made anew and kept in its place. Returns
 * { gz, br, kept }.
 */
async function compressed(bytes, name, cache = null) {
  if (!cache) return { ...(await compressedAnew(bytes, name)), kept: false };
  const digest = sha256(bytes), mode = textMode(name) ? "text" : "generic";
  const place = path.join(cache, sha256(COMPRESSION).slice(0, 16), digest.slice(0, 2), `${digest}.${mode}`);
  const keptOf = async (kind) => {
    if (existsSync(`${place}.${kind}.none`)) return { found: true, copy: null };
    if (!existsSync(`${place}.${kind}`)) return { found: false };
    const copy = await readFile(`${place}.${kind}`);
    const unpacked = await promisify(kind === "gz" ? zlib.gunzip : zlib.brotliDecompress)(copy).catch(() => null);
    return unpacked && unpacked.length === bytes.length && sha256(unpacked) === digest && copy.length < bytes.length ? { found: true, copy } : { found: false };
  };
  const [gz, br] = [await keptOf("gz"), await keptOf("br")];
  if (gz.found && br.found) return { gz: gz.copy, br: br.copy, kept: true };
  const made = await compressedAnew(bytes, name);
  await mkdir(path.dirname(place), { recursive: true });
  for (const kind of ["gz", "br"]) {
    const writing = `${place}.${kind}.writing-${process.pid}`;
    await writeFile(writing, made[kind] ?? "");
    await rm(`${place}.${kind}${made[kind] ? ".none" : ""}`, { force: true });
    await rename(writing, made[kind] ? `${place}.${kind}` : `${place}.${kind}.none`);
  }
  return { ...made, kept: false };
}

/** Run `work` over `items`, `width` at a time. */
async function pool(items, width, work) {
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(width, items.length) }, async () => {
    while (next < items.length) await work(items[next++]);
  }));
}
const poolWidth = () => Math.max(1, Math.min(4, os.availableParallelism?.() || 4));

// ---------------------------------------------------------------- the site's store (docs/HOSTING_AND_API.md, section 12)
//
// SITE/r/store/ holds objects shared by every release staged from this head on, so that a file a release does not change
// keeps its address, and a browser or a cache in front of the site that kept it keeps it. An object is written once and
// never changed, and its address is made of its content:
//   a file object    /r/store/<hash>/<name>        <name> the file's own last path segment (its type and extension stay),
//                                                   <hash> the first 32 characters, lower-case hex, of the SHA-256 of its bytes;
//   a folder object  /r/store/<hash>/<folder>/…    a folder kept whole with nothing inside it renamed, <folder> its own
//                                                   last segment, <hash> the same of the SHA-256 of its listing (below).
// An object is its whole address, hash and name together: two files of the same bytes and different names stand in one
// hash's folder, each under its own name, and whether an object stands is judged by the whole address.

/** The store's folder under the site's r/ (never a release's id), and its address on the site. */
export const STORE = "store";
export const STORE_ADDRESS = `/r/${STORE}/`;
/** The files block each page of a release carries in its head, after its host profile (the contract the page reads too). */
export const FILES_FORMAT = "cells.visualizer.files@1";
export const FILES_ELEMENT = "cells-files";
/** How long an object's hash is: the first 32 characters, lower-case hex, of a SHA-256. */
export const HASH_CHARACTERS = 32;
const HASH = /^[0-9a-f]{32}$/;
const COPY = /\.(?:br|gz)$/;
/**
 * A folder object's listing, of which its hash is the SHA-256's first 32 characters: one line for each of its files,
 * `<the file's SHA-256, 64 lower-case hex characters>  <its path inside the folder, with "/">` and a line feed (the
 * last line too), in the order of the paths' UTF-8 bytes; the folder's own name is not in it, and the compressed copies
 * a staging writes beside its files (.br, .gz) are left out. It is what `sha256sum` prints for the folder's files listed
 * in that order from inside it: `find . -type f ! -name '*.br' ! -name '*.gz' | sed 's|^\./||' | LC_ALL=C sort | xargs
 * sha256sum | sha256sum | cut -c1-32` gives the hash. A folder object holds no file of its own named as a copy is.
 */
export const LISTING_WORDS = "one line for each file of the folder, `<its SHA-256, 64 lower-case hex characters>  <its path inside the folder, with />` and a line feed (the last line too), in the order of the paths' UTF-8 bytes; the folder's own name not in it, the compressed copies (.br, .gz) left out. The hash is the first 32 characters of the SHA-256 of that text";

/** A folder object's listing (LISTING_WORDS) of its files [{ path, sha256 }]. */
export function folderListing(files) {
  return [...files].sort((a, b) => Buffer.compare(Buffer.from(a.path), Buffer.from(b.path))).map((file) => `${file.sha256}  ${file.path}\n`).join("");
}

/** An object's address, from its hash and its name (and for a folder, its slash). */
export const storeAddress = (hash, name, folder = false) => `${STORE_ADDRESS}${hash}/${name}${folder ? "/" : ""}`;

/**
 * Where a key of the files block is not in its one form, what is wrong; null where it is: a path relative to the page's
 * base, as the page asks for it (a folder's with its last "/"), with no leading "./" or "/", no "..", no empty segment,
 * no query and no fragment, and each segment of the characters the page reads a key's segment of (KEY_SEGMENT).
 */
export function keyRefusal(key) {
  if (typeof key !== "string" || !key || key === "/") return "is no path";
  if (/[?#]/.test(key)) return "holds a query or a fragment";
  if (key.startsWith("/")) return "begins with /";
  if (key.startsWith("./")) return "begins with ./";
  const parts = (key.endsWith("/") ? key.slice(0, -1) : key).split("/");
  if (parts.some((part) => !part)) return "holds an empty segment";
  if (parts.some((part) => part === "." || part === "..")) return "holds a segment . or ..";
  if (parts.some((part) => part.includes("\\"))) return "holds a backslash";
  // Each segment of characters an address holds as themselves, as the page reads a key (src/core/files.js), which takes a
  // block with any other key for no block at all: no "%", no ":", no space, nothing outside ASCII.
  const odd = parts.find((part) => !KEY_SEGMENT.test(part));
  if (odd !== undefined) return `holds the segment ${JSON.stringify(odd)}, with a character other than a letter, a digit or - . _ ~ ! $ & ' ( ) * + , ; = @`;
  return null;
}
const KEY_SEGMENT = /^[A-Za-z0-9._~!$&'()*+,;=@-]+$/;

/** What a file says it is: for JSON, the format it names (or null); a .json that is no JSON is refused. */
function formatOf(name, bytes) {
  if (!name.endsWith(".json")) return null;
  try {
    const parsed = JSON.parse(bytes.toString("utf8"));
    return typeof parsed?.format === "string" ? parsed.format : null;
  } catch {
    fail(`${name} is not JSON`);
  }
}

/**
 * A file object the release needs: `key`, the path the release held the file at (and the page asks for it at); its
 * bytes from `source` (a file, or the bytes themselves). Returns { key, kind: "file", name, source, bytes, sha256,
 * format, hash, address }.
 */
export async function fileObject(key, source) {
  const bytes = Buffer.isBuffer(source) ? source : await readFile(source);
  const digest = sha256(bytes), name = path.posix.basename(key);
  return { key, kind: "file", name, source, bytes: bytes.length, sha256: digest, format: formatOf(key, bytes), hash: digest.slice(0, HASH_CHARACTERS), address: storeAddress(digest.slice(0, HASH_CHARACTERS), name) };
}

/**
 * A folder object the release needs: `key` the folder's path with its last "/", its files (`files`, paths inside
 * `source`) read from `source`. Returns { key, kind: "folder", name, source, files: [{ path, bytes, sha256, format }]
 * in the listing's order, bytes, listing_sha256, hash, address }.
 */
export async function folderObject(key, source, files) {
  const name = path.posix.basename(key.slice(0, -1)), held = [];
  for (const file of files) {
    if (COPY.test(file)) fail(`${key}${file}: a folder object holds no file named as a compressed copy (.br, .gz), which its listing leaves out`);
    const bytes = await readFile(path.join(source, ...file.split("/")));
    held.push({ path: file, bytes: bytes.length, sha256: sha256(bytes), format: formatOf(`${key}${file}`, bytes) });
  }
  held.sort((a, b) => Buffer.compare(Buffer.from(a.path), Buffer.from(b.path)));
  const digest = sha256(Buffer.from(folderListing(held)));
  return { key, kind: "folder", name, source, files: held, bytes: held.reduce((sum, file) => sum + file.bytes, 0), listing_sha256: digest, hash: digest.slice(0, HASH_CHARACTERS), address: storeAddress(digest.slice(0, HASH_CHARACTERS), name, true) };
}

/** The compressed copies standing beside a file of the store, each held to unpack to the file's bytes: { br, gz } of those that stand. */
async function copiesBeside(file, bytes, address) {
  const found = {};
  for (const kind of ["br", "gz"]) {
    const copy = await readFile(`${file}.${kind}`).catch(() => null);
    if (!copy) continue;
    const unpacked = await promisify(kind === "gz" ? zlib.gunzip : zlib.brotliDecompress)(copy).catch(() => null);
    if (!unpacked || !unpacked.equals(bytes)) fail(`${address}.${kind} stands in the store beside ${address} and does not unpack to its bytes: an object is never written over, and this one must be looked at`);
    found[kind] = { bytes: copy.length, sha256: sha256(copy) };
  }
  return found;
}

/**
 * Whether `object` stands at its address in the store (the folder `store`), and if it does, that it is that object: a
 * file's bytes; a folder's every file and nothing more but their compressed copies; each compressed copy that stands
 * unpacking to its file's bytes. Returns null where nothing stands at the address, else { copies } (a file's { br, gz },
 * a folder's by path); anything else at the address is refused, and never written over.
 */
async function standingOf(store, object) {
  const place = path.join(store, object.hash, object.name);
  const found = await lstat(place).catch(() => null);
  if (!found) return null;
  const taken = (what) => fail(`${object.address} stands in the store ${what}: an object is written once and never changed, and an address taken by other bytes is refused, never written over`);
  if (object.kind === "file") {
    if (!found.isFile()) taken("and is no file");
    const bytes = await readFile(place);
    if (bytes.length !== object.bytes || sha256(bytes) !== object.sha256) taken(`with other bytes than ${object.key}`);
    return { copies: await copiesBeside(place, bytes, object.address) };
  }
  if (!found.isDirectory()) taken("and is no folder");
  const standing = new Set(await filesUnder(place));
  const listed = new Map(object.files.map((file) => [file.path, file]));
  for (const name of standing) if (!listed.has(name) && !(COPY.test(name) && listed.has(name.slice(0, -3)))) taken(`with ${name}, which is no file of ${object.key}`);
  const copies = {};
  for (const file of object.files) {
    if (!standing.has(file.path)) taken(`without ${file.path}`);
    const bytes = await readFile(path.join(place, ...file.path.split("/")));
    if (bytes.length !== file.bytes || sha256(bytes) !== file.sha256) taken(`with other bytes in ${file.path} than ${object.key}${file.path}`);
    copies[file.path] = await copiesBeside(path.join(place, ...file.path.split("/")), bytes, `${object.address}${file.path}`);
  }
  return { copies };
}

/**
 * Put `final` in place from `temporary` by a link, which never replaces what stands: where something stands there already
 * (a staging at the same time, or a copy left by one that did not finish), it is held with `same` and kept, and the
 * temporary goes. Returns the bytes that stand.
 */
async function placeFile(temporary, final, same) {
  await chmod(temporary, 0o444);
  try {
    await link(temporary, final);
  } catch (error) {
    if (error.code !== "EEXIST") throw error;
    if (!(await same(await readFile(final)))) fail(`${final.slice(final.indexOf(`${path.sep}${STORE}${path.sep}`) + 1)} appeared in the store with other bytes while this staging wrote it: refused, not written over`);
  }
  await rm(temporary, { force: true });
  return readFile(final);
}

/**
 * Write the objects that do not stand yet into the store, each beside under a hidden name (the server answers no hidden
 * name) and moved into place whole: a file's compressed copies first and the file last, each by a link that never
 * replaces what stands; a folder with its copies inside, by one rename. With `compress`, each file worth it gets its
 * copies as a release's own files do (compressed, with the cache of copies where one is given). Returns, by address,
 * { written: true, copies } (a file's { br, gz }, a folder's by path); and how many files were worth copies, and how many
 * of those the cache of copies kept.
 */
async function writeObjects(store, objects, { compress = false, compressCache = null } = {}) {
  const work = [], placed = new Map();
  let keptCount = 0, worth = 0;
  for (const object of objects) {
    const dir = path.join(store, object.hash), temporary = path.join(dir, `.${object.name}.writing-${process.pid}`);
    await mkdir(dir, { recursive: true });
    await rm(temporary, { recursive: true, force: true });
    for (const kind of ["br", "gz"]) await rm(`${temporary}.${kind}`, { force: true });
    placed.set(object.address, { written: true, copies: {}, temporary });
    if (object.kind === "file") work.push({ object, file: null, at: temporary, name: object.name });
    else for (const file of object.files) work.push({ object, file, at: path.join(temporary, ...file.path.split("/")), name: file.path });
  }
  if (compressCache && compress) await mkdir(compressCache, { recursive: true });
  await pool(work, poolWidth(), async (item) => {
    const source = item.file ? path.join(item.object.source, ...item.file.path.split("/")) : item.object.source;
    const bytes = Buffer.isBuffer(source) ? source : await readFile(source);
    if (sha256(bytes) !== (item.file ?? item.object).sha256) fail(`${item.object.key}${item.file?.path ?? ""} changed while the staging read it`);
    await mkdir(path.dirname(item.at), { recursive: true });
    await writeFile(item.at, bytes, { flag: "wx" });
    const copies = {};
    if (compress && COMPRESSIBLE.test(item.name)) {
      worth += 1;
      const made = await compressed(bytes, item.name, compressCache);
      if (made.kept) keptCount += 1;
      for (const kind of ["br", "gz"]) {
        if (!made[kind]) continue;
        await writeFile(`${item.at}.${kind}`, made[kind], { flag: "wx" });
        copies[kind] = { bytes: made[kind].length, sha256: sha256(made[kind]) };
      }
    }
    if (item.file) placed.get(item.object.address).copies[item.file.path] = copies;
    else placed.get(item.object.address).copies = copies;
  });
  for (const object of objects) {
    const entry = placed.get(object.address), final = path.join(store, object.hash, object.name);
    if (object.kind === "file") {
      const bytes = await readFile(entry.temporary);
      for (const kind of ["br", "gz"]) {
        if (!entry.copies[kind]) continue;
        const unpacks = async (copy) => Boolean(await promisify(kind === "gz" ? zlib.gunzip : zlib.brotliDecompress)(copy).then((unpacked) => unpacked.equals(bytes), () => false));
        const standing = await placeFile(`${entry.temporary}.${kind}`, `${final}.${kind}`, unpacks);
        entry.copies[kind] = { bytes: standing.length, sha256: sha256(standing) };
      }
      await placeFile(entry.temporary, final, async (standing) => standing.equals(bytes));
    } else {
      for (const name of await filesUnder(entry.temporary)) await chmod(path.join(entry.temporary, name), 0o444);
      try {
        await rename(entry.temporary, final);
      } catch (error) {
        if (error.code !== "ENOTEMPTY" && error.code !== "EEXIST") throw error;
        // Written by a staging at the same time: held as any object that stands, and this one's copy goes.
        entry.copies = (await standingOf(store, object)).copies;
        await rm(entry.temporary, { recursive: true, force: true });
      }
    }
    delete entry.temporary;
  }
  return { placed, keptCount, worth };
}

/** What release.json says of one store object the release uses: its key, address, bytes and SHA-256 (a folder's, each of its files), its copies, and whether this staging wrote it. */
function objectRecord(object, { written, copies }) {
  const withCopies = (item, kept) => ({ ...item, ...(kept?.br ? { br: kept.br } : {}), ...(kept?.gz ? { gz: kept.gz } : {}) });
  if (object.kind === "file") return { ...withCopies({ key: object.key, ...(object.role ? { role: object.role } : {}), address: object.address, kind: "file", bytes: object.bytes, sha256: object.sha256, format: object.format }, copies), written };
  return { key: object.key, address: object.address, kind: "folder", bytes: object.bytes, listing_sha256: object.listing_sha256, files: object.files.map((file) => withCopies(file, copies[file.path])), written };
}

/**
 * Whether the store's objects a release lists (its release.json's `store.objects`) are still what it lists, in `store`:
 * each address what its content says (a file's hash its bytes', a folder's its listing's), each file of it there with
 * its bytes and SHA-256, each compressed copy listed with its own, and nothing more standing in a folder object or
 * beside a file object than the list names (a copy there would be sent in its place). Returns the problems.
 */
export async function verifyStore(store, objects) {
  const problems = [];
  const form = new RegExp(`^${escapeRegExp(STORE_ADDRESS)}([0-9a-f]{${HASH_CHARACTERS}})/([^/]+)(/?)$`);
  for (const object of objects ?? []) {
    const found = form.exec(object?.address ?? "");
    if (!found || (object.kind === "folder") !== (found[3] === "/") || !["file", "folder"].includes(object.kind)) {
      problems.push(`${object?.key}: its address ${JSON.stringify(object?.address)} is no address of the store's`);
      continue;
    }
    const [, hash, name] = found, place = path.join(store, hash, name);
    const files = object.kind === "file" ? [{ ...object, at: place, address: object.address }] : (object.files ?? []).map((file) => ({ ...file, at: path.join(place, ...file.path.split("/")), address: `${object.address}${file.path}` }));
    if (object.kind === "file" ? object.sha256?.slice(0, HASH_CHARACTERS) !== hash : sha256(Buffer.from(folderListing(object.files ?? []))).slice(0, HASH_CHARACTERS) !== hash) problems.push(`${object.address} is not the address of what release.json lists there (its hash is not ${object.kind === "file" ? "its bytes'" : "its listing's"})`);
    if (object.kind === "folder") {
      const standing = (await lstat(place).catch(() => null))?.isDirectory() ? await filesUnder(place) : null;
      if (!standing) {
        problems.push(`${object.address} is listed and not there`);
        continue;
      }
      const allowed = new Set(files.flatMap((file) => [file.path, ...["br", "gz"].filter((kind) => file[kind]).map((kind) => `${file.path}.${kind}`)]));
      for (const one of standing) if (!allowed.has(one)) problems.push(`${object.address}${one} stands in the store's object and its release.json does not list it`);
    } else {
      for (const kind of ["br", "gz"]) if (!object[kind] && existsSync(`${place}.${kind}`)) problems.push(`${object.address}.${kind} stands beside the store's object and its release.json does not list it`);
    }
    for (const file of files) {
      for (const [suffix, want] of [["", file], ...["br", "gz"].filter((kind) => file[kind]).map((kind) => [`.${kind}`, file[kind]])]) {
        const bytes = await readFile(`${file.at}${suffix}`).catch(() => null);
        if (!bytes) problems.push(`${file.address}${suffix} is listed and not there`);
        else if (bytes.length !== want.bytes || sha256(bytes) !== want.sha256) problems.push(`${file.address}${suffix} is not the file its release.json lists`);
      }
    }
  }
  return problems;
}

/** The files block a page carries (FILES_FORMAT): `files`, each key (a path as the page asks for it) with its object's hash. */
export function filesBlock(files) {
  const sorted = Object.fromEntries(Object.entries(files).sort(([a], [b]) => (a < b ? -1 : 1)));
  return `<script type="application/json" id="${FILES_ELEMENT}">${JSON.stringify({ format: FILES_FORMAT, store: STORE_ADDRESS, files: sorted }).replaceAll("<", "\\u003c")}</script>`;
}

/**
 * What the store holds, and which of it no release standing in r/ names (by its release.json): every object with its
 * bytes (its compressed copies with it), and what a staging that did not finish left (a hidden name, a copy with no
 * object). Removes nothing: nothing is ever deleted from the store by a tool of the site. Returns { objects, unnamed, left }.
 */
export async function storeReport({ site, log = console.log }) {
  const releases = path.join(site, "r"), store = path.join(releases, STORE);
  const named = new Map();
  for (const entry of existsSync(releases) ? await readdir(releases, { withFileTypes: true }) : []) {
    if (!entry.isDirectory() || entry.name === STORE || entry.name.startsWith(".")) continue;
    let record = null;
    try {
      record = JSON.parse(await readFile(path.join(releases, entry.name, "release.json"), "utf8"));
    } catch {
      continue;
    }
    for (const object of record?.store?.objects ?? []) named.set(object.address, [...new Set([...(named.get(object.address) ?? []), entry.name])]);
  }
  const objects = [], left = [];
  for (const entry of existsSync(store) ? (await readdir(store, { withFileTypes: true })).sort((a, b) => (a.name < b.name ? -1 : 1)) : []) {
    if (!entry.isDirectory() || !HASH.test(entry.name)) {
      left.push(entry.name);
      continue;
    }
    const inside = await readdir(path.join(store, entry.name), { withFileTypes: true });
    const names = new Set(inside.map((item) => item.name));
    for (const item of inside.sort((a, b) => (a.name < b.name ? -1 : 1))) {
      const at = path.join(store, entry.name, item.name);
      if (item.name.startsWith(".")) left.push(`${entry.name}/${item.name}`);
      else if (item.isFile() && COPY.test(item.name) && names.has(item.name.slice(0, -3))) continue;
      else if (item.isFile() && COPY.test(item.name)) left.push(`${entry.name}/${item.name}`);
      else if (item.isFile() || item.isDirectory()) {
        let bytes = 0;
        if (item.isFile()) for (const suffix of ["", ".br", ".gz"]) bytes += (await stat(`${at}${suffix}`).catch(() => null))?.size ?? 0;
        else for (const name of await filesUnder(at)) bytes += (await stat(path.join(at, name))).size;
        const address = storeAddress(entry.name, item.name, item.isDirectory());
        objects.push({ address, bytes, releases: named.get(address) ?? [] });
      } else left.push(`${entry.name}/${item.name}`);
    }
  }
  const unnamed = objects.filter((object) => !object.releases.length);
  const sum = (items) => megabytes(items.reduce((total, item) => total + item.bytes, 0));
  log(`the store (r/${STORE}/): ${objects.length} objects, ${sum(objects)} with their compressed copies, named by ${new Set([...named.values()].flat()).size} releases standing in r/`);
  log(unnamed.length ? `named by no release standing in r/: ${unnamed.length} objects, ${sum(unnamed)} (nothing is removed):\n${unnamed.map((object) => `  ${object.address}  ${object.bytes} bytes`).join("\n")}` : "every object is named by a release standing in r/");
  if (left.length) log(`left by a staging that did not finish (not objects; nothing is removed): ${left.join(", ")}`);
  return { objects, unnamed, left };
}

const megabytes = (bytes) => `${(bytes / 1e6).toFixed(2)} MB`;

/** Stage one release; returns what it wrote. */
export async function stageRelease({ staged, site, id, fineShapes = null, bodies = null, compress = false, compressCache = null, files: listPath = null, date = new Date().toISOString().slice(0, 10), three = path.join(ROOT, "node_modules", "three"), fonts = path.join(ROOT, "vendor", "fonts"), share: sharePaths = {}, packages = null, packageList = PACKAGE_LIST, packageCap = PACKAGE_CAP_BYTES, packagesCap = RELEASE_PACKAGES_CAP_BYTES, python = "python3", viewerCommit = null, log = console.log }) {
  if (!ID.test(id || "")) fail(`a release's id is a short name of small letters, digits, dots and dashes (v49), not ${JSON.stringify(id)}`);
  if (id === STORE) fail(`${STORE} is the name of the site's store (r/${STORE}/, shared by the releases), never a release's id`);
  // The viewer's commit the release records: the checkout's own, or the one a clean tree with no repository was made from.
  const viewerHere = viewerState();
  if (viewerCommit !== null && !/^[0-9a-f]{40}$/.test(viewerCommit)) fail(`--viewer-commit is a commit's 40 figures, not ${JSON.stringify(viewerCommit)}`);
  if (viewerCommit && viewerHere.commit && viewerHere.commit !== viewerCommit) fail(`--viewer-commit names ${viewerCommit.slice(0, 12)}, and the staging runs in a checkout at ${viewerHere.commit.slice(0, 12)}`);
  const viewer = viewerCommit && !viewerHere.commit ? { commit: viewerCommit, clean: true, tree: "a clean tree made from the commit (git archive), with no repository of its own" } : viewerHere;
  viewer.tree = await treeOf(ROOT); // Git's id of the viewer's files: by it, and never by the commit, a later check knows that they are the same
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) fail(`--date is a day (YYYY-MM-DD), not ${date}`);
  const releases = path.join(site, "r");
  const target = path.join(releases, id);
  if (existsSync(target)) fail(`the release ${id} exists (${path.relative(site, target)}): a release is written once and never written into again`);
  if (!existsSync(path.join(staged, PAGE))) fail(`the staged folder holds no ${PAGE}`);

  // What the staged folder holds: the page, the staging's own lists, and the files the export publishes, nothing else.
  const held = await filesUnder(staged);
  const beside = held.filter((name) => name !== PAGE && !STAGING_OWN.test(name));
  // A package of the spatial replay (docs/spatial_replay_v2/, decision 5) in the staged folder: one marked private, or
  // one that states no licence, is refused by name and by its reason before anything else is looked at; a public one is
  // refused too, by name. A package enters a release by the site's list and --packages alone, never by standing in a
  // folder (section 11 of docs/HOSTING_AND_API.md).
  for (const name of beside.filter((file) => path.posix.basename(file) === MANIFEST_FILE)) {
    let manifest = null;
    try {
      manifest = JSON.parse(await readFile(path.join(staged, name), "utf8"));
    } catch {
      manifest = null;
    }
    if (!isSpatialManifest(manifest)) continue;
    const folder = path.posix.dirname(name) === "." ? "the staged folder" : path.posix.dirname(name);
    fail(stagingRefusal(manifest, folder) ?? `${folder} is a play package of the spatial replay standing in the staged folder: a package enters a release by the site's list (data/site/packages.json) and --packages alone, never by standing in a folder`);
  }
  const unknown = beside.filter((name) => !isPublished(name));
  if (unknown.length) fail(`the staged folder holds ${unknown.length} file(s) the export does not publish, for one ${unknown[0]}: a staged folder holds the page, its files and the staging's own upload-N.json, and nothing else`);
  if (listPath) {
    const listed = new Set(Object.keys(JSON.parse(await readFile(listPath, "utf8"))));
    const extra = beside.filter((name) => !listed.has(name)), missing = [...listed].filter((name) => !beside.includes(name));
    if (extra.length || missing.length) fail(`the staged folder is not the export's list: ${extra.length} more (${extra.slice(0, 2).join(", ")}), ${missing.length} missing (${missing.slice(0, 2).join(", ")})`);
  }

  const content = await readFile(path.join(staged, PAGE), "utf8");
  if (/^\s*<!doctype/i.test(content)) fail("the staged page is a whole document: a staged page is the artifact's content, which the site's staging wraps");
  const sheet = await readFile(path.join(fonts, "fonts.css"), "utf8");
  const faces = fontFaces(sheet);
  const fontFiles = await filesUnder(fonts);
  for (const face of faces) for (const file of face.files) if (!fontFiles.includes(file)) fail(`the fonts' sheet names ${file}, which vendor/fonts does not hold`);
  const version = JSON.parse(await readFile(path.join(three, "package.json"), "utf8")).version;

  // The play packages the release carries: exactly the site's list's, each held first (tools/lib/site_packages.mjs).
  const list = packages ? readPackageList(packageList) : null;
  const carried = packages ? await sitePackages({ dir: packages, list, cap: packageCap, total: packagesCap, python }) : null;
  const packagesAt = carried?.length ? `${PACKAGES_FOLDER}/` : null;

  // The store's objects the release needs (section 12), each by the path the release held it at before the store (its
  // key) and by its content: three.js and its licence, file objects; the fonts, a folder object (its sheet names its files
  // relatively); each file the page fetches beside it, a file object; each package, a folder object (its documents name
  // its files by path). Every object is made of the files' bytes alone: nothing of the release (its id, its date, its
  // base) is in any of them, so a file that does not change keeps its address from one release to the next.
  const threeAt = `vendor/three/${version}`;
  // three.js's files, each written short; a file that imports another names it by its address in the store, so the last is made first.
  const threeText = await threeFiles(three), threeObjects = [];
  for (const name of [...THREE_FILES].reverse()) {
    const text = threeObjects.reduce((so, other) => so.replaceAll(`"./${other.name}"`, JSON.stringify(other.address)), threeText[name]);
    if (/(?:\bfrom|\bimport)\s*["']\.{1,2}\//.test(text)) fail(`three.js's ${name} imports a file beside it that the release does not serve`);
    threeObjects.unshift(await fileObject(`${threeAt}/${name}`, Buffer.from(text)));
  }
  const fontsObject = await folderObject("vendor/fonts/", fonts, fontFiles);
  const objects = [...threeObjects, await fileObject(`${threeAt}/LICENSE`, path.join(three, "LICENSE")), fontsObject];
  const beside_ = [], packed = [];
  for (const name of beside) beside_.push(await fileObject(name, path.join(staged, name)));
  // The finer shapes, which no export publishes: the site's alone, and named to the page by the files block below.
  const fine = fineShapes ? await fineShapeFiles({ fineDir: fineShapes }) : null;
  if (fine?.problems.length) fail(`the finer shapes: ${fine.problems[0]}${fine.problems.length > 1 ? ` (and ${fine.problems.length - 1} more)` : ""}`);
  for (const file of fine?.files ?? []) beside_.push(await fileObject(file.path, file.source));
  // The figures of organs and bodies, by the same road: the site's alone, and named to the page by the files block.
  const figures = bodies ? await bodyFiles(bodies) : null;
  if (figures?.problems.length) fail(`the figures of organs and bodies: ${figures.problems[0]}${figures.problems.length > 1 ? ` (and ${figures.problems.length - 1} more)` : ""}`);
  for (const file of figures?.files ?? []) beside_.push(await fileObject(file.path, file.source));
  for (const pack of carried ?? []) packed.push(await folderObject(`${PACKAGES_FOLDER}/${pack.id}/`, path.join(packages, pack.id), pack.files));
  objects.push(...beside_, ...packed);
  for (const object of objects) {
    if (object.role) continue;
    const wrong = keyRefusal(object.key);
    if (wrong) fail(`the store's key ${JSON.stringify(object.key)} ${wrong}: a key is a path relative to the page's base in one form (no leading ./ or /, no .., no empty segment, no query and no fragment, each segment of letters, digits and - . _ ~ ! $ & ' ( ) * + , ; = @ alone)`);
  }
  // The files block: each file the page fetches beside it, and each package, by its key with its object's hash. The
  // unlisted experiment's page names no package (it plays the one at its own address).
  const blockOf = (items) => Object.fromEntries(items.map((object) => [object.key, object.hash]));
  const filesHere = blockOf([...beside_, ...packed]), filesUnlisted = blockOf(beside_);

  const rewritten = rewritePage(content, { faces, three: threeObjects.map((object) => object.address), fonts: `${fontsObject.address}fonts.css` });
  if (version !== rewritten.three.version) fail(`the page names three.js ${rewritten.three.version} and node_modules holds ${version}: the release serves the version the page was built for`);
  // The page's own script and its scene, each a file object (section 12), named by the page at its address; the page that
  // is left is a shell. Its script imports three.js at the store's address, so it resolves the same from a file as inline.
  // The script is served written short, as often importing three.js and from nowhere else.
  const parts = shellParts(rewritten.text);
  const licence = await readFile(path.join(three, "LICENSE"), "utf8");
  const script = await minified(parts.script, { notice: `This script holds add-on modules of three.js ${version}, under its licence:\n\n${licence}` });
  const importsOf = (code, at) => count(code, new RegExp(`(?:\\bfrom\\s*|\\bimport\\s*)(["'])${escapeRegExp(at)}\\1`, "g"));
  if (!script.includes(licence.trim())) fail("the page's script written short lost three.js's licence");
  for (const file of rewritten.three.files) {
    const named = count(script, new RegExp(escapeRegExp(file.to), "g")), imported = importsOf(script, file.to);
    if (named !== file.count || imported !== file.count) fail(`the page's script written short names three.js ${named} times, ${imported} of them imports, where the page's own has ${file.count} (${path.posix.basename(file.from)})`);
  }
  const scriptObject = { ...(await fileObject(SCRIPT_NAME, Buffer.from(script))), key: null, role: "the page's module script" };
  const sceneObject = { ...(await fileObject(SCENE_NAME, Buffer.from(parts.scene))), key: null, role: "the page's scene" };
  objects.push(scriptObject, sceneObject);
  const shellText = parts.shell(scriptObject.address, sceneObject.address);

  // The site's words are the page's own (pageWords), and its picture the tracked one (sharePicture).
  const words = pageWords(content);
  const share = await sharePicture(sharePaths);
  const first = { script: scriptObject.address, three: threeObjects.map((object) => object.address), scene: sceneObject.address };
  const index = sitePage(shellText, id, words, { share, packages: packagesAt, files: filesHere, first });
  const root = sitePage(shellText, id, words, { root: true, share, packages: packagesAt, files: filesHere, first });
  const unlisted = unlistedPage(shellText, id, words, { files: filesUnlisted, first });
  if (unlisted.includes(PLAUSIBLE_SCRIPT) || unlisted.includes("plausible.io") || unlisted.includes("window.plausible")) fail("the unlisted experiment's page would hold the analytics script");
  // The cards the release publishes, for its llms.txt; the contracts of its formats, by the files of schema/.
  const cards = beside.includes("cards.json") ? JSON.parse(await readFile(path.join(staged, "cards.json"), "utf8")) : null;
  if (cards) {
    const replays = sceneIn(content)?.replays;
    const unavailable = cards.cards.filter((card) => card.replay?.opens && !opensOf(card, replays));
    if (unavailable.length) fail(`replay cards have no opening view in this export: ${unavailable.map((card) => card.id).join(", ")}. Restore the saved runs and export the page again`);
  }
  const schemas = (await readdir(path.join(ROOT, "schema")).catch(() => [])).filter((name) => /^[A-Za-z0-9_.-]+\.(md|json)$/.test(name)).sort();
  // No path of this machine in what the release says of itself.
  const machine = [ROOT, path.resolve(staged), path.resolve(site), os.homedir()].filter((text) => text.length > 1);
  for (const [name, text] of [["the page", index], ["the unlisted experiment's page", unlisted], ["the fonts' sheet", sheet], ["the page's script", parts.script], ["the page's script as it is served", script], ["the page's scene", parts.scene]]) {
    const found = machine.find((text_) => text.includes(text_));
    if (found) fail(`${name} names a path of this machine`);
  }

  // The release's own files, made here before anything is written: its pages, the share picture, the list of its
  // packages, and its root files. The list the page reads is made by the local server's own function (listPackages)
  // from the folder of packages the staging was given, which holds exactly the carried packages (sitePackages), each
  // file the same bytes as its folder object in the store.
  const own = new Map([["index.html", Buffer.from(index)], ["root.html", Buffer.from(root)], [UNLISTED_PAGE, Buffer.from(unlisted)], [SHARE, share.bytes]]);
  if (carried?.length) {
    const listing = await listPackages(packages, { notListed: carried.filter((pack) => !pack.listed).map((pack) => pack.id) });
    const ids = listing.map((item) => item.id);
    if (ids.length !== carried.length || carried.some((pack) => !ids.includes(pack.id))) fail(`the release's list of packages (${ids.join(", ")}) is not the packages it carries (${carried.map((pack) => pack.id).join(", ")})`);
    own.set(`${PACKAGES_FOLDER}/index.json`, Buffer.from(`${JSON.stringify({ packages: listing })}\n`));
  }
  const entries = [...own].map(([name, bytes]) => ({ path: name, bytes: bytes.length, sha256: sha256(bytes), format: formatOf(name, bytes) }));
  // llms.txt says the release's files by format: its own, and the store's under the paths the release held them at, each
  // at its address in the store.
  // The page's own script and scene (no key: the page names them by address) are the page, which llms.txt names already.
  const addresses = new Map(), shared = [];
  for (const object of objects) {
    if (object.role) continue;
    if (object.kind === "file") {
      addresses.set(object.key, object.address);
      shared.push({ path: object.key, format: object.format });
    } else {
      for (const file of object.files) {
        addresses.set(`${object.key}${file.path}`, `${object.address}${file.path}`);
        shared.push({ path: `${object.key}${file.path}`, format: file.format });
      }
    }
  }
  const made = { "robots.txt": robotsText(id), "sitemap.xml": sitemapText(date), "llms.txt": llmsText(id, words, { cards, files: [...entries, ...shared], schemas, packages: carried, addresses }) };
  for (const name of ROOT_FILES) {
    if (machine.some((place) => made[name].includes(place))) fail(`${name} would name a path of this machine`);
    own.set(name, Buffer.from(made[name]));
    entries.push({ path: name, bytes: own.get(name).length, sha256: sha256(own.get(name)), format: null });
  }
  entries.sort((a, b) => (a.path < b.path ? -1 : 1));

  // The store: each object the release needs held where it stands (its bytes; a folder's every file, and nothing more but
  // compressed copies; each copy unpacking to its file), before anything is written, so that a staging that finds an
  // address taken by other bytes stops here and writes nothing. Two keys of one content are one object.
  const store = path.join(releases, STORE);
  const distinct = new Map();
  for (const object of objects) if (!distinct.has(object.address)) distinct.set(object.address, object);
  const placed = new Map();
  const holding = Date.now();
  for (const [address, object] of distinct) {
    const standing = await standingOf(store, object);
    if (standing) placed.set(address, { written: false, copies: standing.copies });
  }
  const holdTime = Date.now() - holding;
  const fresh = [...distinct.values()].filter((object) => !placed.has(object.address));
  await mkdir(store, { recursive: true });
  const began = Date.now();
  const wrote = await writeObjects(store, fresh, { compress, compressCache });
  for (const [address, entry] of wrote.placed) placed.set(address, entry);
  const freshFiles = fresh.reduce((sum, object) => sum + (object.kind === "file" ? 1 : object.files.length), 0), freshBytes = fresh.reduce((sum, object) => sum + object.bytes, 0);
  const allFiles = [...distinct.values()].reduce((sum, object) => sum + (object.kind === "file" ? 1 : object.files.length), 0), allBytes = [...distinct.values()].reduce((sum, object) => sum + object.bytes, 0);
  const copyBytes = (kind) => [...distinct.values()].reduce((sum, object) => {
    const copies = placed.get(object.address).copies;
    return sum + (object.kind === "file" ? copies[kind]?.bytes ?? 0 : Object.values(copies).reduce((total, one) => total + (one?.[kind]?.bytes ?? 0), 0));
  }, 0);
  log(`the store (r/${STORE}/): ${distinct.size} objects the release uses (${allFiles} files, ${megabytes(allBytes)}); ${fresh.length} written now (${freshFiles} files, ${megabytes(freshBytes)}${compress ? `, with their compressed copies${compressCache ? `; ${wrote.keptCount} files' copies kept from an earlier staging, ${wrote.worth - wrote.keptCount} compressed` : ""}` : ""}), ${distinct.size - fresh.length} standing already, each held to its bytes (held in ${(holdTime / 1000).toFixed(0)} s, written in ${((Date.now() - began) / 1000).toFixed(0)} s)`);
  if (compress) {
    const bare = [...distinct.values()].filter((object) => !wrote.placed.has(object.address) && (object.kind === "file" ? COMPRESSIBLE.test(object.name) && !placed.get(object.address).copies.br && !placed.get(object.address).copies.gz : object.files.some((file) => COMPRESSIBLE.test(file.path) && !placed.get(object.address).copies[file.path]?.br && !placed.get(object.address).copies[file.path]?.gz)));
    if (bare.length) log(`  ${bare.length} objects standing without compressed copies (an object is never written to again; a server compresses text as it sends it): ${bare.slice(0, 3).map((object) => object.address).join(", ")}${bare.length > 3 ? ", …" : ""}`);
  }

  await mkdir(releases, { recursive: true });
  const writing = path.join(releases, `.${id}.writing-${process.pid}`);
  await rm(writing, { recursive: true, force: true });
  await mkdir(writing);
  try {
    const put = async (name, bytes) => {
      await mkdir(path.dirname(path.join(writing, name)), { recursive: true });
      await writeFile(path.join(writing, name), bytes, { flag: "wx" });
    };
    for (const [name, bytes] of own) await put(name, bytes);
    let added = { gz: 0, br: 0 };
    if (compress) {
      const began = Date.now();
      const worth = entries.filter((entry) => COMPRESSIBLE.test(entry.path));
      let keptCount = 0;
      if (compressCache) await mkdir(compressCache, { recursive: true });
      await pool(worth, poolWidth(), async (entry) => {
        const made = await compressed(own.get(entry.path), entry.path, compressCache);
        if (made.kept) keptCount += 1;
        for (const kind of ["br", "gz"]) {
          if (!made[kind]) continue;
          await put(`${entry.path}.${kind}`, made[kind]);
          entry[kind] = { bytes: made[kind].length, sha256: sha256(made[kind]) };
          added[kind] += made[kind].length;
        }
      });
      log(`compressed copies beside the release's own ${worth.length} files: brotli ${megabytes(added.br)}, gzip ${megabytes(added.gz)} more on disk (${((Date.now() - began) / 1000).toFixed(0)} s${compressCache ? `; ${keptCount} files' copies kept from an earlier staging, ${worth.length - keptCount} compressed` : ""})`);
    }
    const scene = sceneOf(content);
    const objectsRecord = objects.map((object) => objectRecord(object, placed.get(object.address)));
    const record = {
      format: RELEASE_FORMAT,
      release: id,
      date,
      // The viewer's commit where the site's staging ran. The page itself was built where the staged folder was made,
      // which may be an earlier commit: the record says so beside the commit, so that nobody takes one for the other.
      viewer: { ...viewer, note: "the viewer's commit where the site's staging ran; the page was built where its staged folder was made, at that commit or an earlier one" },
      engine: { revision: scene.revision, dirty: scene.dirty, note: "the engine revision the page's scene states" },
      staged: { folder: path.basename(path.resolve(staged)), page: { bytes: Buffer.byteLength(content), sha256: sha256(Buffer.from(content)) } },
      host: hostProfileOf(id, { packages: packagesAt }),
      // The files block the pages carry (section 12): each key a path as the page asks for it, with its object's hash.
      block: { format: FILES_FORMAT, element: FILES_ELEMENT, store: STORE_ADDRESS, keys: Object.keys(filesHere).length, unlisted_keys: Object.keys(filesUnlisted).length, note: "index.html and root.html name every file the page fetches beside it and every package; unlisted.html the same files and no package. A path with no key is asked as it is, relative to the page's base (packages/index.json, which stays in the release)" },
      // The page of an unlisted experiment (section 11): no experiment is named here, or anywhere in the release.
      unlisted: { page: UNLISTED_PAGE, pointer: UNLISTED_POINTER, address: "/experiments/<UUID>/", host: hostProfileOf(id, { kind: "unlisted" }), note: "plays the one package at its own address, /experiments/<UUID>/package/, from a folder outside the site's; holds no analytics script" },
      // The play packages carried (section 11 of docs/HOSTING_AND_API.md): from the site's list, under its caps, each a
      // folder object of the store (below, by its key packages/<id>/). Null where the release was staged with --no-packages.
      packages: carried
        ? {
            list: { file: path.relative(ROOT, packageList).startsWith("..") ? path.basename(packageList) : path.relative(ROOT, packageList).split(path.sep).join("/"), format: list.format, sha256: list.sha256 },
            cap_bytes: packageCap,
            release_cap_bytes: packagesCap,
            index: carried.length ? `${PACKAGES_FOLDER}/index.json` : null,
            listed: "each package's `listed`: false for a package the release carries and does not list. It is made, held and served as every other, and plays by its address (?lens=experiments&package=<id>); the landing, llms.txt and the sitemap name it nowhere, and packages/index.json gives it with listed false. It is no secret: this record names it and its files, as it names every file the release serves",
            carried: carried.map(({ files: held, ...pack }) => ({ ...pack, files: held.length })),
          }
        : null,
      // What the site says of itself, and where each piece of it comes from.
      site: {
        address: SITE,
        words: "the About words the staged page's scene carries (cells.visualizer.about@1), equal to data/site/about.json, and the views' names its script lists",
        share: { path: SHARE, width: share.width, height: share.height, bytes: share.bytes.length, from: "data/site/share.jpg (its record: data/site/share.json)" },
        root_files: ROOT_FILES,
      },
      rewrites: [
        ...rewritten.three.files.map((file) => ({ what: "three.js", ...file })),
        { what: "fonts", from: rewritten.fonts.from, to: rewritten.fonts.to, count: rewritten.fonts.count },
      ],
      // The page is a shell: its script and its scene stand in the store (below, by their roles), named by it at their addresses.
      shell: { script: scriptObject.address, scene: sceneObject.address, plain_script: { bytes: Buffer.byteLength(parts.script), sha256: sha256(Buffer.from(parts.script)), by: BUNDLER, note: "the script as the staged page has it, its imports of three.js rewritten: what is served is this, written short, three.js's licence before it" }, first_files: Object.values(first).flat(), pages: Object.fromEntries(["index.html", "root.html", UNLISTED_PAGE].map((name) => [name, own.get(name).length])), note: "the page's module script (<script type=\"module\" src>) and its scene (the viewer's element's src) are file objects of the store; the pages hold the head, the host profile, the files block, the text for a reader without script and the cover" },
      inline_scripts: inlineScripts(root),
      totals: {
        files: entries.length,
        bytes: entries.reduce((sum, entry) => sum + entry.bytes, 0),
        br_bytes: added.br,
        gz_bytes: added.gz,
        store: { objects: distinct.size, files: allFiles, bytes: allBytes, br_bytes: copyBytes("br"), gz_bytes: copyBytes("gz"), written: { objects: fresh.length, files: freshFiles, bytes: freshBytes } },
      },
      // The release's own files, in its folder.
      files: entries,
      // The objects of the site's store the release uses (section 12): each by its key, the path the release held it at
      // before the store (and the page asks for it at), at its address, with its bytes and SHA-256 (a folder's, each of its
      // files) and its compressed copies as they stand; `written`, whether this staging wrote it or found it standing.
      store: { folder: `r/${STORE}/`, address: STORE_ADDRESS, hash: `the first ${HASH_CHARACTERS} characters, lower-case hex, of the SHA-256 of a file object's bytes, or of a folder object's listing`, listing: LISTING_WORDS, objects: objectsRecord },
    };
    const text = JSON.stringify(record, null, 1) + "\n";
    if (machine.some((place) => text.includes(place))) fail("release.json would name a path of this machine");
    await put("release.json", text);
    for (const name of await filesUnder(writing)) await chmod(path.join(writing, name), 0o444);
    const problems = await verifyRelease(writing);
    if (problems.length) fail(`the release does not match its own release.json: ${problems[0]}`);
    if (existsSync(target)) fail(`the release ${id} appeared while it was being written`);
    await rename(writing, target);
    log(`wrote ${path.relative(site, target)}/: ${entries.length} files of its own, ${megabytes(record.totals.bytes)} (the page a shell of ${Buffer.byteLength(index).toLocaleString("en-US")} bytes${record.files.find((entry) => entry.path === "index.html")?.br ? `, ${record.files.find((entry) => entry.path === "index.html").br.bytes.toLocaleString("en-US")} as its brotli copy` : ""}); ${beside.length} files of the staged folder, as they are, each a file object of the store`);
    log(`  the page's script ${scriptObject.address} (${scriptObject.bytes.toLocaleString("en-US")} bytes, written short from ${Buffer.byteLength(parts.script).toLocaleString("en-US")}) and its scene ${sceneObject.address} (${sceneObject.bytes.toLocaleString("en-US")} bytes), file objects of the store`);
    for (const file of rewritten.three.files) log(`  three.js: ${file.count} occurrences of ${file.from} -> ${file.to}`);
    log(`  fonts: ${rewritten.fonts.count} link to Google Fonts -> ${rewritten.fonts.to} (${rewritten.fonts.asked.map((item) => `${item.family} ${item.weights.join("/")}`).join("; ")})`);
    log(`  the files block: ${Object.keys(filesHere).length} keys in index.html and root.html, ${Object.keys(filesUnlisted).length} in ${UNLISTED_PAGE}`);
    log(`  the site's words: the About words and ${words.views.length} views' names, read from the staged page; the share picture ${SHARE} (${share.width} by ${share.height}, ${share.bytes.length} bytes); root files ${ROOT_FILES.join(", ")} (for --release)`);
    if (fine) log(`  finer shapes (${FINE_SHAPES}/): ${fine.files.length}`);
    if (figures) log(`  figures of organs and bodies (bodies/): ${figures.files.length}`);
    log(carried === null ? "  replay packages: none (--no-packages)" : `  replay packages: ${carried.length ? carried.map((pack) => `${pack.id} (${pack.files.length} files, ${pack.bytes.toLocaleString("en-US")} bytes${pack.listed ? "" : ", carried and not listed"})`).join(", ") : "none, the site's list names none"}, from the site's list; the cap ${packageCap.toLocaleString("en-US")} bytes a package, ${packagesCap.toLocaleString("en-US")} a release`);
    log(`  the pointer is not moved: node tools/stage_site.mjs --site SITE --id ${id} --release`);
    return { target, record, store: { written: fresh.map((object) => object.address), standing: [...distinct.keys()].filter((address) => !wrote.placed.has(address)) } };
  } catch (error) {
    await rm(writing, { recursive: true, force: true });
    throw error;
  }
}

/** Move the pointer: the release's root.html over SITE/index.html, once its files are checked against its release.json. */
export async function movePointerTo({ site, id, log = console.log }) {
  const folder = path.join(site, "r", id || "");
  if (id === STORE) fail(`${STORE} is the site's store, not a release: the pointer names a release`);
  if (!ID.test(id || "") || !existsSync(path.join(folder, "release.json"))) fail(`no release ${id} in ${path.basename(site)}/r/`);
  const problems = await verifyRelease(folder);
  if (problems.length) fail(`the release ${id} no longer matches its release.json (${problems.length}: ${problems.slice(0, 3).join("; ")}): the pointer is not moved`);
  if ((await releaseNamed(path.join(folder, "root.html"))) !== id) fail(`the release's root.html does not name ${id}`);
  // A server sends a compressed copy where one stands (deploy/caddy/site.caddy), so the pointer's copies are the release's
  // own: its root.html.br and root.html.gz go with it, each written beside and moved into place, the compressed ones first
  // and the pointer last. Whichever of the three a visitor is sent meanwhile is a whole page of a release that stands.
  // Where the release has no copy of a kind (staged without --compress), one that stands beside the pointer is an older
  // page's, and is removed before the pointer moves.
  const pointer = path.join(site, "index.html");
  const left = await releaseNamed(pointer);
  // The site's root files go first, each the release's own, written beside and moved into place. A release that has none
  // (one staged before Version 53) leaves none: those of the release before would speak of another release, and are removed.
  const rooted = ROOT_FILES.filter((name) => existsSync(path.join(folder, name)));
  const removed = [];
  for (const name of ROOT_FILES) {
    if (rooted.includes(name)) {
      const writing = path.join(site, `.${name}.${process.pid}`);
      await copyFile(path.join(folder, name), writing);
      await chmod(writing, 0o644);
      await rename(writing, path.join(site, name));
    } else if (existsSync(path.join(site, name))) {
      await rm(path.join(site, name), { force: true });
      removed.push(name);
    }
  }
  const kinds = ["br", "gz"].filter((kind) => existsSync(path.join(folder, `root.html.${kind}`)));
  for (const kind of ["br", "gz"]) if (!kinds.includes(kind)) await rm(path.join(site, `index.html.${kind}`), { force: true });
  for (const suffix of [...kinds.map((kind) => `.${kind}`), ""]) {
    const writing = path.join(site, `.index.html${suffix}.${process.pid}`);
    await copyFile(path.join(folder, `root.html${suffix}`), writing);
    await chmod(writing, 0o644);
    await rename(writing, `${pointer}${suffix}`);
  }
  log(rooted.length ? `wrote ${rooted.join(", ")} at the site's root, ${id}'s own` : `${id} holds no ${ROOT_FILES.join(", ")}: none is written at the site's root`);
  if (removed.length) log(`removed ${removed.join(", ")} from the site's root: they were another release's`);
  log(`wrote index.html${kinds.length ? ` and its compressed copies (${kinds.map((kind) => `index.html.${kind}`).join(", ")})` : ""}: ${id}'s root.html`);
  log(left === undefined ? `the pointer names ${id}; there was no pointer before` : left === null ? `the pointer names ${id}; it was a page that names no release` : left === id ? `the pointer names ${id}, as it did` : `the pointer left ${left} and names ${id}`);
  return { left: left ?? null, now: id, root: rooted, removed };
}

/**
 * Move the unlisted experiments' pointer: the release's unlisted.html over SITE/.unlisted.html (with its compressed copies,
 * where the release has them), once its files are checked against its release.json. A step of its own, apart from the
 * public pointer: the owner can open an unlisted experiment on a candidate release before the public pointer moves to it.
 */
export async function moveUnlistedTo({ site, id, log = console.log }) {
  const folder = path.join(site, "r", id || "");
  if (id === STORE) fail(`${STORE} is the site's store, not a release: the unlisted page's pointer names a release`);
  if (!ID.test(id || "") || !existsSync(path.join(folder, "release.json"))) fail(`no release ${id} in ${path.basename(site)}/r/`);
  if (!existsSync(path.join(folder, UNLISTED_PAGE))) fail(`the release ${id} holds no ${UNLISTED_PAGE} (staged before unlisted experiments came in)`);
  const problems = await verifyRelease(folder);
  if (problems.length) fail(`the release ${id} no longer matches its release.json (${problems.length}: ${problems.slice(0, 3).join("; ")}): the unlisted page's pointer is not moved`);
  const block = /<script type="application\/json" id="cells-host">([\s\S]*?)<\/script>/.exec(await readFile(path.join(folder, UNLISTED_PAGE), "utf8"))?.[1];
  let profile = null;
  try {
    profile = JSON.parse(block ?? "null");
  } catch {}
  if (profile?.release !== id || profile?.kind !== "unlisted") fail(`the release's ${UNLISTED_PAGE} is not the unlisted page of ${id}`);
  const pointer = path.join(site, UNLISTED_POINTER);
  const left = await releaseNamed(pointer);
  const kinds = ["br", "gz"].filter((kind) => existsSync(path.join(folder, `${UNLISTED_PAGE}.${kind}`)));
  for (const kind of ["br", "gz"]) if (!kinds.includes(kind)) await rm(path.join(site, `${UNLISTED_POINTER}.${kind}`), { force: true });
  for (const suffix of [...kinds.map((kind) => `.${kind}`), ""]) {
    const writing = path.join(site, `${UNLISTED_POINTER}${suffix}.${process.pid}`);
    await copyFile(path.join(folder, `${UNLISTED_PAGE}${suffix}`), writing);
    await chmod(writing, 0o644);
    await rename(writing, `${pointer}${suffix}`);
  }
  log(`wrote ${UNLISTED_POINTER}${kinds.length ? ` and its compressed copies` : ""}: ${id}'s ${UNLISTED_PAGE}`);
  log(left === undefined ? `the unlisted page names ${id}; there was none before` : left === id ? `the unlisted page names ${id}, as it did` : `the unlisted page left ${left} and names ${id}`);
  return { left: left ?? null, now: id };
}

/** The releases beyond the newest `keep`, never the one the pointer names; with `remove`, they are removed. */
export async function retain({ site, keep, remove = false, log = console.log }) {
  if (!Number.isInteger(keep) || keep < 1) fail("--retain takes how many releases to keep, one or more");
  const releases = path.join(site, "r");
  const pointer = await releaseNamed(path.join(site, "index.html"));
  // Nor the one the unlisted page names: its base address is that release's folder.
  const unlistedAt = await releaseNamed(path.join(site, UNLISTED_POINTER));
  const found = [];
  for (const entry of existsSync(releases) ? await readdir(releases, { withFileTypes: true }) : []) {
    if (!entry.isDirectory()) continue;
    // The store is no release: never counted, kept or removed here (nothing is ever deleted from it by a tool of the site).
    if (entry.name === STORE) continue;
    if (entry.name.startsWith(".")) {
      log(`  ${entry.name}: left by a staging that did not finish (not a release; remove it by hand)`);
      continue;
    }
    let date = null;
    try {
      date = JSON.parse(await readFile(path.join(releases, entry.name, "release.json"), "utf8")).date || null;
    } catch {
      log(`  ${entry.name}: no release.json, not a release: left as it is`);
      continue;
    }
    found.push({ id: entry.name, date });
  }
  found.sort((a, b) => (a.date === b.date ? byId(b.id, a.id) : a.date < b.date ? 1 : -1));
  const kept = found.slice(0, keep).map((item) => item.id);
  const beyond = found.slice(keep).filter((item) => item.id !== pointer && item.id !== unlistedAt);
  log(`releases, newest first: ${found.map((item) => `${item.id} (${item.date})`).join(", ") || "none"}; the pointer names ${pointer ?? "none"}`);
  log(`kept: ${[...new Set([...kept, ...[pointer, unlistedAt].filter((named) => named && found.some((item) => item.id === named))])].join(", ") || "none"}`);
  log(beyond.length ? `beyond the newest ${keep}: ${beyond.map((item) => item.id).join(", ")}${remove ? "" : " (--remove removes them)"}` : `nothing beyond the newest ${keep}`);
  if (existsSync(path.join(releases, STORE))) log(`the store (r/${STORE}/) is no release: not counted, and nothing of it is removed (--store lists what no release names)`);
  if (remove) {
    for (const item of beyond) {
      await rm(path.join(releases, item.id), { recursive: true, force: true });
      log(`  removed ${item.id}`);
    }
  }
  return { kept, beyond: beyond.map((item) => item.id) };
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith("stage_site.mjs")) {
  const args = process.argv.slice(2);
  const value = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : undefined);
  const site = value("--site");
  try {
    if (!site) fail("--site names the site's folder");
    if (value("--staged") && ["--release", "--retain", "--unlisted", "--verify", "--store"].some((step) => args.includes(step))) fail("--release, --unlisted, --retain, --verify and --store are steps of their own, never run with a staging");
    const began = Date.now();
    if (args.includes("--store")) await storeReport({ site: path.resolve(site) });
    else if (args.includes("--verify")) {
      const id = value("--id");
      if (!ID.test(id || "") || id === STORE || !existsSync(path.join(path.resolve(site), "r", id, "release.json"))) fail(`no release ${id} in ${path.basename(path.resolve(site))}/r/`);
      const problems = await verifyRelease(path.join(path.resolve(site), "r", id));
      const record = JSON.parse(await readFile(path.join(path.resolve(site), "r", id, "release.json"), "utf8"));
      console.log(`the release ${id}: ${record.files.length} files of its own${record.store ? ` and ${record.store.objects.length} objects of the store (${record.store.objects.reduce((sum, object) => sum + (object.kind === "file" ? 1 : object.files.length), 0)} files)` : " (staged before the store)"} held to its release.json: ${problems.length ? `${problems.length} problems` : "as listed"}`);
      for (const problem of problems.slice(0, 20)) console.log(`  ${problem}`);
      if (problems.length) process.exit(1);
    } else if (args.includes("--retain")) await retain({ site: path.resolve(site), keep: Number(value("--retain")), remove: args.includes("--remove") });
    else if (args.includes("--release")) await movePointerTo({ site: path.resolve(site), id: value("--id") });
    else if (args.includes("--unlisted")) await moveUnlistedTo({ site: path.resolve(site), id: value("--id") });
    else {
      if (!value("--staged")) fail("--staged names the folder staged for the artifact (tools/stage_publish.py)");
      // The packages: the folder tools/make_site_packages.mjs made, or none, said either way where the list names some.
      if (value("--packages") && args.includes("--no-packages")) fail("--packages and --no-packages say two things: give one");
      if (value("--compress-cache") && !args.includes("--compress")) fail("--compress-cache keeps the compressed copies of --compress: give --compress with it");
      const listPathGiven = value("--package-list") ? path.resolve(value("--package-list")) : PACKAGE_LIST;
      if (!value("--packages") && !args.includes("--no-packages") && readPackageList(listPathGiven).packages.length) fail("the site's list names replay packages: give --packages DIR (the folder tools/make_site_packages.mjs made), or --no-packages for a release that carries none");
      await stageRelease({
        packages: value("--packages") ? path.resolve(value("--packages")) : null,
        packageList: listPathGiven,
        staged: path.resolve(value("--staged")),
        site: path.resolve(site),
        id: value("--id"),
        fineShapes: value("--fine-shapes") ? path.resolve(value("--fine-shapes")) : null,
        bodies: value("--bodies") ? { madeDir: path.resolve(value("--bodies")) } : null,
        compress: args.includes("--compress"),
        compressCache: value("--compress-cache") ? path.resolve(value("--compress-cache")) : null,
        files: value("--files") ? path.resolve(value("--files")) : null,
        date: value("--date") || undefined,
        three: value("--three") ? path.resolve(value("--three")) : undefined,
        viewerCommit: value("--viewer-commit") ?? null,
        fonts: value("--fonts") ? path.resolve(value("--fonts")) : undefined,
      });
      console.log(`(${((Date.now() - began) / 1000).toFixed(1)} s)`);
    }
  } catch (error) {
    console.error(error.refused ? `refused: ${error.message}` : error.stack || String(error));
    process.exit(1);
  }
}
