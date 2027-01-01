#!/usr/bin/env node
// Local preview. Rebuilds the page on every request and serves it under a policy
// close to the artifact frame's, so what works here works when published. In a run of the
// browser check the page's script alone is made once (lib/build_page.mjs, keepScript).
//
//   node tools/serve.mjs [--port 4173] [--scene PATH] [--runs DIR] [--packages DIR] [--offline] [--no-proteins]
//
// --offline loads three.js from node_modules instead of the CDN.
// --no-proteins serves none of the species' own proteins, as a page published without them finds.
// --packages DIR serves the spatial replay's play packages found in DIR (out/packages unless given), each a folder with
//   experiment_package.json at its top, under /packages/<folder>/: their JSON documents and their binary resources.
//   Only this local page offers them (docs/spatial_replay_v2/SPECIFICATION.md, section 13.1): a package may be
//   private, and the published page plays only what was staged with it.
// Query parameters for checking a state: ?theme=dark&lens=engine&select=ID&scale=tissue&isolate=planned&index=1

import http from "node:http";
import { lstat, readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { MANIFEST_FILE, safePath } from "../src/spatial/contract.js";
import { buildPage, splitUnitEvidence, proteinFiles, machineFiles, modelFiles, shapePacks, benchFiles, claimsFiles, landingFiles, wrap, contentSecurityPolicy, ROOT, THREE_CDN, THREE_LOCAL, threeBeside, threeFiles, DEFAULT_SCENE, DEFAULT_RUNS, DEFAULT_PROTEINS, DEFAULT_MEMBERS, DEFAULT_MACHINES, DEFAULT_CARDS } from "./lib/build_page.mjs";
import { bodyFile, bodyKeys } from "./lib/body_files.mjs";
import { FILES_ELEMENT, FILES_FORMAT } from "../src/core/files.js";

// Reports script errors and blocked loads back to this server, in previews only.
const REPORTER = `<script>
(function () {
  var send = function (text) { try { navigator.sendBeacon("/__log", text); } catch (error) {} };
  addEventListener("error", function (event) { send("error: " + event.message + " at " + (event.filename || "") + ":" + event.lineno); });
  addEventListener("unhandledrejection", function (event) { send("rejection: " + (event.reason && (event.reason.stack || event.reason.message) || event.reason)); });
  addEventListener("securitypolicyviolation", function (event) { send("blocked by policy: " + event.blockedURI + " (" + event.violatedDirective + ")"); });
})();
</script>`;

/**
 * `proteins` is the folder of the species' own proteins and `members` where the files of a
 * large catalogue's members are written; `proteins: null` serves none of them, as a page
 * published without those files would find. `bodies` says where the forms of organs and bodies
 * are and where their figures are kept, made when the page first asks for one (lib/body_files.mjs, whose own places stand
 * where nothing is said); null serves none, and the page draws the outline.
 */
export const DEFAULT_PACKAGES = path.join(ROOT, "out", "packages");
/** Where this server keeps the figures of organs and bodies it makes (lib/body_files.mjs): each at an address made of what it is made of, as a release's store has it. */
const MADE = "/made/";
const PACKAGE_NAME = /^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$/;

/** A file of a package folder, by its path inside it: a plain file reached through no link, or null. */
async function packageFile(folder, file) {
  if (!safePath(file)) return null;
  let here = folder, found = null;
  for (const part of file.split("/")) {
    here = path.join(here, part);
    found = await lstat(here).catch(() => null);
    if (!found || found.isSymbolicLink()) return null;
  }
  return found.isFile() ? here : null;
}

/**
 * The play packages of a folder, for the local page's list: each folder that holds a manifest, with its own words. A
 * site's release lists its packages with this same function (tools/stage_site.mjs), so that the two lists cannot drift;
 * it names the packages it carries and does not list (`notListed`), each then given with `"listed": false`, which the
 * landing leaves out (docs/HOSTING_AND_API.md, section 11). The local server names none: its page lists every package.
 */
export async function listPackages(dir, { notListed = [] } = {}) {
  const hidden = new Set(notListed);
  const found = [];
  for (const item of (await readdir(dir, { withFileTypes: true }).catch(() => [])).sort((a, b) => a.name.localeCompare(b.name))) {
    if (!item.isDirectory() || !PACKAGE_NAME.test(item.name)) continue;
    const file = await packageFile(path.join(dir, item.name), MANIFEST_FILE);
    if (!file) continue;
    let manifest = null;
    try {
      manifest = JSON.parse(await readFile(file, "utf8"));
    } catch {
      manifest = null;
    }
    found.push({ id: item.name, title: typeof manifest?.experiment?.title === "string" ? manifest.experiment.title : item.name, level: manifest?.level ?? null, example: typeof manifest?.example?.says === "string" ? manifest.example.says : null, ...(hidden.has(item.name) ? { listed: false } : {}) });
  }
  return found;
}

export function createServer({ scene = DEFAULT_SCENE, runs = DEFAULT_RUNS, offline = false, log = console.log, proteins = DEFAULT_PROTEINS, members = DEFAULT_MEMBERS, machines = DEFAULT_MACHINES, cards = DEFAULT_CARDS, packages = null, bodies = {} } = {}) {
  // `packages` is a folder of play packages, or null: a server made without one says nothing of packages to its page,
  // so the tools that picture and check the page see it as a published page is.
  // The files beside the page, by the address the page fetches them at. Listed again with each page, so a rebuilt scene is followed.
  let beside = new Map(), machined = new Map(), shapePacked = new Map(), evidence;
  const list = async () => {
    const data = JSON.parse(await readFile(scene, "utf8"));
    // A machine's file (schema/MACHINES.md), as it is published beside the page.
    const made = machines ? await machineFiles(data, { machinesDir: machines }) : { files: [], problems: [] };
    for (const problem of made.problems) log(`[server] machines: ${problem}`);
    // And a model system's run files (schema/MODEL_SYSTEMS.md), beside the page in the same way.
    // And the Laws library's Lean claims (lib/build_page.mjs, claimsFiles), beside the page as they are published.
    machined = new Map([...made.files, ...(await modelFiles(data)).files, ...(await benchFiles()).files, ...(await claimsFiles()).files].map((file) => [`/${file.path}`, file.source]));
    // The machines' shapes, in the packs they are published in (lib/build_page.mjs, shapePacks), and not one file a machine.
    shapePacked = new Map((await shapePacks()).files.map((file) => [`/${file.path}`, file.text]));
    const found = proteins ? await proteinFiles(data, { proteinsDir: proteins, membersDir: members }) : { files: [], problems: [] };
    for (const problem of found.problems) log(`[server] proteins: ${problem}`);
    beside = new Map(found.files.map((file) => [`/${file.path}`, file.source]));
    const prepared = splitUnitEvidence(data);
    evidence = new Map(prepared.files.map((file) => [`/${file.path}`, file.text]));
    return prepared;
  };
  return http.createServer(async (request, response) => {
    const url = new URL(request.url, "http://localhost");
    try {
      if (url.pathname === "/__log") {
        let body = "";
        request.on("data", (chunk) => (body += chunk));
        request.on("end", () => {
          log(`[page] ${body}`);
          response.writeHead(204).end();
        });
        return;
      }
      if (threeBeside(THREE_LOCAL).includes(url.pathname)) {
        const file = (await threeFiles())[path.posix.basename(url.pathname)];
        response.writeHead(200, { "content-type": "text/javascript", "cache-control": "max-age=3600" }).end(file);
        return;
      }
      // The spatial replay's play packages, on this local page only: the list, then a package's own files.
      if (packages && url.pathname === "/packages/index.json") {
        response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" }).end(JSON.stringify({ packages: await listPackages(packages) }));
        return;
      }
      const packed = packages ? /^\/packages\/([^/]+)\/(.+)$/.exec(decodeURIComponent(url.pathname)) : null;
      if (packed) {
        const source = PACKAGE_NAME.test(packed[1]) ? await packageFile(path.join(packages, packed[1]), packed[2]) : null;
        const file = source ? await readFile(source).catch(() => null) : null;
        if (!file) response.writeHead(404).end("not found");
        else response.writeHead(200, { "content-type": source.endsWith(".json") ? "application/json" : "application/octet-stream", "content-length": file.byteLength, "cache-control": "no-store" }).end(file);
        return;
      }
      // The figures of organs and bodies: made now where this one was never asked for, and never the same twice.
      const figure = bodies ? /^\/made\/([0-9a-f]{32})\/([a-z0-9-]+)\.([a-z]+)\.bin$/.exec(url.pathname) : null;
      if (figure) {
        const [, key, name, grain] = figure;
        if ((await bodyKeys(bodies))[`bodies/${name}.${grain}.bin`] !== key) {
          response.writeHead(404).end("not found");
          return;
        }
        const file = await readFile(await bodyFile(name, grain, bodies));
        response.writeHead(200, { "content-type": "application/octet-stream", "content-length": file.byteLength, "cache-control": "no-store" }).end(file);
        return;
      }
      // Replays are served beside the page, as the published artifact serves them.
      const run = /^\/runs\/([a-z0-9.-]+\.json)$/.exec(url.pathname);
      if (run) {
        const file = await readFile(path.join(runs, run[1])).catch(() => null);
        if (!file) response.writeHead(404).end("not found");
        else response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" }).end(file);
        return;
      }
      // The landing's cards (their faces and their details) and stills, beside the page as they are published.
      if (url.pathname === "/cards.json" || url.pathname === "/cards.details.json" || url.pathname.startsWith("/stills/")) {
        const source = (await landingFiles({ cardsPath: cards })).files.find((file) => `/${file.path}` === url.pathname)?.source;
        const file = source ? await readFile(source).catch(() => null) : null;
        if (!file) response.writeHead(404).end("not found");
        else response.writeHead(200, { "content-type": url.pathname.endsWith(".json") ? "application/json" : url.pathname.endsWith(".png") ? "image/png" : "image/jpeg", "cache-control": "no-store" }).end(file);
        return;
      }
      // A machine's file is served beside the page too, as it is published.
      if (url.pathname.startsWith("/machines/") || url.pathname.startsWith("/models/") || url.pathname.startsWith("/shapes/") || url.pathname.startsWith("/catalogue/") || url.pathname.startsWith("/laws/")) {
        if (!machined.size) await list();
        const source = machined.get(url.pathname);
        const file = shapePacked.get(url.pathname) ?? (source ? await readFile(source).catch(() => null) : null);
        if (!file) response.writeHead(404).end("not found");
        else response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" }).end(file);
        return;
      }
      // The species' own proteins are served beside the page too, as they are published.
      if (url.pathname.startsWith("/proteins/")) {
        if (!evidence) await list();
        const source = beside.get(url.pathname);
        const file = evidence.get(url.pathname) ?? (source ? await readFile(source).catch(() => null) : null);
        if (!file) response.writeHead(404).end("not found");
        else response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" }).end(file);
        return;
      }
      if (url.pathname === "/") {
        const preparedScene = await list();
        const content = await buildPage({ preparedScene, runsDir: runs, cardsPath: cards, three: offline ? THREE_LOCAL : THREE_CDN });
        // The page is told where this server keeps play packages; a published page is told nothing, and offers none.
        // And where it keeps the figures of organs and bodies, in the words a release's page has them in (src/core/files.js).
        const figures = bodies ? `<script type="application/json" id="${FILES_ELEMENT}">${JSON.stringify({ format: FILES_FORMAT, store: MADE, files: await bodyKeys(bodies) })}</script>` : "";
        const html = wrap(content, { theme: url.searchParams.get("theme"), head: `${REPORTER}${packages ? '<meta name="cells-packages" content="/packages/">' : ""}${figures}` });
        response.writeHead(200, {
          "content-type": "text/html; charset=utf-8",
          "content-security-policy": contentSecurityPolicy({ local: true }),
          "cache-control": "no-store",
        });
        response.end(html);
        return;
      }
      response.writeHead(404).end("not found");
    } catch (error) {
      log(`[server] ${error.stack || error}`);
      response.writeHead(500, { "content-type": "text/plain" }).end(String(error.stack || error));
    }
  });
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2);
  const value = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
  const port = Number(value("--port", 4173));
  const server = createServer({ scene: value("--scene", DEFAULT_SCENE), runs: value("--runs", DEFAULT_RUNS), packages: value("--packages", DEFAULT_PACKAGES), offline: args.includes("--offline"), proteins: args.includes("--no-proteins") ? null : DEFAULT_PROTEINS });
  server.listen(port, "127.0.0.1", () => console.log(`Cells visualizer at http://127.0.0.1:${port}/  (Ctrl+C to stop)`));
}
