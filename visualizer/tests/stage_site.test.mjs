// The site's release of the viewer (tools/stage_site.mjs; docs/HOSTING_AND_API.md, sections 9, 10 and 12), on a made-up
// staged folder of a few small files and a page that names the two outside addresses the real page names: the page
// inside a release is the staged page but for the declared insertions and rewrites, each counted; every other file is
// the same bytes; release.json lists exactly what stands; a release is written once; the pointer step copies root.html
// and nothing else; a count other than the expected stops the staging; and no path of the machine is written. The site's
// words are the page's own (its scene's About words, its script's views), its head carries the link-preview tags and the
// structured data (no author, no publisher), its text without script stands ahead of the page, and its root files (robots.txt
// that never closes /r/, the sitemap, llms.txt) go to the root with the pointer. Also the host profile's reader
// (src/core/host.js), and the deploy example's content policy against the staging's own. And the play packages a release
// carries (docs/HOSTING_AND_API.md, section 11): exactly the site's list's, each the packager's own (a fixture packed by
// tools/make_site_packages.mjs), its files the same bytes, their list made as the local server makes one, the host profile
// naming their folder; and each way a package is refused by the staging, by name, with nothing written; a package made by
// a maker of the checkout (a test's own, in its scratch), and one carried and not listed (named nowhere a visitor or a
// reader is led, said in release.json and the list the page reads, left off the landing). And the page of an
// unlisted experiment each release writes (no analytics, not to be indexed, no referrer), its pointer's step of its own,
// the owner's tool of its folders (tools/unlisted_experiment.mjs), and the example server's route of it.
// No browser and no world: about 1 second, and some 10 seconds more for the packages (the packager, and the two validators
// on each case that reaches them), and some 6 more for the package a maker makes and the release that does not list it
// (11 s for the packages' test at a load of 50). And the caches a staging keeps: packages kept by every file they were
// made from (a maker and a source package made, kept, and made again after each of three changes: about 5 s), and
// compressed copies kept by their file's bytes (three more stagings of the small release: under a second). And the site's
// store (section 12): each file the page fetches, the packages, three.js, the fonts and the page's script and scene, each at
// the address its content gives, named by the files block or by the page; one tree staged twice shares every object and the
// second writes none; a changed file has a new address and the object before stands; an address taken by other bytes is
// refused and never written over; store is no release's id; the retention leaves the store; and a release held to its
// list finds a store object of it changed, gone or more than listed (planted). About 3 seconds more, no browser.
//
//   node --test tests/stage_site.test.mjs

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { chmod, cp, mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";
import { bodyFiles } from "../tools/lib/body_files.mjs";
import { THREE_CDN, THREE_VERSION, minified, threeBeside, wrap } from "../tools/lib/build_page.mjs";
import { COVER_WAIT, DESCRIPTION, FILES_FORMAT, SCENE_NAME, SCRIPT_NAME, NOSCRIPT_STYLE, PLAUSIBLE_SCRIPT, ROOT_FILES, SHARE, SITE, STORE_ADDRESS, TITLE, UNLISTED_POINTER, filesBlock, folderListing, inlineScripts, jpegSize, keyRefusal, moveUnlistedTo, movePointerTo, packageAddress, unlistedHead, pageColours, pageWords, retain, sharePicture, siteCover, siteHead, sitePolicy, siteStyle, siteText, stageRelease, storeAddress, storeReport, structuredData, verifyRelease } from "../tools/stage_site.mjs";
import { HOST_DEFAULTS, UUID_V4, hostProfile, readHost, unlistedIdOf } from "../src/core/host.js";
import { filesBlock as pageFilesBlock } from "../src/core/files.js";
import { checkUnlisted, newUnlisted, rootRefusal } from "../tools/unlisted_experiment.mjs";
import { LIST_FORMAT, makeSitePackages, readPackageList } from "../tools/lib/site_packages.mjs";
import { CHECK_FORMAT, wholeCheckNeeded } from "../tools/lib/site_passed.mjs";
import { listedPackages } from "../src/ui/landing.js";
import { listPackages } from "../tools/serve.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const quiet = () => {};
const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");
// The real page's link to Google Fonts, as src/page.html writes it.
const FONTS_LINK = readFileSync(path.join(ROOT, "src", "page.html"), "utf8").split("\n").find((line) => line.includes("fonts.googleapis.com"));
// The page's own sheet (src/page.css), its first style: the site's first paint takes its colours from it.
const PAGE_CSS = readFileSync(path.join(ROOT, "src", "page.css"), "utf8");
// The stand-in for three.js the tests stage (setUp), in its two files, and where the store holds each: a file object, by its bytes,
// written short, the first naming the second by its address there.
const [, CORE_CDN] = threeBeside(THREE_CDN);
const THREE_PLAIN = { "three.core.js": "// The core.\nexport const Vector3 = 1;\n", "three.module.js": 'import { Vector3 } from "./three.core.js";\nexport * from "./three.core.js";\nexport const twice = Vector3 * 2;\n' };
const CORE_BYTES = await minified(THREE_PLAIN["three.core.js"]);
const hashOf = (bytes) => sha(bytes).slice(0, 32);
const CORE_AT = storeAddress(hashOf(CORE_BYTES), "three.core.js");
const THREE_BYTES = (await minified(THREE_PLAIN["three.module.js"])).replaceAll("./three.core.js", CORE_AT);
const THREE_AT = storeAddress(hashOf(THREE_BYTES), "three.module.min.js");
// The fonts (the tracked vendor/fonts/): a folder object, by its listing; its sheet's address in the store.
const fontsListing = () => folderListing(Object.entries(snapshotSync(path.join(ROOT, "vendor", "fonts"))).map(([name, digest]) => ({ path: name, sha256: digest })));
const FONTS_AT = () => storeAddress(hashOf(fontsListing()), "fonts", true);
/** A store object's file on disk, from its address (/r/store/<hash>/<name>[/<path>]). */
const inStore = (site, address) => path.join(site, ...address.split("/").filter(Boolean));
/** Every file under a folder, with its hash, at once (for the fonts' listing). */
function snapshotSync(folder, prefix = "") {
  const found = {};
  for (const entry of readdirSync(path.join(folder, prefix), { withFileTypes: true })) {
    const name = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) Object.assign(found, snapshotSync(folder, name));
    else found[name] = sha(readFileSync(path.join(folder, name)));
  }
  return found;
}
/** The store object a release lists under `key`. */
const objectOf = (record, key) => record.store.objects.find((object) => object.key === key);
// The tracked About words, which a staged page's scene must carry, and a scene that carries them with the map's own record.
const ABOUT = JSON.parse(readFileSync(path.join(ROOT, "data", "site", "about.json"), "utf8"));
const REVISION = "abc12345".repeat(5);
const SCENE = (about = ABOUT) => JSON.stringify({ format: "cells.visualizer.scene@1", meta: { revision: "abc12345", dirty: false, as_of: "2026-11-19", source_base_url: `https://github.com/Eidosoma/Cells/blob/${REVISION}/`, own_source_base_url: "https://github.com/Eidosoma/Cells/blob/visualizer/" }, ...(about ? { about } : {}) });
// The page's views as its script lists them (src/ui/viewer.js, LENSES), bundled.
const VIEWS = [["cell", "Scope"], ["machines", "Machines"], ["proteins", "Proteins"], ["engine", "Engine"], ["laws", "Laws"], ["experiments", "Experiments"]];
const LENSES = (views = VIEWS) => `var LENSES = [\n${views.map(([id, label]) => `  { id: "${id}", label: "${label}", short: "${label}", make: () => null },`).join("\n")}\n];\n`;

/** A page as the export writes it (no document of its own), whose module script imports three.js twice. */
const PAGE = (scene = SCENE(), link = FONTS_LINK, lenses = LENSES()) =>
  `<title>Cells</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n${link}\n<style>\n${PAGE_CSS}\n</style>\n\n<cells-viewer id="cells-viewer">\n  <p class="boot" id="cells-boot">Loading…</p>\n  <script type="application/json">${scene}</script>\n</cells-viewer>\n\n<script>\n  setTimeout(function () {}, 9000);\n</script>\n<script type="module">\nimport "${CORE_CDN}";\nimport * as three_star from "${THREE_CDN}";\nimport {\n  Vector3\n} from "${THREE_CDN}";\n${lenses}customElements.define("cells-viewer", class extends HTMLElement {});\n</script>\n`;
// One card in one band, with a level and a verdict, as the landing reads it (src/replay/landing.js).
const CARDS = JSON.stringify({ format: "cells.visualizer.experiment_cards@2", bands: [{ id: "judged", label: "Judged", cards: ["c1"] }], details: "cards.details.json", cards: [{ id: "c1", band: "judged", kind: "standing", title: "FR-1: a closed compartment", standing: { status: "registered", level: { label: "Registered pass or judgement", says: "…" } }, record: [{ says: "…", verdict: { passed: true, count: { passed: 44, of: 44, unit: "judged criteria" }, day: { date: "2026-11-18" } } }] }] });

const BESIDE = {
  "runs/sheet--a.json": '{"format":"cells.visualizer.replay@1","run":"sheet--a"}',
  "runs/sheet--a.parts.json": '{"format":"cells.visualizer.replay_parts@1","parts":[]}',
  "proteins/worm/shelves.json": '{"format":"cells.visualizer.species_proteins@1"}',
  "cards.json": CARDS,
  "cards.details.json": '{"format":"cells.visualizer.experiment_card_details@1","cards":[]}',
  // The Laws library's Lean claims, beside the page since 16 December 2026 (a staging refused the file while this
  // fixture had none).
  "laws/claims.json": '{"format":"cells.visualizer.lean_claims@1","claims":[]}',
  "stills/sheet.jpg": Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0, 1, 2, 3, 0xff, 0xd9]),
  // The machines' shapes in a pack, as the export publishes them (lib/build_page.mjs, shapePacks; 13 December 2026: a staging
  // refused them while this fixture had none).
  "shapes/pack-animals-ions.json": JSON.stringify({ format: "cells.visualizer.machine-shapes@1", shapes: { "shapes/animals.kv1-3.json": { format: "cells.visualizer.machine-shape@1", unit_nm: 0.01, meshes: [{ id: "chain-A", vertices: Array.from({ length: 300 }, (_, k) => (k * 37) % 500), triangles: Array.from({ length: 300 }, (_, k) => k % 100) }] } } }),
};

/** A made-up staged folder, a stand-in for three.js in node_modules, and an empty site. */
async function setUp({ page = PAGE(), beside = BESIDE, version = THREE_VERSION } = {}) {
  const folder = await mkdtemp(path.join(os.tmpdir(), "stage-site-"));
  const staged = path.join(folder, "publish-v1");
  for (const [name, text] of Object.entries({ "cells-architecture.html": page, "upload-1.json": '[{"path":"cards.json"}]', ...beside })) {
    await mkdir(path.dirname(path.join(staged, name)), { recursive: true });
    await writeFile(path.join(staged, name), text);
  }
  const three = path.join(folder, "three");
  await mkdir(path.join(three, "build"), { recursive: true });
  await writeFile(path.join(three, "package.json"), JSON.stringify({ name: "three", version }));
  for (const [name, text] of Object.entries(THREE_PLAIN)) await writeFile(path.join(three, "build", name), text);
  await writeFile(path.join(three, "LICENSE"), "The MIT License\n");
  return { folder, staged, three, site: path.join(folder, "site") };
}

/** Every file under a folder, with its hash: { "r/v1/index.html": "…" }. */
async function snapshot(folder, prefix = "") {
  const found = {};
  if (!existsSync(path.join(folder, prefix))) return found;
  for (const entry of await readdir(path.join(folder, prefix), { withFileTypes: true })) {
    const name = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) Object.assign(found, await snapshot(folder, name));
    else found[name] = sha(await readFile(path.join(folder, name)));
  }
  return found;
}

test("a release holds the staged page but for the declared insertions and the two counted rewrites, its script and scene as file objects of the store that it names, and every other file as it was", async () => {
  const { folder, staged, three, site } = await setUp();
  try {
    const before = await snapshot(staged);
    const { record } = await stageRelease({ staged, site, id: "v1", date: "2026-11-19", three, log: quiet });
    const release = path.join(site, "r", "v1");
    const page = await readFile(path.join(staged, "cells-architecture.html"), "utf8");
    const index = await readFile(path.join(release, "index.html"), "utf8");
    // Two rewrites, each counted: the address of each of three.js's files as often as the module imports it, the fonts' link once.
    assert.deepEqual([THREE_CDN, CORE_CDN].map((at) => page.split(at).length - 1), [2, 1]);
    // The two rewrites write the store's addresses (a module's import and a sheet's link are the page's own, and no files
    // block reaches them): three.js's file objects, and the sheet in the fonts' folder object.
    const body = page.replaceAll(THREE_CDN, THREE_AT).replace(CORE_CDN, CORE_AT).replace(FONTS_LINK, `<link rel="stylesheet" href="${FONTS_AT()}fonts.css">`);
    const words = pageWords(page), share = await sharePicture();
    // The files block: each file the page fetches beside it, by the path it asks for it at, with its object's hash.
    const block = Object.fromEntries(Object.entries(BESIDE).map(([name, content]) => [name, hashOf(Buffer.from(content))]));
    // The page a shell: its module script, as the rewrites leave it and written short, a file object named by <script type="module" src>; its
    // scene, as staged, a file object named by the viewer's element's src (the viewer fetches it where its element holds no
    // scene); nothing else of the page changed. Put back, they give the whole page as it was wrapped before the store.
    const [moduleWhole, moduleCode] = /<script type="module">([\s\S]*?)<\/script>/.exec(body);
    const served = await minified(moduleCode, { notice: `This script holds add-on modules of three.js ${THREE_VERSION}, under its licence:\n\nThe MIT License\n` });
    const scriptAt = storeAddress(hashOf(served), SCRIPT_NAME), sceneAt = storeAddress(hashOf(SCENE()), SCENE_NAME);
    const head = siteHead("v1", words, { share, files: block, first: { script: scriptAt, three: [THREE_AT, CORE_AT], scene: sceneAt } }), text = siteText("v1", words);
    // The three files the first picture waits for, asked for by the head and each as the page asks for it, or the browser would fetch it twice.
    assert.ok(head.includes(`<link rel="modulepreload" href="${scriptAt}"><link rel="modulepreload" href="${THREE_AT}"><link rel="modulepreload" href="${CORE_AT}"><link rel="preload" as="fetch" crossorigin="anonymous" href="${sceneAt}">`));
    assert.deepEqual([scriptAt, sceneAt].map((address) => address.split("/").pop()), ["viewer.js", "scene.json"]);
    const shell = body.replace(moduleWhole, `<script type="module" src="${scriptAt}"></script>`).replace('<cells-viewer id="cells-viewer">', `<cells-viewer id="cells-viewer" src="${sceneAt}">`).replace(`<script type="application/json">${SCENE()}</script>`, "");
    assert.equal(index, wrap(shell, { lang: "en", head, before: `${text}\n${siteCover(words)}` }), "the page is wrapped as the artifact host wraps it, with lang, the site's head, the text without script and the cover ahead of it, its script and scene named at their addresses, and nothing else");
    assert.equal(await readFile(inStore(site, scriptAt), "utf8"), served, "the script, the page's own module as the rewrites leave it, written short, three.js's licence before it");
    assert.ok(served.startsWith("/*!\nThis script holds") && served.includes("The MIT License") && !/^\s*\/\/ /m.test(served));
    assert.deepEqual([record.shell.plain_script.sha256, record.shell.first_files], [sha(moduleCode), [scriptAt, THREE_AT, CORE_AT, sceneAt]]);
    assert.equal(await readFile(inStore(site, sceneAt), "utf8"), SCENE(), "the scene, the page's own JSON block as staged");
    assert.equal(index.replace(`<script type="module" src="${scriptAt}"></script>`, moduleWhole).replace(` src="${sceneAt}">`, `>`).replace('<p class="boot" id="cells-boot">Loading…</p>\n  \n', `<p class="boot" id="cells-boot">Loading…</p>\n  <script type="application/json">${SCENE()}</script>\n`), wrap(body, { lang: "en", head, before: `${text}\n${siteCover(words)}` }));
    assert.ok(!/<script type="module">|<script type="application\/json">\{"format":"cells\.visualizer\.scene/.test(index), "no inline module and no scene left in the page");
    assert.deepEqual(record.store.objects.filter((object) => object.role).map((object) => [object.role, object.key, object.address, object.format]), [["the page's module script", null, scriptAt, null], ["the page's scene", null, sceneAt, "cells.visualizer.scene@1"]]);
    assert.deepEqual([record.shell.script, record.shell.scene, record.shell.pages["index.html"]], [scriptAt, sceneAt, Buffer.byteLength(index)]);
    // The head, in its order: the title, the description, the site's address as canonical, a link's preview (its picture the
    // release's own, 1200 by 630, no words over it), the structured data, the text's style, the host profile, the files block.
    assert.deepEqual([...head.matchAll(/<(title|meta|link|script|style)\b([^>]*)>/g)].map((match) => (/(?:name|property|rel|type)="([^"]+)"/.exec(match[2])?.[1] || match[1])), ["title", "description", "canonical", "modulepreload", "modulepreload", "modulepreload", "preload", "og:type", "og:site_name", "og:title", "og:description", "og:url", "og:image", "og:image:type", "og:image:width", "og:image:height", "og:image:alt", "twitter:card", "application/ld+json", "style", "style", "application/json", "application/json"]);
    // The files block, directly after the host profile and outside the viewer's element (whose first JSON block is its scene).
    const blockText = `<script type="application/json" id="cells-files">${JSON.stringify({ format: FILES_FORMAT, store: "/r/store/", files: Object.fromEntries(Object.entries(block).sort(([a], [b]) => (a < b ? -1 : 1))) })}</script>`;
    assert.equal(filesBlock(block), blockText);
    assert.ok(head.endsWith(`</script>${blockText}`) && /id="cells-host">[^<]*<\/script><script type="application\/json" id="cells-files">/.test(head), "the block directly after the host profile");
    assert.ok(index.indexOf(blockText) < index.indexOf("</head>") && index.split('id="cells-files"').length === 2, "once, in the head");
    assert.ok(Object.values(JSON.parse(/id="cells-files">([^<]*)</.exec(index)[1]).files).every((hash) => /^[0-9a-f]{32}$/.test(hash)));
    assert.ok(head.startsWith(`<title>${TITLE}</title><meta name="description" content="${DESCRIPTION}"><link rel="canonical" href="${SITE}">`));
    for (const [name, value] of [["og:url", SITE], ["og:image", `${SITE}r/v1/${SHARE}`], ["og:image:width", "1200"], ["og:image:height", "630"], ["og:title", TITLE], ["twitter:card", "summary_large_image"]]) assert.ok(head.includes(`="${name}" content="${value}"`), name);
    assert.ok(!/twitter:(site|creator)/.test(head), "no account is named");
    // The structured data: the site and its source code, each value true of the tree; the one name in it is the credit's
    // organisation, the site's publisher and the source code's author, and nothing more.
    const data = JSON.parse(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/.exec(head)[1]);
    assert.deepEqual(data, structuredData(words));
    assert.deepEqual(data["@graph"].map((item) => [item["@type"], item.name]), [["WebSite", "Cells"], ["SoftwareSourceCode", "Cells"]]);
    assert.equal(data["@graph"][0].url, SITE);
    assert.equal(data["@graph"][1].codeRepository, "https://github.com/Eidosoma/Cells");
    assert.equal(data["@graph"][1].license, `https://github.com/Eidosoma/Cells/blob/${REVISION}/LICENSE`, "the licence at the map's revision");
    const by = { "@type": "Organization", name: ABOUT.credit.organisation };
    assert.deepEqual([data["@graph"][0].publisher, data["@graph"][1].author], [by, by]);
    assert.deepEqual([data["@graph"][0].author, data["@graph"][1].publisher], [undefined, undefined]);
    assert.ok(!/"(creator|copyrightHolder|maintainer|contributor|funder|sponsor|email|telephone|sameAs|logo)"|"Person"/.test(JSON.stringify(data)), "no other name, contact or address of anyone");
    // The text without script: the About words whole, the source code in a new tab, the six views by the page's own names.
    for (const words_ of [...ABOUT.lead, ...ABOUT.reading, ...ABOUT.views, ABOUT.credit].map((item) => item.text)) assert.ok(text.includes(words_), words_.slice(0, 40));
    assert.ok(text.startsWith('<section id="cells-text"') && text.includes('<h1 id="cells-text-title">Cells</h1>'));
    assert.ok(text.includes('<a href="https://github.com/Eidosoma/Cells" target="_blank" rel="noopener noreferrer">Source code</a>'));
    assert.ok(!/LICENSE|licence/.test(text), "no licence link, as the page's About has none");
    assert.deepEqual([...text.matchAll(/<a href="https:\/\/cells\.eidosoma\.ai\/\?lens=([a-z]+)">([^<]+)<\/a>/g)].map((match) => [match[1], match[2]]), VIEWS);
    assert.ok(text.includes("Map: As of 19 Nov 2026 · main abc12345. Release: v1."), "what the page knows of itself");
    assert.ok(!/<script/.test(text), "the text runs nothing");
    // While the page loads (20 November 2026, the owner's choice): with script, a cover of the page's background with one
    // ring and a status in the page's own words; no word of the About text seen or reached until the page has drawn, or
    // until the cover's wait is over, by the sheet alone; without script, the text at once and no cover. The colours of the
    // first paint are the page's own, light and dark, by the same rules as its sheet. The site adds no script that runs.
    const cover = siteCover(words);
    assert.equal(cover, '<div id="cells-cover" role="status" aria-labelledby="cells-cover-words"><div class="cells-ring" aria-hidden="true"></div><span class="cells-words" id="cells-cover-words">Loading…</span></div>');
    assert.ok(!ABOUT.lead.some((words_) => cover.includes(words_)) && !/<a\b|<script/.test(cover), "no word of the About text, no link and no script in the cover");
    const colours = { light: { bg: "#eef2f6", fg: "#12283a", muted: "#566878", accent: "#1f6fd0" }, dark: { bg: "#0b151e", fg: "#e6edf3", muted: "#95a6b7", accent: "#5b9dee" } };
    assert.deepEqual(pageColours(page), colours, "src/page.css's own values (its :root and its dark theme)");
    const style = siteStyle(colours);
    assert.ok(head.includes(`<style>${style}</style><noscript><style>${NOSCRIPT_STYLE}</style></noscript>`), "the style, then what a reader with no script gets in its place, in the head");
    for (const part of [':root{--site-bg:#eef2f6;--site-fg:#12283a;--site-muted:#566878;--site-accent:#1f6fd0;', '@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--site-bg:#0b151e;--site-fg:#e6edf3;--site-muted:#95a6b7;--site-accent:#5b9dee;', ':root[data-theme="dark"]{--site-bg:#0b151e;', "body{background:var(--site-bg);color:var(--site-fg)}", "visibility:hidden;animation:cells-site-through 0s 20s forwards", "animation:cells-site-gone 0s 20s forwards", "@media (prefers-reduced-motion:reduce){#cells-cover .cells-ring{border-color:var(--site-accent);animation:cells-site-fade", "@keyframes cells-site-through{to{visibility:visible}}@keyframes cells-site-gone{to{visibility:hidden}}"]) assert.ok(style.includes(part), part);
    assert.equal(COVER_WAIT, 20);
    assert.ok(!/#[0-9a-f]{3,8}(?![0-9a-f])/i.test(style.replace(/--site-[a-z]+:#[0-9a-f]{6}(33)?/g, "")), "no colour but the page's own");
    assert.equal(NOSCRIPT_STYLE, "#cells-text{visibility:visible;animation:none}#cells-cover{display:none}");
    assert.ok(PAGE_CSS.includes(':root:not([data-theme="light"]) {\n    --bg: #0b151e;') && PAGE_CSS.includes(':root[data-theme="dark"] {\n  --bg: #0b151e;'), "the page's sheet has the dark values under both rules, as the site's style does");
    assert.deepEqual(inlineScripts(index), inlineScripts(body).filter((script) => script.type === "classic"), "the site adds no script that runs (the content policy's hashes are the page's own); its module runs from its address in the store, which script-src 'self' allows");
    assert.ok(sitePolicy().includes("script-src 'self'") && sitePolicy({ unlisted: true }).includes("script-src 'self'"));
    assert.deepEqual([moduleCode, served].map((code) => [THREE_AT, CORE_AT].map((at) => code.split(at).length - 1)), [[2, 1], [2, 1]], "the script imports three.js at its addresses in the store");
    assert.deepEqual([THREE_AT, CORE_AT].map((at) => index.split(at).length), [2, 2], "the shell imports nothing: it names each of three.js's files once, to have it asked for");
    assert.ok(!/cdnjs\.cloudflare\.com|fonts\.googleapis\.com|fonts\.gstatic\.com|\.\/vendor\//.test(index), "no address of the two other parties is left, nor of a release's own vendor/");
    assert.deepEqual(record.rewrites.map((item) => [item.what, item.count, item.to]), [["three.js", 2, THREE_AT], ["three.js", 1, CORE_AT], ["fonts", 1, `${FONTS_AT()}fonts.css`]]);
    const root = await readFile(path.join(release, "root.html"), "utf8");
    assert.ok(!index.includes(PLAUSIBLE_SCRIPT), "the staged preview leaves out analytics");
    assert.equal(root.split(PLAUSIBLE_SCRIPT).length - 1, 1, "the live page loads the shared tracker once");
    const rootWithoutTracker = root.replace(/<script async src="https:\/\/plausible\.io\/[^"]+"><\/script>\n<script>window\.plausible = [\s\S]*?plausible\.init\(\);<\/script>/, "");
    assert.equal(rootWithoutTracker, index.replace(`<title>${TITLE}`, `<base href="/r/v1/"><title>${TITLE}`));
    // Every other file of the staged folder, the same bytes, as a file object of the store at the address the block gives
    // (store, its hash, its own last segment), and no longer in the release's folder; the staging's own list left out.
    for (const [name, content] of Object.entries(BESIDE)) {
      const address = `${STORE_ADDRESS}${block[name]}/${path.posix.basename(name)}`;
      assert.equal(objectOf(record, name).address, address, name);
      assert.deepEqual(await readFile(inStore(site, address)), Buffer.from(content), name);
      assert.ok(!existsSync(path.join(release, name)), `${name} is no longer in the release's folder`);
    }
    assert.ok(!existsSync(path.join(release, "upload-1.json")) && !existsSync(path.join(release, "vendor")));
    // three.js and its licence, file objects; the fonts, one folder object (its sheet names its files relatively), whole.
    assert.deepEqual([await readFile(inStore(site, THREE_AT), "utf8"), await readFile(inStore(site, CORE_AT), "utf8")], [THREE_BYTES, CORE_BYTES]);
    assert.deepEqual([...THREE_BYTES.matchAll(/from\s*"([^"]+)"/g)].map((match) => match[1]), [CORE_AT, CORE_AT], "the first names the second at the address the page names it by: one copy, asked for once");
    assert.deepEqual(["three.module.min.js", "three.core.js"].map((name) => objectOf(record, `vendor/three/${THREE_VERSION}/${name}`).address), [THREE_AT, CORE_AT]);
    assert.equal(await readFile(inStore(site, objectOf(record, `vendor/three/${THREE_VERSION}/LICENSE`).address), "utf8"), "The MIT License\n");
    assert.equal(objectOf(record, "vendor/fonts/").address, FONTS_AT());
    assert.deepEqual(await snapshot(inStore(site, FONTS_AT())), snapshotSync(path.join(ROOT, "vendor", "fonts")), "the fonts' folder, whole, nothing renamed");
    // The store holds exactly the objects the release lists, each at its address; every object's bytes are its files' own.
    const objects = record.store.objects;
    assert.deepEqual(Object.keys(await snapshot(path.join(site, "r", "store"))).sort(), objects.flatMap((object) => (object.kind === "file" ? [object.address] : object.files.map((file) => `${object.address}${file.path}`))).map((address) => address.slice("/r/store/".length)).sort());
    assert.ok(objects.every((object) => object.written === true), "a store that held nothing: every object written by this staging");
    // release.json lists exactly the files that stand in the release's folder, with their bytes, hashes and formats, and
    // every store object the release uses, by its key, with its address, bytes, SHA-256 and format.
    const stands = await snapshot(release);
    delete stands["release.json"];
    const listed = JSON.parse(await readFile(path.join(release, "release.json"), "utf8"));
    assert.equal(listed.format, "cells.visualizer.release@1");
    assert.deepEqual(Object.fromEntries(listed.files.map((file) => [file.path, file.sha256])), stands);
    assert.deepEqual(Object.keys(stands).sort(), ["index.html", "llms.txt", "robots.txt", "root.html", "share.jpg", "sitemap.xml", "unlisted.html"], "the release's own folder: its pages, its picture, its root files");
    for (const file of listed.files) assert.equal(file.bytes, (await readFile(path.join(release, file.path))).length, file.path);
    assert.deepEqual(listed.store.objects.filter((object) => !object.role).map((object) => object.key).sort(), ["vendor/fonts/", ...["LICENSE", "three.core.js", "three.module.min.js"].map((name) => `vendor/three/${THREE_VERSION}/${name}`), ...Object.keys(BESIDE)].sort());
    for (const [name, content] of Object.entries(BESIDE)) assert.deepEqual([objectOf(listed, name).bytes, objectOf(listed, name).sha256], [Buffer.byteLength(content), sha(Buffer.from(content))], name);
    assert.equal(objectOf(listed, "runs/sheet--a.json").format, "cells.visualizer.replay@1");
    assert.equal(objectOf(listed, "shapes/pack-animals-ions.json").format, "cells.visualizer.machine-shapes@1", "a pack of the shapes, listed by its format");
    assert.equal(listed.files.find((file) => file.path === "index.html").format, null);
    assert.equal(objectOf(listed, "vendor/fonts/").listing_sha256, sha(fontsListing()), "the fonts' folder object by its listing");
    assert.deepEqual([listed.block.format, listed.block.store, listed.block.keys, listed.block.unlisted_keys], [FILES_FORMAT, "/r/store/", Object.keys(BESIDE).length, Object.keys(BESIDE).length]);
    assert.deepEqual(await verifyRelease(release), []);
    assert.deepEqual([listed.release, listed.date, listed.staged.folder, listed.engine.revision], ["v1", "2026-11-19", "publish-v1", "abc12345"]);
    assert.equal(listed.staged.page.sha256, sha(Buffer.from(page)));
    assert.ok(listed.viewer.commit === null || /^[0-9a-f]{40}$/.test(listed.viewer.commit));
    assert.match(listed.viewer.note, /where the site's staging ran; the page was built where its staged folder was made/, "the commit is the staging's, and the record says so");
    assert.deepEqual(listed.inline_scripts, inlineScripts(root), "the live page sets the manifest's inline-script hashes");
    assert.deepEqual(listed.inline_scripts.map((script) => script.type), ["classic", "classic"], "the tracker download, the module (a file of the store) and JSON blocks are excluded");
    // The share picture, the tracked one; the site's root files, made from the page's words and this release.
    assert.deepEqual(await readFile(path.join(release, SHARE)), await readFile(path.join(ROOT, "data", "site", "share.jpg")));
    assert.deepEqual(jpegSize(await readFile(path.join(release, SHARE))), { width: 1200, height: 630 });
    assert.deepEqual(listed.site.root_files, ROOT_FILES);
    const robots = await readFile(path.join(release, "robots.txt"), "utf8");
    assert.match(robots, /^User-agent: \*\nAllow: \/\n/m);
    assert.ok(!/^Disallow:\s*\S/m.test(robots), "robots.txt closes nothing, /r/ least of all");
    assert.match(robots, new RegExp(`^Sitemap: ${SITE.replace(/[.]/g, "\\.")}sitemap\\.xml$`, "m"));
    assert.equal(await readFile(path.join(release, "sitemap.xml"), "utf8"), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n  <url><loc>${SITE}</loc><lastmod>2026-11-19</lastmod></url>\n</urlset>\n`);
    const llms = await readFile(path.join(release, "llms.txt"), "utf8");
    assert.ok(llms.startsWith(`# Cells\n\n> ${DESCRIPTION}\n`));
    // Each file named at its address as it now is: the release's own in its folder, the store's in the store.
    const at = (name) => `${SITE}${objectOf(listed, name).address.slice(1)}`;
    for (const line of [`- [Scope](${SITE}?lens=cell): `, `[release.json](${SITE}r/v1/release.json)`, `[cards.json](${at("cards.json")})`, `Each card whole (its standing's sources, the record's items, the rows' references) is in [cards.details.json](${at("cards.details.json")}).`, "- FR-1: a closed compartment. Level: Registered pass or judgement. Verdict: passed, 44 of 44 judged criteria, 18 Nov 2026.", `- cells.visualizer.replay@1: [runs/sheet--a.json](${at("runs/sheet--a.json")})`, `in the site's store (${SITE}r/store/) each at its address there`, "- [EXPERIMENT_CARDS.md](https://github.com/Eidosoma/Cells/blob/visualizer/visualizer/schema/EXPERIMENT_CARDS.md)", "- [Source code](https://github.com/Eidosoma/Cells), under the MIT licence", `\n${ABOUT.credit.text}\n`]) assert.ok(llms.includes(line), line);
    assert.ok(!/r\/v1\/(?:cards|runs|shapes|stills|proteins|laws|vendor)/.test(llms), "no file of the store is named at an address in the release's folder");
    // The staged folder is only read, and no path of the machine stands in any file written.
    assert.deepEqual(await snapshot(staged), before);
    const places = [folder, ROOT, os.homedir(), "/home/", "/mnt/", "/Users/"];
    for (const name of Object.keys(await snapshot(site))) {
      const text = (await readFile(path.join(site, name))).toString("latin1");
      for (const place of places) assert.ok(!text.includes(place), `${name} names ${place}`);
    }
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("a release is written once: a second staging into the same id is refused and changes nothing", async () => {
  const { folder, staged, three, site } = await setUp();
  try {
    await stageRelease({ staged, site, id: "v1", three, log: quiet });
    const before = await snapshot(site);
    await assert.rejects(stageRelease({ staged, site, id: "v1", three, log: quiet }), /exists.*written once/);
    const cli = spawnSync(process.execPath, [path.join(ROOT, "tools", "stage_site.mjs"), "--staged", staged, "--site", site, "--id", "v1", "--three", three, "--no-packages"], { encoding: "utf8" });
    assert.equal(cli.status, 1);
    assert.match(cli.stderr, /^refused: the release v1 exists/);
    // Where the site's list names packages, the command asks for them (--packages) or for none (--no-packages), and writes nothing.
    const unsaid = spawnSync(process.execPath, [path.join(ROOT, "tools", "stage_site.mjs"), "--staged", staged, "--site", site, "--id", "v2", "--three", three], { encoding: "utf8" });
    assert.equal(unsaid.status, 1);
    assert.match(unsaid.stderr, /^refused: the site's list names replay packages: give --packages DIR/);
    assert.deepEqual(await snapshot(site), before);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("the pointer step checks the release, copies its root.html over the pointer with its compressed copies and nothing else, and says which release it left", async () => {
  const { folder, staged, three, site } = await setUp();
  try {
    await stageRelease({ staged, site, id: "v1", three, log: quiet });
    await stageRelease({ staged, site, id: "v2", three, log: quiet, compress: true });
    assert.equal((await snapshot(site))["index.html"], undefined, "staging never moves the pointer");
    const said = [];
    await movePointerTo({ site, id: "v1", log: (line) => said.push(line) });
    const before = await snapshot(site);
    const moved = await movePointerTo({ site, id: "v2", log: (line) => said.push(line) });
    const after = await snapshot(site);
    assert.deepEqual(moved, { left: "v1", now: "v2", root: ROOT_FILES, removed: [] });
    assert.match(said.join("\n"), /there was no pointer before[\s\S]*wrote robots\.txt, sitemap\.xml, llms\.txt at the site's root, v2's own[\s\S]*the pointer left v1 and names v2/);
    // The pointer and its two compressed copies, which a server sends in its place, and the site's root files: the release's
    // own, and nothing else.
    const changed = Object.keys(after).filter((name) => after[name] !== before[name]).sort();
    assert.ok(changed.every((name) => ["index.html", "index.html.br", "index.html.gz", ...ROOT_FILES].includes(name)) && changed.includes("index.html.br"), `only the pointer, its copies and the root files changed (${changed})`);
    assert.equal(after["index.html"], after["r/v2/root.html"]);
    for (const kind of ["br", "gz"]) assert.equal(after[`index.html.${kind}`], after[`r/v2/root.html.${kind}`], `the pointer's ${kind} copy is the release's`);
    for (const name of ROOT_FILES) assert.equal(after[name], after[`r/v2/${name}`], `the root's ${name} is the release's`);
    // A release whose files no longer match its release.json does not get the pointer (one of its own files here; a store
    // object of it, in the store's own test below).
    const touched = path.join(site, "r", "v1", "llms.txt");
    await chmod(touched, 0o644);
    await writeFile(touched, "# Cells, changed\n");
    await assert.rejects(movePointerTo({ site, id: "v1", log: quiet }), /no longer matches its release\.json.*llms\.txt/);
    assert.equal((await snapshot(site))["index.html"], after["index.html"]);
    assert.equal((await snapshot(site))["index.html.br"], after["index.html.br"]);
    // Back to a release staged without compressed copies: the copies beside the pointer are the other release's, and go.
    await stageRelease({ staged, site, id: "v3", three, log: quiet });
    await movePointerTo({ site, id: "v3", log: quiet });
    const back = await snapshot(site);
    assert.equal(back["index.html"], back["r/v3/root.html"]);
    assert.ok(!("index.html.br" in back) && !("index.html.gz" in back), "no compressed copy of another release's page is left beside the pointer");
    for (const name of ROOT_FILES) assert.equal(back[name], back[`r/v3/${name}`]);
    // A release staged before the root files (an older one, and before the store: its files in its own folder, its
    // release.json naming no store) still releases: the root then holds none of another release's.
    const old = path.join(site, "r", "v0");
    await mkdir(old);
    for (const name of ["root.html", "index.html"]) await writeFile(path.join(old, name), await readFile(path.join(site, "r", "v3", name)));
    await writeFile(path.join(old, "cards.json"), BESIDE["cards.json"]);
    const files = [];
    for (const name of ["root.html", "index.html", "cards.json"]) {
      const bytes = await readFile(path.join(old, name));
      files.push({ path: name, bytes: bytes.length, sha256: sha(bytes), format: null });
    }
    await writeFile(path.join(old, "root.html"), (await readFile(path.join(old, "root.html"), "utf8")).replace('"release":"v3"', '"release":"v0"'));
    files[0] = { path: "root.html", bytes: (await readFile(path.join(old, "root.html"))).length, sha256: sha(await readFile(path.join(old, "root.html"))), format: null };
    await writeFile(path.join(old, "release.json"), JSON.stringify({ format: "cells.visualizer.release@1", release: "v0", date: "2026-11-01", files }));
    const oldSaid = [];
    await movePointerTo({ site, id: "v0", log: (line) => oldSaid.push(line) });
    const gone = await snapshot(site);
    assert.ok(ROOT_FILES.every((name) => !(name in gone)), "none of the root files of the release before is left");
    assert.match(oldSaid.join("\n"), /v0 holds no robots\.txt, sitemap\.xml, llms\.txt[\s\S]*removed robots\.txt, sitemap\.xml, llms\.txt from the site's root[\s\S]*the pointer left v3 and names v0/);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("a candidate that passed the whole check and is staged again needs the short one alone; a changed or a missing object, a changed page or file of the viewer, a failed row, a check cut short and a candidate of another head each bring the whole back, in words", async () => {
  const { folder, staged, three, site } = await setUp();
  const TREE = "1".repeat(40), recordOf = (id) => path.join(site, "r", id, "release.json");
  // The viewer's files as the staging names them: this checkout's own may hold changes while the test runs, and has no name then.
  const nameTree = async (id, tree = TREE) => {
    await chmod(recordOf(id), 0o644);
    const release = JSON.parse(await readFile(recordOf(id), "utf8"));
    release.viewer.tree = tree;
    await writeFile(recordOf(id), JSON.stringify(release));
    return sha(await readFile(recordOf(id)));
  };
  try {
    await stageRelease({ staged, site, id: "v8-c1", three, log: quiet, date: "2027-01-01", compress: true });
    await stageRelease({ staged, site, id: "v8", three, log: quiet, date: "2027-01-02" });
    const passed = { format: CHECK_FORMAT, release: "v8-c1", release_sha256: await nameTree("v8-c1"), viewer_tree: TREE, whole: true, ended: true, rows: [{ name: "a row", ok: true }] };
    await nameTree("v8");
    const ask = (change = {}, { id = "v8", tree = TREE } = {}) => wholeCheckNeeded({ site, id, record: { ...passed, ...change }, tree });
    assert.equal(await ask(), null, "the same page, staged again on another day, needs the short check alone");
    // The record: whole, to its end, with no failed row, of a release that stands as it was checked.
    assert.match(await ask({ rows: [{ name: "a row", ok: true }, { name: "the page opened", ok: false }] }), /had 1 row that failed \(the page opened\)/);
    assert.match(await ask({ rows: [] }), /had no rows/);
    assert.match(await ask({ whole: false }), /did not run every row/);
    assert.match(await ask({ ended: false }), /did not run every row/);
    assert.match(await ask({ format: "cells.visualizer.site_check@1" }), /does not say which release/);
    assert.match(await ask({ release: "v7-c1" }), /v7-c1 no longer stands/);
    assert.match(await ask({ release_sha256: sha("another") }), /is not the release that was checked/);
    assert.match(await ask({}, { id: "v8-c1" }), /is of v8-c1 itself/);
    // The viewer's files: the release's, those of the check that passed, and those of the check that asks.
    for (const change of [() => ask({ viewer_tree: "2".repeat(40) }), () => ask({}, { tree: null }), async () => (await nameTree("v8", "2".repeat(40)), ask())]) assert.match(await change(), /the viewer's files are not the same/);
    await nameTree("v8");
    // Another head's candidate: a file the page fetches is another, and its page with it.
    await writeFile(path.join(staged, "runs/sheet--a.json"), '{"format":"cells.visualizer.replay@1","run":"sheet--b"}');
    await stageRelease({ staged, site, id: "v9", three, log: quiet, date: "2027-01-02" });
    await nameTree("v9");
    assert.match(await ask({}, { id: "v9" }), /the store's objects are not v8-c1's: .* 1 of them other \(runs\/sheet--a\.json\)/);
    // A page of the release changed in what is neither its name nor its date, its own list made to agree.
    const list = JSON.parse(await readFile(recordOf("v8"), "utf8")), page = path.join(site, "r/v8/root.html"), as = await readFile(page, "utf8");
    await chmod(page, 0o644);
    await writeFile(page, as.replace("</head>", "<!-- more --></head>"));
    const more = await readFile(page);
    await writeFile(recordOf("v8"), JSON.stringify({ ...list, files: list.files.map((file) => (file.path === "root.html" ? { ...file, bytes: more.length, sha256: sha(more) } : file)) }));
    assert.match(await ask(), /root\.html differs from v8-c1's in more than the release's name and date/);
    await writeFile(page, as);
    await writeFile(recordOf("v8"), JSON.stringify(list));
    assert.equal(await ask(), null);
    // An object of the store changed where it stands, and one gone.
    const object = inStore(site, objectOf(list, "runs/sheet--a.json").address), was = await readFile(object);
    await chmod(object, 0o644);
    await writeFile(object, "{}");
    assert.match(await ask(), /v8-c1 is not what its release\.json lists: .*sheet--a/);
    await rm(object);
    assert.match(await ask(), /sheet--a\.json is listed and not there/);
    await writeFile(object, was);
    assert.equal(await ask(), null);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("the finer shapes are the site's alone: each held to the tree's shape it stands for, an object of the store, and named to the page by the files block", async () => {
  const { folder, staged, three, site } = await setUp();
  try {
    const name = "ecoli.translocon.json", fineShapes = path.join(folder, "fine");
    const plain = JSON.parse(await readFile(path.join(ROOT, "data", "catalogue", "shapes", name), "utf8")), text = JSON.stringify({ ...plain, finer: { of: name } });
    await mkdir(fineShapes);
    await writeFile(path.join(fineShapes, name), text);
    // And the figures of organs and bodies, made of their forms (here a ball's) and kept for the next staging, by the same road.
    const forms = path.join(folder, "forms"), bodies = { bodiesDir: forms, madeDir: path.join(folder, "made") };
    await mkdir(forms);
    await writeFile(path.join(forms, "ball.json"), JSON.stringify({ unit_um: 1, tissue_on: { x: 0, z: 0, on: "ball" }, skins: [{ name: "ball", kind: "skin", of: "body", cells: 20, forms: [{ ball: { at: [0, 0, 0], size: [5, 5, 5] } }] }] }));
    await stageRelease({ staged, site, id: "v1", date: "2026-11-19", three, fineShapes, bodies, compress: true, log: quiet });
    const index = await readFile(path.join(site, "r", "v1", "index.html"), "utf8"), address = storeAddress(hashOf(Buffer.from(text)), name);
    assert.ok(index.includes(`"shapes-fine/${name}":"${hashOf(Buffer.from(text))}"`), "the files block names it");
    assert.equal(await readFile(inStore(site, address), "utf8"), text);
    const { files } = JSON.parse(/id="cells-files">([^<]*)</.exec(index)[1]), figure = inStore(site, storeAddress(files["bodies/ball.fine.bin"], "ball.fine.bin"));
    assert.deepEqual([await readFile(figure), Object.keys(files).filter((key) => key.startsWith("bodies/")).length], [await readFile((await bodyFiles(bodies)).files[0].source), 2]);
    assert.ok((await readFile(`${figure}.br`)).length < (await readFile(figure)).length, "with its compressed copies");
    await writeFile(path.join(fineShapes, name), JSON.stringify({ ...plain, finer: { of: name }, meshes: plain.meshes.slice(1) }));
    await assert.rejects(stageRelease({ staged, site, id: "v2", date: "2026-11-19", three, fineShapes, log: quiet }), /the finer shapes: ecoli\.translocon\.json is not the same surfaces as the shape in the tree/);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("a page, a folder or node_modules other than expected stops the staging, and nothing is written", async () => {
  const cases = [
    // One more occurrence of three.js's address than the module imports (here in the scene's words).
    [{ page: PAGE(`{"format":"cells.visualizer.scene@1","note":"${THREE_CDN}"}`) }, /names three\.js's address 3 times, and its module script imports it 2 times/],
    // The fonts named twice.
    [{ page: PAGE(undefined, `${FONTS_LINK}\n<!-- https://fonts.gstatic.com -->`) }, /names Google Fonts 2 times/],
    // A weight the site's sheet does not hold.
    [{ page: PAGE(undefined, FONTS_LINK.replace("wght@400;500;600", "wght@400;700")) }, /asks for Inter at 700/],
    // A file the export does not publish.
    [{ beside: { ...BESIDE, "notes.txt": "not published" } }, /1 file\(s\) the export does not publish, for one notes\.txt/],
    // Another file under laws/ than the claims' own.
    [{ beside: { ...BESIDE, "laws/pieces.json": '{"format":"cells.visualizer.laws@1"}' } }, /1 file\(s\) the export does not publish, for one laws\/pieces\.json/],
    // A machine's shape one file a machine, which the export publishes only in its pack since 13 December 2026.
    [{ beside: { ...BESIDE, "shapes/animals.kv1-3.json": '{"format":"cells.visualizer.machine-shape@1"}' } }, /1 file\(s\) the export does not publish, for one shapes\/animals\.kv1-3\.json/],
    // A package of the spatial replay (docs/spatial_replay_v2/, decision 5): a private one and one with no licence are refused by
    // name and by reason; a public one is not staged yet either.
    [{ beside: { ...BESIDE, "packages/kept/experiment_package.json": JSON.stringify({ format: "cells.experiment_package@3", visibility: "private", licence: "MIT" }) } }, /packages\/kept is marked private: only a package marked public is staged, and a private one is played through the local server only\.$/],
    [{ beside: { ...BESIDE, "packages/bare/experiment_package.json": JSON.stringify({ format: "cells.experiment_package@3", visibility: "public" }) } }, /packages\/bare states no licence/],
    [{ beside: { ...BESIDE, "packages/open/experiment_package.json": JSON.stringify({ format: "cells.experiment_package@3", visibility: "public", licence: "MIT" }) } }, /packages\/open is a play package of the spatial replay standing in the staged folder: a package enters a release by the site's list \(data\/site\/packages\.json\) and --packages alone/],
    // A package of an earlier revision of the contract (@2), which this viewer no longer reads, is a file the export
    // does not publish, and is refused as one.
    [{ beside: { ...BESIDE, "packages/older/experiment_package.json": JSON.stringify({ format: "cells.experiment_package@2", visibility: "public", licence: "MIT" }) } }, /1 file\(s\) the export does not publish, for one packages\/older\/experiment_package\.json/],
    [{ beside: { ...BESIDE, "cards.json": JSON.stringify({ cards: [
      { id: "tissue", kind: "replay", replay: { opens: { experiment: "missing-tissue" } } },
    ] }) } }, /replay cards have no opening view in this export: tissue/],
    // Another three.js in node_modules than the page names.
    [{ version: "0.171.0" }, /names three\.js [0-9.]+ and node_modules holds 0\.171\.0/],
    // A page without the About words, or with other words than the tracked file's: the site would say what its page does not.
    [{ page: PAGE(SCENE(null)) }, /carries no About words/],
    [{ page: PAGE(SCENE({ ...ABOUT, lead: ABOUT.lead.slice(1) })) }, /are not data\/site\/about\.json as it stands/],
    // A page whose script does not list its views once, or lacks a view the words name.
    [{ page: PAGE(undefined, undefined, "") }, /lists its views 0 times/],
    [{ page: PAGE(undefined, undefined, LENSES(VIEWS.slice(0, 5))) }, /name the view experiments, and the page's script lists no such view/],
    // A page whose sheet gives no dark theme, or which says nothing while it loads: the cover has no colours or words of its own.
    [{ page: PAGE().replace(':root[data-theme="dark"] {', ":root.dark {") }, /gives no dark --bg, dark --fg, dark --muted, dark --accent/],
    [{ page: PAGE().replace('<p class="boot" id="cells-boot">Loading…</p>', "") }, /says nothing while it loads/],
    // A page the shell cannot be made from (section 12): two module scripts, a viewer's element with no scene in it or one
    // that already names a scene by its address.
    [{ page: `${PAGE()}<script type="module">\nconsole.log(1);\n</script>\n` }, /the page holds 2 module scripts: one is what the site's staging writes to the store as viewer\.js/],
    [{ page: PAGE().replace('<cells-viewer id="cells-viewer">', '<cells-viewer id="cells-viewer" src="scene.json">') }, /already names a scene by its address \(src\)/],
    [{ page: PAGE().replace('<cells-viewer id="cells-viewer">', '<cells-viewer id="cells-viewer">\n  <script type="application/json">{}</script>') }, /the page's viewer's element holds 2 JSON blocks: one, its scene, is what the site's staging writes to the store as scene\.json/],
  ];
  for (const [given, refusal] of cases) {
    const { folder, staged, three, site } = await setUp(given);
    try {
      await assert.rejects(stageRelease({ staged, site, id: "v1", three, log: quiet }), refusal);
      assert.deepEqual(await snapshot(site), {}, `nothing is written (${refusal})`);
    } finally {
      await rm(folder, { recursive: true, force: true });
    }
  }
  // The export's own list (--files, cells-architecture.files.json), as the site's staging is given it: the folder with its pack of
  // shapes is staged; a list that does not name the pack is refused, and nothing is written.
  {
    const { folder, staged, three, site } = await setUp();
    try {
      const list = path.join(folder, "cells-architecture.files.json");
      await writeFile(list, JSON.stringify(Object.fromEntries(Object.keys(BESIDE).map((name) => [name, `out/${name}`]))));
      const { record } = await stageRelease({ staged, site, id: "v1", three, log: quiet, files: list });
      assert.ok(record.store.objects.some((object) => object.key === "shapes/pack-animals-ions.json"), "the pack is staged by the export's list");
      await writeFile(list, JSON.stringify(Object.fromEntries(Object.keys(BESIDE).filter((name) => !name.startsWith("shapes/")).map((name) => [name, `out/${name}`]))));
      const before = await snapshot(site);
      await assert.rejects(stageRelease({ staged, site, id: "v2", three, log: quiet, files: list }), /the staged folder is not the export's list: 1 more \(shapes\/pack-animals-ions\.json\)/);
      assert.deepEqual(await snapshot(site), before, "nothing more is written");
    } finally {
      await rm(folder, { recursive: true, force: true });
    }
  }
  // A share picture that is not 1200 by 630, or whose record names another picture or says nothing of what it shows.
  const { folder, staged, three, site } = await setUp();
  try {
    const small = path.join(folder, "small.jpg"), record = path.join(folder, "share.json");
    await writeFile(small, Buffer.from([0xff, 0xd8, 0xff, 0xc0, 0, 17, 8, 0x01, 0x3b, 0x02, 0x58, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1, 0xff, 0xd9]));
    assert.deepEqual(jpegSize(await readFile(small)), { width: 600, height: 315 });
    await writeFile(record, JSON.stringify({ sha256: sha(await readFile(small)), alt: "A picture." }));
    await assert.rejects(stageRelease({ staged, site, id: "v1", three, log: quiet, share: { file: small, record } }), /not a JPEG of 1200 by 630 \(it is 600 by 315\)/);
    await writeFile(record, JSON.stringify({ sha256: "0".repeat(64), alt: "A picture." }));
    await assert.rejects(stageRelease({ staged, site, id: "v1", three, log: quiet, share: { record } }), /record does not name this picture/);
    assert.deepEqual(await snapshot(site), {});
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("compressed copies unpack to their files, kept copies are the same bytes as made ones, and the retention lists what lies beyond the newest, never the pointer's release, and never the store", async () => {
  const { folder, staged, three, site } = await setUp();
  try {
    const { record } = await stageRelease({ staged, site, id: "v1", date: "2026-11-01", three, log: quiet, compress: true });
    const release = path.join(site, "r", "v1");
    const copies = record.files.filter((file) => file.br || file.gz);
    assert.ok(copies.some((file) => file.path === "index.html") && !copies.some((file) => /\.(jpg|woff2)$/.test(file.path)), "HTML, JSON, JavaScript and CSS, not pictures or fonts");
    for (const file of copies) {
      const raw = await readFile(path.join(release, file.path));
      if (file.br) assert.deepEqual(zlib.brotliDecompressSync(await readFile(path.join(release, `${file.path}.br`))), raw, file.path);
      if (file.gz) assert.deepEqual(zlib.gunzipSync(await readFile(path.join(release, `${file.path}.gz`))), raw, file.path);
    }
    // The store's objects have theirs, beside each file (a folder object's inside it, beside its file): a pack of the shapes
    // and the fonts' sheet; not a picture or a font.
    const storeFiles = (one) => one.store.objects.flatMap((object) => (object.kind === "file" ? [object] : object.files.map((file) => ({ ...file, address: `${object.address}${file.path}` }))));
    const storeCopies = storeFiles(record).filter((file) => file.br || file.gz);
    assert.ok(objectOf(record, "shapes/pack-animals-ions.json").br && objectOf(record, "vendor/fonts/").files.some((file) => file.path === "fonts.css" && file.br), "a pack of the shapes and the fonts' sheet have their copies");
    assert.ok(!storeCopies.some((file) => /\.(jpg|woff2)$/.test(file.address)), "not pictures or fonts");
    for (const file of storeCopies) {
      const raw = await readFile(inStore(site, file.address));
      if (file.br) assert.deepEqual(zlib.brotliDecompressSync(await readFile(`${inStore(site, file.address)}.br`)), raw, file.address);
      if (file.gz) assert.deepEqual(zlib.gunzipSync(await readFile(`${inStore(site, file.address)}.gz`)), raw, file.address);
    }
    // Kept copies (--compress-cache): three stagings, each into a site of its own (an object that stands in a store is never
    // written again, so never compressed again either), from one cache of copies: twice, then once with one byte of a file
    // changed. Each file's copies are the same bytes as a staging without the cache makes of the same file; the second
    // staging takes from the cache every copy of a file whose bytes it compressed before (the store's objects; the release's
    // own pages name its id, so they are new bytes each time); the changed file is compressed anew, and only it.
    const cache = path.join(folder, "compressed");
    const counted = (lines) => lines.map((line) => /; (\d+) files' copies kept from an earlier staging, (\d+) compressed/.exec(line)).filter(Boolean).reduce(([kept, made], match) => [kept + Number(match[1]), made + Number(match[2])], [0, 0]);
    const copiesOf = async (one, at) => {
      const rows = [];
      for (const file of one.files.filter((item) => item.br || item.gz)) rows.push([file.sha256, ...(await Promise.all(["br", "gz"].map(async (kind) => (file[kind] ? sha(await readFile(path.join(at, "r", one.release, `${file.path}.${kind}`))) : null))))]);
      for (const file of storeFiles(one).filter((item) => item.br || item.gz)) rows.push([file.sha256, ...(await Promise.all(["br", "gz"].map(async (kind) => (file[kind] ? sha(await readFile(`${inStore(at, file.address)}.${kind}`)) : null))))]);
      return rows;
    };
    const plain = Object.fromEntries((await copiesOf(record, site)).map(([raw, br, gz]) => [raw, [br, gz]]));
    const sameAsPlain = (rows) => rows.filter(([raw]) => plain[raw]).length > 0 && rows.filter(([raw]) => plain[raw]).every(([raw, br, gz]) => plain[raw][0] === br && plain[raw][1] === gz);
    const stagedInto = async (id) => {
      const said = [], into = path.join(folder, `site-${id}`);
      const result = await stageRelease({ staged, site: into, id, date: "2026-11-01", three, log: (line) => said.push(line), compress: true, compressCache: cache });
      return { ...result, counts: counted(said), at: into };
    };
    const first = await stagedInto("k1");
    const second = await stagedInto("k2");
    const [cold, warm] = [first.counts, second.counts];
    assert.equal(cold[0], 0, "a cache that holds nothing keeps nothing");
    assert.ok(warm[0] > 0 && warm[0] + warm[1] === cold[0] + cold[1] && warm[1] < cold[1], `the second staging takes from the cache what it compressed before (cold ${cold}, warm ${warm})`);
    for (const one of [first, second]) assert.ok(sameAsPlain(await copiesOf(one.record, one.at)), `${one.record.release}: the same copies as without the cache`);
    const changedName = (await readdir(staged)).find((name) => name.endsWith(".json") && !name.startsWith("upload-"));
    await writeFile(path.join(staged, changedName), `${await readFile(path.join(staged, changedName), "utf8")} `);
    const third = await stagedInto("k3");
    assert.equal(third.counts[1], warm[1] + 1, `the file with a changed byte (${changedName}) is compressed anew, and only it (warm ${warm}, changed ${third.counts})`);
    const file = objectOf(third.record, changedName);
    assert.ok(file && (file.br || file.gz), changedName);
    const raw = await readFile(inStore(third.at, file.address));
    if (file.br) assert.deepEqual(zlib.brotliDecompressSync(await readFile(`${inStore(third.at, file.address)}.br`)), raw, changedName);
    if (file.gz) assert.deepEqual(zlib.gunzipSync(await readFile(`${inStore(third.at, file.address)}.gz`)), raw, changedName);
    // The retention, in the first site: the releases beyond the newest, never the pointer's; the store is no release, and
    // nothing of it is counted or removed.
    for (const [id, date] of [["v2", "2026-11-02"], ["v3", "2026-11-03"], ["v10", "2026-11-03"]]) await stageRelease({ staged, site, id, date, three, log: quiet });
    await movePointerTo({ site, id: "v1", log: quiet });
    const store = path.join(site, "r", "store"), storeBefore = await snapshot(store), said = [];
    assert.deepEqual(await retain({ site, keep: 2, log: (line) => said.push(line) }), { kept: ["v10", "v3"], beyond: ["v2"] });
    assert.ok(existsSync(path.join(site, "r", "v2")), "listed, not removed");
    assert.ok(said.some((line) => /the store \(r\/store\/\) is no release: not counted, and nothing of it is removed/.test(line)) && !said.some((line) => /\bstore \(/.test(line) && /beyond|kept:/.test(line)), said.join(" | "));
    await retain({ site, keep: 2, remove: true, log: quiet });
    assert.deepEqual((await readdir(path.join(site, "r"))).sort(), ["store", "v1", "v10", "v3"]);
    assert.deepEqual(await snapshot(store), storeBefore, "--retain --remove leaves the store as it was, the removed release's objects with it");
    for (const id of ["v1", "v3", "v10"]) assert.deepEqual(await verifyRelease(path.join(site, "r", id)), [], id);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("the store: a file staged twice has one address and is written once; a changed file has a new address and the object before stands as it was; what no release names is listed and never removed", async () => {
  const { folder, staged, three, site } = await setUp();
  try {
    const store = path.join(site, "r", "store");
    const first = await stageRelease({ staged, site, id: "a", date: "2026-12-21", three, log: quiet, compress: true });
    const afterFirst = await snapshot(store), said = [];
    const second = await stageRelease({ staged, site, id: "b", date: "2026-12-21", three, log: (line) => said.push(line), compress: true });
    // One tree staged twice: every object at the same address; the second staging wrote none, and the store is as the first left it.
    const addresses = (one) => one.record.store.objects.map((object) => [object.key, object.address]);
    assert.deepEqual(addresses(second), addresses(first));
    assert.deepEqual([first.store.written.length, first.store.standing.length], [new Set(first.record.store.objects.map((object) => object.address)).size, 0]);
    assert.deepEqual([second.store.written, second.store.standing.length], [[], first.store.written.length]);
    assert.ok(first.record.store.objects.every((object) => object.written) && second.record.store.objects.every((object) => object.written === false));
    assert.deepEqual(await snapshot(store), afterFirst, "the second staging wrote nothing into the store");
    assert.ok(said.some((line) => /: \d+ objects the release uses .*; 0 written now \(0 files, 0\.00 MB, with their compressed copies\), \d+ standing already, each held to its bytes/.test(line)), said.join(" | "));
    assert.deepEqual(second.record.totals.store.written, { objects: 0, files: 0, bytes: 0 });
    // One file changed: a new address for it alone, written; the object before untouched; each release as its list has it.
    const key = "runs/sheet--a.json";
    await writeFile(path.join(staged, key), '{"format":"cells.visualizer.replay@1","run":"sheet--a","changed":true}');
    const third = await stageRelease({ staged, site, id: "c", date: "2026-12-21", three, log: quiet, compress: true });
    const before = objectOf(first.record, key), after = objectOf(third.record, key);
    assert.notEqual(after.address, before.address);
    assert.deepEqual(third.store.written, [after.address], "the changed file's object alone is written");
    const now = await snapshot(store);
    for (const [name, digest] of Object.entries(afterFirst)) assert.equal(now[name], digest, `${name} stands as it was`);
    for (const id of ["a", "b", "c"]) assert.deepEqual(await verifyRelease(path.join(site, "r", id)), [], id);
    // What no release standing in r/ names, once a and b are gone: listed, and nothing removed.
    for (const id of ["a", "b"]) await rm(path.join(site, "r", id), { recursive: true, force: true });
    const report = await storeReport({ site, log: quiet });
    assert.deepEqual(report.unnamed.map((object) => object.address), [before.address]);
    assert.ok(report.objects.length === new Set(third.record.store.objects.map((object) => object.address)).size + 1 && !report.left.length);
    assert.deepEqual(await snapshot(store), now, "the listing removes nothing");
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("the store: an address that stands with other bytes is refused and never written over; store is no release's id; a release held to its list fails where a store object of it is changed or gone", async () => {
  // Planted in the store after a first staging, each refused by the next staging before anything is written.
  const plant = async (file, bytes) => {
    await chmod(file, 0o644).catch(() => {});
    await writeFile(file, bytes);
  };
  const cases = [
    ["a file object with other bytes", (site, record) => plant(inStore(site, objectOf(record, "cards.json").address), '{"format":"cells.visualizer.experiment_cards@2","cards":[]}'), /\/r\/store\/[0-9a-f]{32}\/cards\.json stands in the store with other bytes than cards\.json: an object is written once and never changed, and an address taken by other bytes is refused, never written over/],
    ["a file of a folder object with other bytes", (site, record) => plant(path.join(inStore(site, objectOf(record, "vendor/fonts/").address), "fonts.css"), "/* changed */"), /\/fonts\/ stands in the store with other bytes in fonts\.css than vendor\/fonts\/fonts\.css/],
    ["a file more in a folder object", (site, record) => writeFile(path.join(inStore(site, objectOf(record, "vendor/fonts/").address), "notes.txt"), "x"), /\/fonts\/ stands in the store with notes\.txt, which is no file of vendor\/fonts\//],
    ["a compressed copy that unpacks to other bytes", (site, record) => plant(`${inStore(site, objectOf(record, "shapes/pack-animals-ions.json").address)}.br`, zlib.brotliCompressSync("{}")), /pack-animals-ions\.json\.br stands in the store beside \/r\/store\/[0-9a-f]{32}\/pack-animals-ions\.json and does not unpack to its bytes/],
  ];
  for (const [name, change, refusal] of cases) {
    const { folder, staged, three, site } = await setUp();
    try {
      const { record } = await stageRelease({ staged, site, id: "v1", three, log: quiet, compress: true });
      await change(site, record);
      const before = await snapshot(site);
      await assert.rejects(stageRelease({ staged, site, id: "v2", three, log: quiet, compress: true }), refusal, name);
      assert.deepEqual(await snapshot(site), before, `nothing written, nothing written over (${name})`);
      assert.ok((await verifyRelease(path.join(site, "r", "v1"))).length > 0, `the release before finds it too (${name})`);
    } finally {
      await rm(folder, { recursive: true, force: true });
    }
  }
  const { folder, staged, three, site } = await setUp();
  try {
    const { record } = await stageRelease({ staged, site, id: "v1", three, log: quiet, compress: true });
    const release = path.join(site, "r", "v1");
    // store is never a release's id, nor a pointer's.
    await assert.rejects(stageRelease({ staged, site, id: "store", three, log: quiet }), /store is the name of the site's store \(r\/store\/, shared by the releases\), never a release's id/);
    const cli = spawnSync(process.execPath, [path.join(ROOT, "tools", "stage_site.mjs"), "--staged", staged, "--site", site, "--id", "store", "--three", three, "--no-packages"], { encoding: "utf8" });
    assert.equal(cli.status, 1);
    assert.match(cli.stderr, /^refused: store is the name of the site's store/);
    await assert.rejects(movePointerTo({ site, id: "store", log: quiet }), /store is the site's store, not a release/);
    await assert.rejects(moveUnlistedTo({ site, id: "store", log: quiet }), /store is the site's store, not a release/);
    // Planted after staging, each found by the release's own check (verifyRelease, and --verify) and by the pointer's step;
    // each undone before the next.
    assert.deepEqual(await verifyRelease(release), []);
    const fileAt = objectOf(record, "cards.json").address, fonts = objectOf(record, "vendor/fonts/").address, still = objectOf(record, "stills/sheet.jpg").address, pack = objectOf(record, "shapes/pack-animals-ions.json").address;
    assert.ok(!objectOf(record, "stills/sheet.jpg").br && objectOf(record, "shapes/pack-animals-ions.json").br);
    const undo = async (file) => {
      const bytes = await readFile(file).catch(() => null);
      return async () => {
        await rm(file, { force: true });
        if (bytes) await writeFile(file, bytes);
      };
    };
    const plants = [
      ["a file object changed", inStore(site, fileAt), (file) => plant(file, "{}"), `${fileAt} is not the file its release.json lists`],
      ["a file object gone", inStore(site, fileAt), (file) => rm(file), `${fileAt} is listed and not there`],
      ["a file of a folder object changed", path.join(inStore(site, fonts), "fonts.css"), (file) => plant(file, "/* changed */"), `${fonts}fonts.css is not the file its release.json lists`],
      ["a file more in a folder object", path.join(inStore(site, fonts), "notes.txt"), (file) => writeFile(file, "x"), `${fonts}notes.txt stands in the store's object and its release.json does not list it`],
      ["a compressed copy beside a file object that its list does not name", `${inStore(site, still)}.br`, (file) => writeFile(file, zlib.brotliCompressSync(Buffer.alloc(10))), `${still}.br stands beside the store's object and its release.json does not list it`],
      ["a listed compressed copy changed", `${inStore(site, pack)}.br`, (file) => plant(file, zlib.brotliCompressSync("{}")), `${pack}.br is not the file its release.json lists`],
      ["release.json naming an address that is not its object's content", path.join(release, "release.json"), async (file) => plant(file, (await readFile(file, "utf8")).replace(fileAt, `${STORE_ADDRESS}${"0".repeat(32)}/cards.json`)), `${STORE_ADDRESS}${"0".repeat(32)}/cards.json is not the address of what release.json lists there (its hash is not its bytes')`],
    ];
    for (const [name, file, change, found] of plants) {
      const back = await undo(file);
      await change(file);
      const problems = await verifyRelease(release);
      assert.ok(problems.includes(found), `${name}: ${problems.join("; ")}`);
      await assert.rejects(movePointerTo({ site, id: "v1", log: quiet }), /no longer matches its release\.json/, name);
      if (name === "a file object changed") {
        const verify = spawnSync(process.execPath, [path.join(ROOT, "tools", "stage_site.mjs"), "--site", site, "--id", "v1", "--verify"], { encoding: "utf8" });
        assert.ok(verify.status === 1 && verify.stdout.includes(found), verify.stdout);
      }
      await back();
      assert.deepEqual(await verifyRelease(release), [], `${name}, undone`);
    }
    const verify = spawnSync(process.execPath, [path.join(ROOT, "tools", "stage_site.mjs"), "--site", site, "--id", "v1", "--verify"], { encoding: "utf8" });
    assert.ok(verify.status === 0 && /held to its release\.json: as listed/.test(verify.stdout), verify.stdout);
    assert.ok(!existsSync(path.join(site, "index.html")), "the pointer never moved");
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("the store's words: a key of the files block in its one form, and a folder object's listing, as sha256sum lists its files", () => {
  for (const key of ["runs/a.json", "packages/demo-patch/", "proteins/worm/names.json", "cards.json"]) assert.equal(keyRefusal(key), null, key);
  for (const [key, words] of [["./runs/a.json", /begins with \.\//], ["/runs/a.json", /begins with \//], ["runs/../a.json", /segment \. or \.\./], ["runs/./a.json", /segment \. or \.\./], ["runs//a.json", /empty segment/], ["packages/demo//", /empty segment/], ["runs/a.json?x=1", /query or a fragment/], ["runs/a.json#x", /query or a fragment/], ["", /no path/], ["runs\\a.json", /backslash/], ["runs/a b.json", /segment "a b\.json", with a character other than/], ["runs/a%20b.json", /segment "a%20b\.json"/], ["runs/a:b.json", /segment "a:b\.json"/], ["runs/é.json", /segment "é\.json"/]]) assert.match(keyRefusal(key) ?? "", words, key);
  // The staging writes a key exactly when the page reads it (src/core/files.js, its own reader of the block): a key the
  // staging wrote and the page refused would turn the whole block off. Each printable ASCII character, a few others, and
  // each form of a path, inside a segment, as a segment, and alone.
  const probes = ["runs/a.json", "packages/demo-patch/", ".", "..", "./a", "/a", "a/", "a//", "a/./b", "a/../b", "a//b", "", "..a", "a..", ".a/", "a.b./"];
  for (const character of [...Array.from({ length: 0x7f - 0x20 }, (_, n) => String.fromCharCode(0x20 + n)), "\t", "\n", "\u00a0", "é", "\u2215", "\ufeff"]) probes.push(`runs/a${character}b.json`, `${character}`, `${character}/`, `x/${character}`);
  for (const key of probes) {
    const read = pageFilesBlock(JSON.stringify({ format: FILES_FORMAT, store: STORE_ADDRESS, files: { [key]: "0".repeat(32) } }));
    assert.equal(keyRefusal(key) === null, read.problem === null && read.files?.get(key) === "0".repeat(32), `the key ${JSON.stringify(key)}: the staging ${keyRefusal(key) === null ? "writes" : "refuses"} it, the page ${read.problem === null ? "reads" : `refuses it (${read.problem})`}`);
  }
  const one = "1".repeat(64), two = "2".repeat(64), three = "3".repeat(64);
  // In the order of the paths' UTF-8 bytes: "B" before "a", and "a.b" before "a/b" ("." is 0x2e, "/" 0x2f).
  assert.equal(folderListing([{ path: "a/b", sha256: one }, { path: "a.b", sha256: two }, { path: "B", sha256: three }]), `${three}  B\n${two}  a.b\n${one}  a/b\n`);
  // The fonts' folder object's hash, as sha256sum gives it from inside the folder (where the tool is there to ask).
  const listed = spawnSync("sh", ["-c", "find . -type f ! -name '*.br' ! -name '*.gz' | sed 's|^\\./||' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-32"], { cwd: path.join(ROOT, "vendor", "fonts"), encoding: "utf8" });
  if (listed.status === 0) assert.equal(listed.stdout.trim(), hashOf(fontsListing()));
});

test("the host profile: no block gives the artifact's defaults, a release's block is read, and a broken one gives the defaults", () => {
  const page = (element) => ({ getElementById: (id) => (id === "cells-host" ? element : null) });
  const block = (text, type = "application/json") => ({ textContent: text, getAttribute: (name) => (name === "type" ? type : null) });
  assert.equal(readHost(page(null)), HOST_DEFAULTS);
  assert.deepEqual({ ...readHost(undefined) }, { format: null, release: null, links: "hash", api: null, packages: null, kind: null, problem: null });
  assert.deepEqual({ ...readHost(page(block('{"format":"cells.visualizer.host@1","release":"v49","links":"query","api":null,"later":1}'))) }, { format: "cells.visualizer.host@1", release: "v49", links: "query", api: null, packages: null, kind: "public", problem: null });
  // The page of an unlisted experiment says so in its profile; an unlisted page that names packages, or a kind of no page, is no profile.
  assert.equal(hostProfile('{"format":"cells.visualizer.host@1","release":"v50","kind":"unlisted"}').kind, "unlisted");
  for (const text of ['{"format":"cells.visualizer.host@1","kind":"private"}', '{"format":"cells.visualizer.host@1","kind":"unlisted","packages":"packages/"}']) assert.ok(hostProfile(text).problem, text);
  // Its experiment's id, read from its own path alone: a version 4 UUID in lower case, the path exactly /experiments/<UUID>/.
  const id = "3f1c9a6e-2b7d-4e8f-9a1b-0c2d3e4f5a6b";
  assert.equal(unlistedIdOf(`/experiments/${id}/`), id);
  for (const pathname of [`/experiments/${id}`, `/experiments/${id}/x`, `/experiments/${id.toUpperCase()}/`, `/experiments/${id.replace("-4e8f", "-1e8f")}/`, `/r/v50/experiments/${id}/`, "/experiments/../", "/"]) assert.equal(unlistedIdOf(pathname), null, pathname);
  // A release that carries packages names their folder, relative to its page; nothing else is taken for one.
  assert.equal(hostProfile('{"format":"cells.visualizer.host@1","release":"v50","links":"query","api":null,"packages":"packages/"}').packages, "packages/");
  for (const text of ["{", "[]", '{"format":"cells.visualizer.host@2"}', '{"format":"cells.visualizer.host@1","links":"all"}', ...["/packages/", "../packages/", "packages", "https://elsewhere.example/packages/", "a/b/"].map((place) => JSON.stringify({ format: "cells.visualizer.host@1", packages: place }))]) {
    const read = hostProfile(text);
    assert.deepEqual([read.release, read.links, read.api, read.packages], [null, "hash", null, null], text);
    assert.ok(read.problem, text);
  }
  assert.ok(readHost(page(block("{}", "text/javascript"))).problem);
});

test("a release carries exactly the site's list's packages, each the packager's own, their list made as the local server makes one; each package refused by name stops the staging", async () => {
  const { folder, staged, three, site } = await setUp();
  try {
    // The list (a test's own: one fixture of the packager's), and the packages made from it by the new step.
    const listFile = path.join(folder, "packages.json");
    await writeFile(listFile, JSON.stringify({ format: LIST_FORMAT, packages: [{ id: "shaft", from: { fixture: "driven-shaft" } }] }));
    const made = path.join(folder, "made");
    await makeSitePackages({ list: readPackageList(listFile), out: made, log: quiet });
    assert.deepEqual(await readdir(made), ["shaft"], "the folder holds exactly the list's packages");
    await assert.rejects(makeSitePackages({ list: readPackageList(listFile), out: made, log: quiet }), /made is not empty/);
    const { record } = await stageRelease({ staged, site, id: "v1", three, log: quiet, compress: true, packages: made, packageList: listFile });
    const release = path.join(site, "r", "v1");
    // A folder object of the store, by its key packages/<id>/: its files the same bytes, nothing inside it renamed (each JSON
    // document with its compressed copies beside it), and nothing else; at the address its listing gives, which the files
    // block names.
    const object = objectOf(record, "packages/shaft/");
    const own = await snapshot(path.join(made, "shaft")), carried = await snapshot(inStore(site, object.address));
    assert.deepEqual(Object.fromEntries(Object.entries(carried).filter(([name]) => !/\.(?:br|gz)$/.test(name))), own);
    assert.equal(object.address, storeAddress(hashOf(folderListing(Object.entries(own).map(([name, digest]) => ({ path: name, sha256: digest })))), "shaft", true));
    // Each JSON document and each binary resource with its compressed copies beside it, where smaller, each unpacking to its file.
    for (const name of Object.keys(own).filter((file) => /\.(?:json|bin)$/.test(file))) {
      const raw = await readFile(path.join(inStore(site, object.address), name));
      if (carried[`${name}.br`]) assert.deepEqual(zlib.brotliDecompressSync(await readFile(path.join(inStore(site, object.address), `${name}.br`))), raw, name);
      if (carried[`${name}.gz`]) assert.deepEqual(zlib.gunzipSync(await readFile(path.join(inStore(site, object.address), `${name}.gz`))), raw, name);
    }
    assert.ok(Object.keys(own).some((name) => name.endsWith(".bin") && carried[`${name}.br`]), "a binary resource has its copy too");
    // The list the page reads stays in the release (it names no store object), the package's folder does not.
    assert.deepEqual((await readdir(path.join(release, "packages"))).sort(), ["index.json", "index.json.br", "index.json.gz"]);
    for (const page of ["index.html", "root.html"]) assert.equal(JSON.parse(/id="cells-files">([^<]*)</.exec(await readFile(path.join(release, page), "utf8"))[1]).files["packages/shaft/"], object.address.split("/")[3], `${page}: the block names the package`);
    assert.ok(!(await readFile(path.join(release, "unlisted.html"), "utf8")).includes('"packages/'), "the unlisted page's block names no package");
    // Their list, as the local server lists a folder of packages (the folder as it stands in the store), and the host profile
    // that names their folder.
    const index = JSON.parse(await readFile(path.join(release, "packages", "index.json"), "utf8"));
    assert.deepEqual(index, { packages: await listPackages(path.dirname(inStore(site, object.address))) });
    assert.deepEqual(index.packages.map((item) => [item.id, item.level]), [["shaft", "play"]]);
    for (const page of ["index.html", "root.html"]) {
      const profile = JSON.parse(/<script type="application\/json" id="cells-host">([\s\S]*?)<\/script>/.exec(await readFile(path.join(release, page), "utf8"))[1]);
      assert.deepEqual(hostProfile(JSON.stringify(profile)).packages, "packages/", page);
      assert.ok(!(await readFile(path.join(release, page), "utf8")).includes('<meta name="cells-packages"'), `${page}: no word of a local server`);
    }
    // What release.json says of them, and that every file of them is one of its files, with its bytes and SHA-256.
    assert.deepEqual([record.packages.list.format, record.packages.cap_bytes, record.packages.release_cap_bytes, record.packages.index], [LIST_FORMAT, 256 * 1024 * 1024, 1024 * 1024 * 1024, "packages/index.json"]);
    assert.deepEqual(record.packages.carried.map((pack) => [pack.id, pack.level, pack.visibility, pack.files]), [["shaft", "play", "public", Object.keys(own).length]]);
    for (const name of Object.keys(own)) assert.ok(object.files.some((file) => file.path === name && file.sha256 === own[name]), name);
    assert.deepEqual(await verifyRelease(release), []);
    const llms = await readFile(path.join(release, "llms.txt"), "utf8");
    assert.ok(llms.includes("## Replay packages") && llms.includes(`(${packageAddress("shaft")})`) && llms.includes(`[packages/shaft/experiment_package.json](${SITE}${object.address.slice(1)}experiment_package.json)`) && !llms.includes(`${SITE}r/v1/packages/shaft/`), "llms.txt says each package, as it says the cards, at its address in the store");
    // A release staged with none says so, and its pages name no packages.
    const { record: none } = await stageRelease({ staged, site, id: "v2", three, log: quiet });
    assert.deepEqual([none.packages, none.host.packages, existsSync(path.join(site, "r", "v2", "packages"))], [null, undefined, false]);

    // Each refused by name, before anything is written: a copy of the packages made, changed in one way.
    const source = path.join(folder, "source");
    assert.equal(spawnSync("python3", ["-I", path.join(ROOT, "tools", "make_replay_fixtures.py"), source, "--only", "driven-shaft"]).status, 0);
    const manifest = JSON.parse(await readFile(path.join(made, "shaft", "experiment_package.json"), "utf8"));
    const rewrite = async (file, text) => {
      await rm(file, { force: true });
      await writeFile(file, text);
    };
    const resource = Object.keys(own).find((name) => name.endsWith(".bin"));
    const cases = [
      ["a folder the list does not name", (dir) => cp(path.join(dir, "shaft"), path.join(dir, "other"), { recursive: true }), /packages\/other is not on the site's list of packages/],
      ["a file beside the packages", (dir) => writeFile(path.join(dir, "notes.txt"), "x"), /packages\/notes\.txt belongs to no package on the site's list/],
      ["a file of no package in its folder", (dir) => writeFile(path.join(dir, "shaft", "notes.json"), "{}"), /packages\/shaft\/notes\.json belongs to no package: the reader's whole check of shaft reads no such file/],
      ["a package marked private", (dir) => rewrite(path.join(dir, "shaft", "experiment_package.json"), JSON.stringify({ ...manifest, visibility: "private" })), /packages\/shaft is marked private/],
      ["a package that states no licence", (dir) => rewrite(path.join(dir, "shaft", "experiment_package.json"), JSON.stringify({ ...manifest, licence: "" })), /packages\/shaft states no licence/],
      ["a source package, not packed", async (dir) => {
        await rm(path.join(dir, "shaft"), { recursive: true, force: true });
        await cp(path.join(source, "driven-shaft"), path.join(dir, "shaft"), { recursive: true });
      }, /packages\/shaft is a package of the level "source"/],
      ["a resource changed after it was made", async (dir) => {
        const bytes = await readFile(path.join(dir, "shaft", resource));
        bytes[0] ^= 1;
        await rewrite(path.join(dir, "shaft", resource), bytes);
      }, /the tools' validator does not find packages\/shaft sound/],
      ["a package the list names that was not made", (dir) => rm(path.join(dir, "shaft"), { recursive: true, force: true }), /the site's list names shaft, and the folder of packages holds no such package/],
      ["a package over the cap", () => {}, /packages\/shaft is [0-9,]+ bytes, over the cap of 10 bytes a package may have on the site/, { packageCap: 10 }],
      ["the release's packages over their cap", () => {}, /over the cap of 10 bytes for one release's packages together/, { packagesCap: 10 }],
    ];
    for (const [k, [name, change, refusal, options = {}]] of cases.entries()) {
      const dir = path.join(folder, `plant-${k}`), into = path.join(folder, `site-${k}`);
      await cp(made, dir, { recursive: true });
      await change(dir);
      await assert.rejects(stageRelease({ staged, site: into, id: "v1", three, log: quiet, packages: dir, packageList: listFile, ...options }), refusal, name);
      assert.deepEqual(await snapshot(into), {}, `nothing is written (${name})`);
    }
    // The list itself, held to its form.
    for (const [list, refusal] of [
      [{ format: "cells.visualizer.site_packages@2", packages: [] }, /is not cells\.visualizer\.site_packages@1/],
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { fixture: "driven-shaft" } }, { id: "a", from: { fixture: "driven-shaft" } }] }, /names a twice/],
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { source: "../elsewhere" } }] }, /made from neither a source package under tests\/engine-packages\/, a fixture by its name, nor a tool/],
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { source: "tests/engine-packages/m0-free-rotor", fixture: "driven-shaft" } }] }, /made from neither/],
      [{ format: LIST_FORMAT, packages: [{ id: "../a", from: { fixture: "driven-shaft" } }] }, /has no id that is a folder's name/],
      // A maker outside tools/, below it, not Python, or beside another place; and `listed` that is not a boolean.
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { maker: "make_demo.py" } }] }, /nor a tool directly under tools\/ by a plain name/],
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { maker: "tools/lib/make_demo.py" } }] }, /nor a tool directly under tools\//],
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { maker: "tools/../make_demo.py" } }] }, /nor a tool directly under tools\//],
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { maker: "tools/make_demo.sh" } }] }, /nor a tool directly under tools\//],
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { maker: "tools/make_demo.py", fixture: "driven-shaft" } }] }, /made from neither/],
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { fixture: "driven-shaft" }, listed: "no" }] }, /says it is listed as "no": `listed` is true or false/],
      [{ format: LIST_FORMAT, packages: [{ id: "a", from: { fixture: "driven-shaft" }, listed: null }] }, /says it is listed as null/],
    ]) {
      await writeFile(listFile, JSON.stringify(list));
      assert.throws(() => readPackageList(listFile), refusal);
    }
    // The tracked list, as it ships: the engine's two runs from their folders (Milestone 0's, and the coupled swimmers in
    // a field in three dimensions) and the fixture of the whole picture, all listed, and the demonstrations from their
    // makers (the swimmers, and the five fields with depth), carried and not listed.
    assert.deepEqual(readPackageList().packages.map((item) => [item.id, item.from, item.listed ?? true]), [["m0-free-rotor", { source: "tests/engine-packages/m0-free-rotor" }, true], ["coupled-bioenergetic-swimmers", { source: "tests/engine-packages/coupled-bioenergetic-swimmers" }, true], ["bodies-in-medium", { fixture: "bodies-in-medium" }, true], ["demo-swimmers", { maker: "tools/make_demo_swimmers.py" }, false], ["demo-patch", { maker: "tools/make_demo_patch.py" }, false], ["demo-full-tank", { maker: "tools/make_demo_full_tank.py" }, false], ["demo-long-box", { maker: "tools/make_demo_long_box.py" }, false], ["demo-wide-tank", { maker: "tools/make_demo_wide_tank.py" }, false], ["demo-gradient", { maker: "tools/make_demo_gradient.py" }, false]]);

    // A package made by a maker of the checkout (a test's own, standing for tools/ in its scratch: a few lines that write
    // one of the fixtures' small packages), carried and not listed beside one that is listed.
    const makers = path.join(folder, "makers"), fixturesMaker = path.join(ROOT, "tools", "make_replay_fixtures.py");
    await mkdir(makers, { recursive: true });
    const maker = (only) => `import subprocess, sys\nsubprocess.run([sys.executable, "-I", ${JSON.stringify(fixturesMaker)}, sys.argv[1], "--only", ${only.map((name) => JSON.stringify(name)).join(", ")}], check=True)\n`;
    await writeFile(path.join(makers, "make_one.py"), maker(["heading"]));
    await writeFile(path.join(makers, "make_two.py"), maker(["heading", "driven-shaft"]));
    await writeFile(path.join(makers, "make_none.py"), "import sys\n");
    await writeFile(path.join(makers, "make_stray.py"), `${maker(["heading"])}open(sys.argv[1] + "/notes.txt", "w").write("x")\n`);
    const linkList = path.join(folder, "link-only.json");
    await writeFile(linkList, JSON.stringify({ format: LIST_FORMAT, packages: [{ id: "shaft", from: { fixture: "driven-shaft" } }, { id: "made", from: { maker: "tools/make_one.py" }, listed: false }] }));
    const both = path.join(folder, "both");
    const madeBoth = await makeSitePackages({ list: readPackageList(linkList), out: both, makers, log: quiet });
    assert.deepEqual(madeBoth.map((item) => [item.id, item.listed]), [["shaft", true], ["made", false]]);
    assert.deepEqual((await readdir(both)).sort(), ["made", "shaft"], "the maker's one package packed under its id, and nothing of the work left");
    // What a maker leaves that is not exactly one package is refused in words; one that is not there too.
    for (const [tool, refusal] of [["make_none.py", /wrote no package for x: a maker writes exactly one source package/], ["make_two.py", /left 2 things for x \(driven-shaft, heading\)/], ["make_stray.py", /left 2 things for x \(heading, notes\.txt\)/], ["make_gone.py", /is made by tools\/make_gone\.py, which is not there/]]) {
      const one = path.join(folder, `one-${tool}`);
      await writeFile(one, JSON.stringify({ format: LIST_FORMAT, packages: [{ id: "x", from: { maker: `tools/${tool}` } }] }));
      await assert.rejects(makeSitePackages({ list: readPackageList(one), out: path.join(folder, `out-${tool}`), makers, log: quiet }), refusal, tool);
    }
    // Staged: carried as every other (its files the same bytes, each in release.json), and said as not listed.
    const { record: linked } = await stageRelease({ staged, site, id: "v3", three, log: quiet, packages: both, packageList: linkList });
    const r3 = path.join(site, "r", "v3");
    assert.deepEqual(await verifyRelease(r3), []);
    const madeOwn = await snapshot(path.join(both, "made")), madeObject = objectOf(linked, "packages/made/");
    assert.deepEqual(await snapshot(inStore(site, madeObject.address)), madeOwn);
    for (const [name, digest] of Object.entries(madeOwn)) assert.ok(madeObject.files.some((file) => file.path === name && file.sha256 === digest), name);
    assert.equal(objectOf(linked, "packages/shaft/").address, object.address, "the same package staged again: the same object");
    assert.deepEqual(linked.packages.carried.map((pack) => [pack.id, pack.listed, pack.from]), [["shaft", true, { fixture: "driven-shaft" }], ["made", false, { maker: "tools/make_one.py" }]]);
    assert.ok(/carries and does not list/.test(linked.packages.listed) && /no secret/.test(linked.packages.listed));
    // The list the page reads: the local server's own function, told which are not listed; and the landing leaves it out.
    const listedIndex = JSON.parse(await readFile(path.join(r3, "packages", "index.json"), "utf8"));
    assert.deepEqual(listedIndex, { packages: await listPackages(both, { notListed: ["made"] }) });
    assert.deepEqual(listedIndex.packages.map((item) => [item.id, item.listed ?? true]), [["made", false], ["shaft", true]]);
    assert.deepEqual(listedPackages(listedIndex.packages).map((item) => item.id), ["shaft"], "the landing lists the listed one alone");
    assert.deepEqual(await listPackages(both), listedIndex.packages.map(({ listed, ...item }) => item), "the local server's list as it was: every package, none said not listed");
    // Named nowhere a visitor or a reader is led: not in llms.txt (neither its address, its folder, its address in the store
    // nor its title), nor in the sitemap; the listed one is, as before. The pages' files block names it, as the list the
    // page reads does (it plays by its address); the unlisted page's names no package.
    const madeTitle = JSON.parse(await readFile(path.join(both, "made", "experiment_package.json"), "utf8")).experiment.title;
    const leadsTo = (text, id, title) => text.includes(packageAddress(id)) || text.includes(`package=${id}`) || text.includes(`packages/${id}/`) || text.includes(objectOf(linked, `packages/${id}/`).address) || text.includes(title);
    assert.ok((await readFile(path.join(r3, "index.html"), "utf8")).includes('"packages/made/"') && !(await readFile(path.join(r3, "unlisted.html"), "utf8")).includes('"packages/'));
    const llmsLinked = await readFile(path.join(r3, "llms.txt"), "utf8"), sitemapLinked = await readFile(path.join(r3, "sitemap.xml"), "utf8");
    assert.ok(!leadsTo(llmsLinked, "made", madeTitle) && !leadsTo(sitemapLinked, "made", madeTitle), "a package not listed is named in neither llms.txt nor the sitemap");
    assert.ok(llmsLinked.includes(`(${packageAddress("shaft")})`) && /The files of a package it carries and does not list are left out here/.test(llmsLinked));
    // Planted, each found by the same rules: the package's line written into llms.txt, its address into the sitemap, and
    // its mark taken out of the list the page reads (the landing would then list it).
    assert.ok(leadsTo(`${llmsLinked}\n- [${madeTitle}](${packageAddress("made")}).\n`, "made", madeTitle), "a planted line of it in llms.txt is found");
    assert.ok(leadsTo(sitemapLinked.replace("</urlset>", `  <url><loc>${packageAddress("made")}</loc></url>\n</urlset>`), "made", madeTitle), "its planted address in the sitemap is found");
    assert.ok(leadsTo(`${llmsLinked}\n- [a package](${SITE}${madeObject.address.slice(1)}experiment_package.json).\n`, "made", "no such title"), "a planted line of its address in the store is found");
    assert.deepEqual(listedPackages(listedIndex.packages.map(({ listed, ...item }) => item)).map((item) => item.id), ["made", "shaft"], "its mark taken out, the landing would list it");
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("a package made once is kept by every file it was made from: a change to its maker, to a helper the maker imports or to a file of its source folder misses the cache, and a kept package is the same bytes as one made", async () => {
  const folder = await mkdtemp(path.join(ROOT, "out", "stage-site-kept-"));
  try {
    // A maker of the test's own (standing for tools/), which imports a helper beside it and the fixtures' maker, and a
    // source package in a tree of the test's own (standing for the checkout), a copy of Milestone 0's run.
    const makers = path.join(folder, "makers"), root = path.join(folder, "tree"), cache = path.join(folder, "cache");
    await mkdir(makers, { recursive: true });
    await writeFile(path.join(makers, "kept_helper.py"), 'WHICH = "heading"\n');
    await writeFile(path.join(makers, "make_kept.py"), `import sys\nfrom pathlib import Path\nsys.dont_write_bytecode = True\nsys.path.insert(0, str(Path(__file__).resolve().parent))\nsys.path.insert(0, ${JSON.stringify(path.join(ROOT, "tools"))})\nimport kept_helper\nimport make_replay_fixtures\nsys.exit(make_replay_fixtures.main([sys.argv[1], "--only", kept_helper.WHICH]))\n`);
    const source = path.join(root, "tests", "engine-packages", "rotor");
    await cp(path.join(ROOT, "tests", "engine-packages", "m0-free-rotor"), source, { recursive: true });
    const listFile = path.join(folder, "list.json");
    await writeFile(listFile, JSON.stringify({ format: LIST_FORMAT, packages: [{ id: "kept", from: { maker: "tools/make_kept.py" } }, { id: "rotor", from: { source: "tests/engine-packages/rotor" } }] }));
    let round = 0;
    const make = async () => {
      const out = path.join(folder, `out-${round++}`);
      const made = await makeSitePackages({ list: readPackageList(listFile), out, root, makers, cache, log: quiet });
      return { out, kept: Object.fromEntries(made.map((item) => [item.id, item.kept])) };
    };
    const first = await make();
    assert.deepEqual(first.kept, { kept: false, rotor: false }, "a cache that holds nothing keeps nothing");
    const again = await make();
    assert.deepEqual(again.kept, { kept: true, rotor: true }, "nothing changed: both kept");
    for (const id of ["kept", "rotor"]) assert.deepEqual(await snapshot(path.join(again.out, id)), await snapshot(path.join(first.out, id)), `${id}: the kept package is the same bytes as the one made`);
    // Each change misses the cache for the package made from what changed, and for it alone; the next make keeps it again.
    for (const [what, change, missed] of [
      ["the helper the maker imports", () => writeFile(path.join(makers, "kept_helper.py"), 'WHICH = "heading"  # changed\n'), "kept"],
      ["the maker", async () => writeFile(path.join(makers, "make_kept.py"), `${await readFile(path.join(makers, "make_kept.py"), "utf8")}# changed\n`), "kept"],
      ["a file of the source folder", async () => writeFile(path.join(source, "experiment_package.json"), `${await readFile(path.join(source, "experiment_package.json"), "utf8")}\n`), "rotor"],
    ]) {
      await change();
      const after = await make();
      assert.deepEqual(after.kept, { kept: missed !== "kept", rotor: missed !== "rotor" }, `a change to ${what} misses the cache for ${missed} alone`);
      assert.deepEqual((await make()).kept, { kept: true, rotor: true }, `after ${what}: kept again`);
    }
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("the deploy example sends the content policy the staging and the acceptance check name", () => {
  const site = readFileSync(path.join(ROOT, "deploy", "caddy", "site.caddy"), "utf8");
  assert.ok(site.includes(`Content-Security-Policy "${sitePolicy()}"`), "deploy/caddy/site.caddy and tools/stage_site.mjs (sitePolicy) state one policy");
  assert.ok(!/frame-ancestors/.test(sitePolicy()), "other sites may frame the viewer");
  // An unlisted experiment's route: a policy that allows no analytics, not indexed, no referrer; its page from the unlisted
  // page's pointer, its files from the folder of unlisted experiments, each UUID in the reader's one form.
  assert.ok(site.includes(`Content-Security-Policy "${sitePolicy({ unlisted: true })}"`) && !/plausible/.test(sitePolicy({ unlisted: true })));
  for (const line of ['X-Robots-Tag "noindex, nofollow"', 'Referrer-Policy "no-referrer"', `rewrite * /${UNLISTED_POINTER}`, "root /srv/unlisted", 'header Cache-Control "no-store"', "request>uri regexp ^/experiments/[^/?]+ /experiments/-"]) assert.ok(site.includes(line), line);
  const uuid = UUID_V4.source.slice(1, -1);
  assert.equal(site.split(`^/experiments/(${uuid})/`).length - 1, 2, "the page's and the files' matchers hold the one form of a UUID");
  assert.ok(!/\bbrowse\b/.test(site), "no folder is listed");
  const compose = readFileSync(path.join(ROOT, "deploy", "compose.yaml"), "utf8");
  assert.match(compose, /source: \$\{CELLS_UNLISTED:\?[^}]*\}\n\s+target: \/srv\/unlisted\n\s+read_only: true/, "the folder of unlisted experiments is mounted read-only");
});

test("the page's script written short says and does what it did: words, licences and what an object holds keep their names", async () => {
  const plain = '/*! @license Somebody */\n// src/a.js\nclass Field { static label = "A field"; read() { return `the ${this.name} of ${Field.label}, </${"script"}`; } }\nconst told = new Field();\ntold.name = "</script";\nexport const word = told.read();\n';
  const short = await minified(plain, { notice: "Of others: see below" });
  assert.equal((await import(`data:text/javascript,${encodeURIComponent(short)}`)).word, (await import(`data:text/javascript,${encodeURIComponent(plain)}`)).word);
  assert.ok(short.startsWith("/*!\nOf others: see below\n*/\n") && short.includes("/*! @license Somebody */") && !short.includes("src/a.js") && !short.includes("</script") && !short.includes("class Field"), short);
  await assert.rejects(minified(plain, { notice: "ends */ early" }), /end its own comment/);
});

test("an unlisted experiment: each release writes its page (no analytics, not to be indexed, no referrer), whose pointer moves by a step of its own; the owner's tool makes its folder and says whether the page would play what stands there", async () => {
  const { folder, staged, three, site } = await setUp();
  try {
    const { record } = await stageRelease({ staged, site, id: "v1", date: "2026-11-01", three, log: quiet, compress: true });
    const release = path.join(site, "r", "v1");
    const page = await readFile(path.join(release, "unlisted.html"), "utf8"), index = await readFile(path.join(release, "index.html"), "utf8");
    const words = pageWords(await readFile(path.join(staged, "cells-architecture.html"), "utf8"));
    const files = Object.fromEntries(Object.keys(BESIDE).map((name) => [name, objectOf(record, name).address.split("/")[3]]));
    const [script, module_, core, scene] = record.shell.first_files;
    assert.ok(page.includes(unlistedHead("v1", words, { files, first: { script, three: [module_, core], scene } })), "its head, as the staging writes it, its files block the page's own files");
    assert.ok(page.indexOf('content="no-referrer"') < page.indexOf('<link rel="modulepreload"') && page.includes(`<script type="module" src="${script}"></script>`), "nothing is asked for before the page has said that it sends no referrer; and its script is the public page's");
    assert.equal(page.slice(page.indexOf("</head>")), index.slice(index.indexOf("</head>")), "the same page after its head");
    for (const part of ['<base href="/r/v1/">', '<meta name="robots" content="noindex, nofollow">', '<meta name="referrer" content="no-referrer">']) assert.ok(page.includes(part), part);
    assert.ok(!page.includes(PLAUSIBLE_SCRIPT) && !page.includes("plausible.io") && !/rel="canonical"|og:|ld\+json/.test(page.slice(0, page.indexOf("</head>"))), "no analytics, no canonical address, no link preview");
    const profile = hostProfile(/<script type="application\/json" id="cells-host">([\s\S]*?)<\/script>/.exec(page)[1]);
    assert.deepEqual([profile.kind, profile.release, profile.packages, profile.problem], ["unlisted", "v1", null, null]);
    assert.equal(record.unlisted.page, "unlisted.html");
    assert.ok(record.files.some((file) => file.path === "unlisted.html"));
    // Its pointer: a step of its own, the public pointer left as it is; the retention keeps the release it names.
    await moveUnlistedTo({ site, id: "v1", log: quiet });
    assert.equal(await readFile(path.join(site, UNLISTED_POINTER), "utf8"), page);
    assert.ok(!existsSync(path.join(site, "index.html")), "the public pointer is not moved by it");
    for (const [id, date] of [["v2", "2026-11-02"], ["v3", "2026-11-03"]]) await stageRelease({ staged, site, id, date, three, log: quiet });
    await movePointerTo({ site, id: "v3", log: quiet });
    assert.deepEqual(await retain({ site, keep: 1, log: quiet }), { kept: ["v3"], beyond: ["v2"] }, "v1 is kept: the unlisted page names it");
    // The owner's tool: a fresh version 4 UUID and its empty folder; never in the checkout, a release or a site's folder.
    const root = path.join(folder, "unlisted");
    const made = await newUnlisted({ root });
    assert.ok(UUID_V4.test(made.id) && made.address === `${SITE}experiments/${made.id}/`);
    assert.deepEqual(await readdir(made.folder), []);
    for (const place of [path.join(ROOT, "out", "unlisted"), path.join(release, "unlisted"), path.join(site, "unlisted")]) assert.ok(await rootRefusal(place), place);
    assert.equal(await rootRefusal(root), null);
    const empty = await checkUnlisted({ root, id: made.id });
    assert.equal(empty.plays, false);
    assert.match(empty.says[0], /the folder is empty/);
    await assert.rejects(checkUnlisted({ root, id: made.id.toUpperCase() }), /not a version 4 UUID in lower case/);
    // A packed fixture marked private: the page would play it, and the tool says what its manifest says. Stating no licence
    // as well, it would play it too, though both validators say that the manifest states none (the contract asks for one).
    const fixtures = path.join(folder, "fixtures");
    assert.equal(spawnSync("python3", ["-I", path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", "driven-shaft"]).status, 0);
    await rm(made.folder, { recursive: true });
    assert.equal(spawnSync("python3", ["-I", path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, "driven-shaft"), made.folder]).status, 0);
    const manifest = JSON.parse(await readFile(path.join(made.folder, "experiment_package.json"), "utf8"));
    await rm(path.join(made.folder, "experiment_package.json"));
    await writeFile(path.join(made.folder, "experiment_package.json"), JSON.stringify({ ...manifest, visibility: "private" }));
    const played = await checkUnlisted({ root, id: made.id });
    assert.equal(played.plays, true, played.says.join("; "));
    assert.deepEqual([played.visibility, played.licence], ["private", manifest.licence]);
    assert.ok(played.says.some((said) => said === `its manifest marks it private, and states the licence ${manifest.licence}: an unlisted page plays it, and says so on its card`));
    const { licence, ...unlicensed } = manifest;
    await rm(path.join(made.folder, "experiment_package.json"));
    await writeFile(path.join(made.folder, "experiment_package.json"), JSON.stringify({ ...unlicensed, visibility: "private" }));
    const unlicensedHere = await checkUnlisted({ root, id: made.id });
    assert.equal(unlicensedHere.plays, true, unlicensedHere.says.join("; "));
    assert.ok(unlicensedHere.says.some((said) => /the tools' validator does not find it sound \(manifest\.licence\)/.test(said)) && unlicensedHere.says.some((said) => /states no licence \(the contract asks every manifest to state one: both validators say so/.test(said)), unlicensedHere.says.join("; "));
    // A resource changed: not played (the reader's whole check refuses it).
    const resource = (await readdir(path.join(made.folder, "runs", (await readdir(path.join(made.folder, "runs")))[0], "data")))[0];
    const at = path.join(made.folder, "runs", (await readdir(path.join(made.folder, "runs")))[0], "data", resource);
    const bytes = await readFile(at);
    bytes[0] ^= 1;
    await rm(at);
    await writeFile(at, bytes);
    assert.equal((await checkUnlisted({ root, id: made.id })).plays, false);
    // A source package (not packed) would not play.
    await rm(made.folder, { recursive: true });
    await cp(path.join(fixtures, "driven-shaft"), made.folder, { recursive: true });
    assert.equal((await checkUnlisted({ root, id: made.id })).plays, false);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});
