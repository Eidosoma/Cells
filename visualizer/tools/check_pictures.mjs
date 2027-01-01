#!/usr/bin/env node
// What a visitor sees in a staged release, beside the same views in another that stands in the same site: for the eye.
//
//   node tools/check_pictures.mjs --site SITE --id v78-c1 --beside v77 --out DIR
//
// Each view of the list is opened on both releases' own pages at two sizes of window, brought to rest and photographed, and the
// two photographs are compared pixel by pixel, at one level of quality and with the page's transitions off. DIR/index.html shows them side by side, the most changed first. It gives no verdict on a
// difference: a view that moves by itself differs between two openings of one release, and a change may be the one that was meant. It fails
// only where a view does not open, does not come to rest, or says an error that the other release's does not.

import http from "node:http";
import { existsSync } from "node:fs";
import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { VIEWER, pageWaits, sleep } from "./lib/page_waits.mjs";
import { COMPRESSIBLE, PLAUSIBLE_SCRIPT, contentType, sitePolicy } from "./stage_site.mjs";

const VIEWS = [
  ["scope-human", "lens=cell&species=human"], ["scope-organ", "lens=cell&species=human&scale=organ"], ["scope-ecoli", "lens=cell&species=ecoli"],
  ["scope-egg", "lens=cell&species=xenopus&stage=egg"], ["scope-part", "lens=cell&species=human&select=cap.membrane"],
  ["machines", "lens=machines&species=human"], ["machines-shelf", "lens=machines&species=human&scale=shelf"], ["machines-chosen", "lens=machines&species=human&select=machine:proteasome"],
  ["proteins", "lens=proteins&species=human"], ["proteins-units", "lens=proteins&species=human&show=units"],
  ["engine", "lens=engine"], ["engine-chosen", "lens=engine&select=models.membrane"], ["laws", "lens=laws"],
  ["experiments", "lens=experiments"], ["a-run", "lens=experiments&run=gap-junction-linear-network--figure3-g1"], ["a-replay", "lens=experiments&package=m0-free-rotor"],
];
const SIZES = [["wide", 1440, 900], ["phone", 390, 844]];

const args = process.argv.slice(2), value = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const [SITE, ID, BESIDE, OUT] = ["--site", "--id", "--beside", "--out"].map(value);
if (!SITE || !OUT || ![ID, BESIDE].every((id) => id && existsSync(path.join(SITE, "r", id, "index.html")))) {
  console.error("usage: node tools/check_pictures.mjs --site SITE --id ID --beside ID --out DIR  (both releases stand in SITE/r/)");
  process.exit(2);
}
await mkdir(OUT, { recursive: true });

const server = http.createServer(async (request, response) => {
  let name = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
  if (name.endsWith("/")) name += "index.html";
  const file = path.join(SITE, name);
  if (!name.startsWith("/r/") || name.includes("/.") || !(await stat(file).catch(() => null))?.isFile()) return response.writeHead(404).end();
  const br = COMPRESSIBLE.test(name) && existsSync(`${file}.br`);
  response.writeHead(200, { "content-type": contentType(file), "cache-control": "max-age=3600", ...(name.endsWith(".html") ? { "content-security-policy": sitePolicy() } : {}), ...(br ? { "content-encoding": "br" } : {}) });
  response.end(await readFile(br ? `${file}.br` : file));
});
await new Promise((ready) => server.listen(0, "127.0.0.1", ready));

const said = [], shots = [], held = await acquireBrowser();
const hear = ({ method, params }) => {
  if (method === "Runtime.exceptionThrown") said.push(params.exceptionDetails?.exception?.description ?? params.exceptionDetails?.text);
  if (method === "Log.entryAdded" && params.entry.level === "error" && !params.entry.url?.startsWith(PLAUSIBLE_SCRIPT) && !/\/favicon\.ico$/.test(params.entry.url ?? "")) said.push(`${params.entry.text} ${params.entry.url ?? ""}`);
};
let browser = null;
try {
  browser = await launchPage({ profile: held.profile, width: 1440, height: 900, within: 60_000, onMessage: hear });
  const { page, evaluate } = browser, { settled, until } = pageWaits({ evaluate });
  for (const domain of ["Page", "Runtime", "Log", "Network"]) await page(`${domain}.enable`);
  await page("Network.setBlockedURLs", { urls: [`${PLAUSIBLE_SCRIPT}*`] });
  // The grain of the contact shade is made from Math.random at each opening: from fixed numbers here, or no two openings are alike.
  await page("Page.addScriptToEvaluateOnNewDocument", { source: "{ let n = 12345; Math.random = () => (n = (n * 48271) % 2147483647) / 2147483647; }" });
  await sleep(6500); // a browser just started drops what is loading some seconds after its start
  const photograph = async (id, view, size, query) => {
    said.length = 0;
    await page("Page.navigate", { url: `http://127.0.0.1:${server.address().port}/r/${id}/?${query}&still=1&quality=standard` });
    let wrong = (await until(`Boolean(${VIEWER}?.current && document.getElementById("cells-cover")?.hidden)`, 60_000)) ? null : "it did not stand within a minute";
    if (!wrong) await settled({ most: 60_000, moving: "auto" }).catch((error) => (wrong = error.message));
    const file = `${view}~${size}~${id === ID ? "new" : "old"}.png`, { data } = await page("Page.captureScreenshot", { format: "png" });
    await writeFile(path.join(OUT, file), Buffer.from(data, "base64"));
    return { file, data, said: [...(wrong ? [wrong] : []), ...said].map((one) => String(one).replaceAll(`/r/${id}/`, "/r/-/")) };
  };
  for (const [size, width, height] of SIZES) {
    await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
    for (const [view, query] of VIEWS) {
      const [old, now] = [await photograph(BESIDE, view, size, query), await photograph(ID, view, size, query)];
      const share = old.data === now.data ? 0 : await evaluate(`(async () => { const [a, b] = await Promise.all(${JSON.stringify([old.data, now.data])}.map(async (data) => {
        const picture = await createImageBitmap(new Blob([Uint8Array.from(atob(data), (c) => c.charCodeAt(0))])), sheet = new OffscreenCanvas(picture.width, picture.height).getContext("2d");
        sheet.drawImage(picture, 0, 0); return new Uint32Array(sheet.getImageData(0, 0, picture.width, picture.height).data.buffer); }));
        let n = 0; for (let i = 0; i < a.length; i++) n += a[i] !== b[i]; return n / a.length; })()`);
      const fault = now.said.filter((one) => !old.said.includes(one));
      shots.push({ view, size, query, share, old: old.file, now: now.file, fault });
      console.log(`${fault.length ? "FAIL" : "pass"}  ${view}, ${size}: ${share === 0 ? "the same to the pixel" : `${(100 * share).toFixed(2)} % of the pixels differ`}${fault.length ? `  (${fault.slice(0, 2).join(" | ").slice(0, 300)})` : ""}`);
    }
  }
} finally {
  await browser?.end();
  held();
  server.close();
}
shots.sort((a, b) => b.fault.length - a.fault.length || b.share - a.share);
const plain = (text) => String(text).replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
await writeFile(path.join(OUT, "index.html"), `<!doctype html><meta charset="utf-8"><title>${ID} beside ${BESIDE}</title><style>body{font:16px/1.5 sans-serif;margin:1rem}img{max-width:49%;vertical-align:top;border:1px solid #999}</style>
<h1>${BESIDE} at the left, ${ID} at the right</h1>
${shots.map((one) => `<h2>${one.view}, ${one.size}: ${(100 * one.share).toFixed(2)} % of the pixels differ</h2>${one.fault.map((line) => `<p>${plain(line)}</p>`).join("")}<p><img src="${one.old}" alt="${BESIDE}"> <img src="${one.now}" alt="${ID}"></p>`).join("\n")}\n`);
const good = shots.filter((one) => !one.fault.length).length;
console.log(`${good} of ${shots.length} checks passed; ${shots.filter((one) => one.share === 0).length} views the same to the pixel: ${path.join(OUT, "index.html")}`);
process.exit(good === VIEWS.length * SIZES.length ? 0 : 1);
