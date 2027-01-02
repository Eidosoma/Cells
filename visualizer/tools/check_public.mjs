#!/usr/bin/env node
// Whether the site, at the address it is served at, answers with the release its pointer names: asked after the pointer moved
// (tools/release.mjs, publish and back), and of no other state.
//
//   node tools/check_public.mjs --site SITE --id v49 --public https://cells.example.org/
//
// Held to the release's own files in SITE/r/<id>/, byte for byte: the root page, its root files, the release's page, and its
// script and its scene at their addresses in the store; the root asked again at each visit, all under /r/ kept a year; the
// content policy of the staging. What a network in front of the server still keeps of the release before may take a while:
// the questions are asked again for up to two minutes, until all are answered rightly. Then each view is opened at the root in
// one browser: it stands, names this release, and says no error, no failed load and no breach of the policy. The script that
// counts visits is answered here with nothing, so that a check is no visit; the browser's own request for /favicon.ico, which no
// page names, is set aside.

import { readFile } from "node:fs/promises";
import path from "node:path";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { VIEWER, pageWaits, sleep } from "./lib/page_waits.mjs";
import { PLAUSIBLE_SCRIPT, ROOT_FILES, sitePolicy } from "./stage_site.mjs";

const args = process.argv.slice(2), value = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const [SITE, ID, BASE] = [value("--site"), value("--id"), value("--public")];
if (!SITE || !ID || !/^https?:\/\/[^/]+\/$/.test(BASE ?? "")) {
  console.error("usage: node tools/check_public.mjs --site SITE --id ID --public ADDRESS  (the address ends in a slash)");
  process.exit(2);
}
const results = [];
const check = (name, ok, detail = "") => {
  results.push(Boolean(ok));
  console.log(`${ok ? "pass" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
};

const folder = path.join(SITE, "r", ID), release = JSON.parse(await readFile(path.join(folder, "release.json"), "utf8"));
const YEAR = /max-age=31536000.*immutable/, AGAIN = /no-cache|max-age=0/;
const asks = [
  ["", "root.html", AGAIN, true], [`r/${ID}/`, "index.html", YEAR, true], ...ROOT_FILES.map((name) => [name, name, null, false]),
  ...[release.shell.script, release.shell.scene].map((address) => [address.slice(1), path.join("..", "..", address), YEAR, false]),
];
/** What is wrong with the answer to one address; null where it is the release's. */
async function askOf([address, file, kept, page]) {
  const answer = await fetch(`${BASE}${address}`, { headers: { "accept-encoding": "br, gzip" }, redirect: "manual", signal: AbortSignal.timeout(30_000) }).catch((error) => error);
  if (!answer.status) return `no answer (${answer.cause?.code ?? answer.message})`;
  if (answer.status !== 200) return `${answer.status}`;
  const body = Buffer.from(await answer.arrayBuffer());
  if (!body.equals(await readFile(path.join(folder, file)))) return `other bytes than the release's${page ? ` (it names ${/"release":"([^"]+)"/.exec(body.toString())?.[1] ?? "no release"})` : ""}`;
  if (kept && !kept.test(answer.headers.get("cache-control") ?? "")) return `cache-control ${answer.headers.get("cache-control")}`;
  return page && answer.headers.get("content-security-policy") !== sitePolicy() ? `another content policy: ${answer.headers.get("content-security-policy")}` : null;
}
let wrong = [];
for (const until = Date.now() + Number(process.env.CELLS_PUBLIC_WAIT_S ?? 120) * 1000; ; await sleep(5000)) {
  wrong = await Promise.all(asks.map(askOf));
  if (wrong.every((one) => one === null) || Date.now() > until) break;
}
asks.forEach(([address, file], k) => check(`/${address} answers with the release's own ${path.basename(file)}, its headers as they should be`, wrong[k] === null, wrong[k] ?? ""));

if (results.every(Boolean)) {
  const held = await acquireBrowser(), said = [];
  let browser = null;
  const hear = ({ method, params, sessionId }) => {
    if (method === "Fetch.requestPaused") browser.tell("Fetch.fulfillRequest", { requestId: params.requestId, responseCode: 200, responseHeaders: [{ name: "Content-Type", value: "text/javascript" }], body: "" }, sessionId);
    if (method === "Runtime.exceptionThrown") said.push(`exception: ${params.exceptionDetails?.exception?.description ?? params.exceptionDetails?.text}`);
    if (method === "Runtime.consoleAPICalled" && params.type === "error") said.push(`console: ${params.args.map((arg) => arg.value ?? arg.description ?? "").join(" ")}`);
    if (method === "Log.entryAdded" && params.entry.level === "error" && !/\/favicon\.ico$/.test(params.entry.url ?? "")) said.push(`${params.entry.source}: ${params.entry.text} ${params.entry.url ?? ""}`);
  };
  try {
    browser = await launchPage({ profile: held.profile, width: 1280, height: 720, within: 60_000, onMessage: hear });
    const { page, evaluate } = browser, { until } = pageWaits({ evaluate });
    for (const domain of ["Page", "Runtime", "Log"]) await page(`${domain}.enable`);
    await page("Fetch.enable", { patterns: [{ urlPattern: `${PLAUSIBLE_SCRIPT}*` }] });
    await sleep(6500); // a browser just started drops what is loading some seconds after its start
    const open = async (view) => {
      said.length = 0;
      await page("Page.navigate", { url: `${BASE}${view ? `?lens=${view}` : ""}` });
      const stands = await until(`Boolean(${VIEWER}?.model && ${VIEWER}.current && document.getElementById("cells-cover")?.hidden)`, 60_000);
      await sleep(1500);
      const names = await evaluate(`${VIEWER}?.host?.release ?? null`).catch(() => null);
      check(`${view ? `the view ${view}` : "the root page"} opens, names ${ID} and says no error`, stands && names === ID && !said.length, said.length ? said.slice(0, 3).join(" | ").slice(0, 400) : stands ? `names ${names}` : "it did not stand within a minute");
    };
    await open("");
    for (const view of await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll(".switch [data-lens]")].map((button) => button.dataset.lens)`)) await open(view);
  } catch (error) {
    check("the views were opened", false, String(error.message).slice(0, 300));
  } finally {
    await browser?.end();
    held();
  }
}
console.log(`${results.filter(Boolean).length} of ${results.length} questions answered as they should be`);
process.exit(results.every(Boolean) ? 0 : 1);
