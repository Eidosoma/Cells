// What the steps of a release stand on (tools/release.mjs): the settings of the machine, a command run under its limits
// with its log, and a browser run that waits for the graphics card and gives way to another's work on it.
//
// Every command is started with the words of `limits` before it (a memory limit, a niceness, the processors): one test
// without a memory limit once took a whole session down with it. Each is stopped with all it started, by their process
// ids; a browser may outlive that, and is found by the folder its profile stands in, which is the release's own, so that
// nobody else's browser is ever stopped.

import { execFileSync, spawn } from "node:child_process";
import { createWriteStream, existsSync, readFileSync, readdirSync } from "node:fs";
import { mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import { descendants } from "./browser_lock.mjs";

export const SETTINGS_FORMAT = "cells.visualizer.release_settings@1";
export const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
export const refuse = (why) => {
  throw Object.assign(new Error(why), { refused: true });
};
export const clock = () => `${new Date().toISOString().slice(11, 16)} UTC`;
export const readJson = (file) => readFile(file, "utf8").then(JSON.parse, () => null);

/** The settings of this machine, from a file outside Git: each of the example's (tools/release.settings.example.json), none more, and no default. */
export function settingsFrom(file, example) {
  if (!file || !existsSync(file)) refuse("CELLS_RELEASE_SETTINGS names no file: copy tools/release.settings.example.json to a place outside Git and say there where things stand");
  const [given, asked] = [file, example].map((one) => JSON.parse(readFileSync(one, "utf8")));
  const hold = (here, there, at) => {
    for (const key of Object.keys(there)) if (typeof here?.[key] !== typeof there[key] || Array.isArray(here[key]) !== Array.isArray(there[key])) refuse(`the settings say nothing fit under ${at}${key}`);
    for (const key of Object.keys(here)) if (!(key in there) && at !== "inputs.") refuse(`the settings say ${at}${key}, which nothing reads`);
    for (const key of Object.keys(there)) if (there[key] && typeof there[key] === "object" && !Array.isArray(there[key]) && key !== "inputs") hold(here[key], there[key], `${at}${key}.`);
  };
  hold(given, asked, "");
  if (given.format !== SETTINGS_FORMAT) refuse(`the settings are not ${SETTINGS_FORMAT}`);
  if (!/^https?:\/\/[^/]+\/$/.test(given.public)) refuse("the settings' public address is a host's, ending in a slash");
  for (const key of ["repository", "site", "node_modules", "runs"]) if (!existsSync(given[key])) refuse(`the settings' ${key} is not there`);
  return given;
}

/** Git's answer to a question of a checkout; with `may`, null where it has none. */
export function git(folder, words, { may = false } = {}) {
  try {
    return execFileSync("git", ["-C", folder, ...words], { encoding: "utf8", maxBuffer: 1e8, stdio: ["ignore", "pipe", "pipe"] }).trim();
  } catch (error) {
    if (may) return null;
    throw new Error(`git ${words.slice(0, 2).join(" ")}: ${String(error.stderr || error.message).trim().slice(0, 400)}`);
  }
}

const live = new Set(); // what runs now
let ending = false;
/** Start a command under the limits, its words into `log`: { stop(signal), over: a promise of { code, seconds } }. */
export function start(settings, command, { cwd, env = {}, log }) {
  const began = Date.now(), [first, ...rest] = [...settings.limits, ...command];
  const child = spawn(first, rest, { cwd, env: { ...process.env, ...env }, stdio: ["ignore", "pipe", "pipe"] });
  const file = createWriteStream(log, { flags: "a" });
  child.stdout.pipe(file, { end: false });
  child.stderr.pipe(file, { end: false });
  const under = new Set(); // kept from the first stop to the second: what is left when its parent ended has another parent then
  const stop = (signal) => {
    for (const pid of child.pid ? [child.pid, ...descendants(child.pid)] : []) under.add(pid);
    for (const pid of under) try { process.kill(pid, signal); } catch {} // it has ended
  };
  live.add(stop);
  const over = new Promise((done) => {
    const end = (code) => {
      live.delete(stop);
      if (!ending) done({ code, seconds: Math.round((Date.now() - began) / 1000) }); // what a stopped release stopped has no result
    };
    child.on("error", (error) => file.end(`${error.message}\n`, () => end(127)));
    child.on("close", (code, signal) => file.end(() => end(code ?? signal)));
  });
  return { stop, over };
}
// A release that is stopped stops what it started: a browser run is given the time to write what it has.
for (const signal of ["SIGINT", "SIGTERM"]) process.once(signal, async () => {
  ending = true;
  const under = [...live];
  for (const stop of under) stop("SIGTERM");
  for (const until = Date.now() + 8000; live.size && Date.now() < until; ) await sleep(200);
  for (const stop of under) stop("SIGKILL");
  process.exit(130);
});

/** A command run to its end; a failure is an error that says where its log stands. */
export async function run(settings, name, command, { cwd, env, folder }) {
  await mkdir(folder, { recursive: true });
  const log = path.join(folder, `${name}.log`), { code, seconds } = await start(settings, command, { cwd, env, log }).over;
  if (code !== 0) {
    const lines = (await readFile(log, "utf8")).trim().split("\n"), failed = lines.filter((line) => line.startsWith("FAIL"));
    throw new Error(`${name} ended with ${code}: ${(failed.length ? failed.slice(0, 3) : lines.slice(-3)).join(" | ").slice(0, 600)} (${log})`);
  }
  return { log, seconds };
}

/** Run `job` on each item, `width` at once. */
export async function atOnce(items, width, job) {
  const left = [...items];
  await Promise.all(Array.from({ length: Math.max(1, width) }, async () => {
    while (left.length) await job(left.shift());
  }));
}

/** The processes on the graphics card that are no browser, by the card's own list; none where there is no card. */
export function othersOnCard() {
  let list;
  try {
    list = execFileSync("nvidia-smi", ["--query-compute-apps=pid,process_name", "--format=csv,noheader"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
  } catch {
    return [];
  }
  // A process that is just starting or ending has no name there: the kernel is asked, and one that is gone is nobody.
  return list.trim().split("\n").filter(Boolean).filter((line) => !/chrome/i.test(line) && !/^(|.*chrome.*)$/is.test(wordsOf(line.split(",")[0].trim())));
}

const wordsOf = (pid) => {
  try {
    return readFileSync(`/proc/${pid}/cmdline`, "utf8").replaceAll("\0", " ").trim();
  } catch {
    return "";
  }
};

/** The browsers whose profile stands in `profiles`, by their process ids. */
export const browsersOf = (profiles) => readdirSync("/proc").filter((pid) => /^\d+$/.test(pid) && wordsOf(pid).includes(`--user-data-dir=${profiles}/`)).map(Number);

/** What a browser run is given: Chrome on the card where it may, its profiles in a folder of the release's own. */
export const browserEnv = (tree, profiles) => ({ CHROME: path.join(tree, "tools", "chrome_gpu.sh"), CELLS_BROWSER_PROFILE_HOME: profiles, CELLS_GPU_LOG: path.join(profiles, "card.log") });

/**
 * A browser run on a card that nobody else uses. It begins once the card has been free, not reserved, and the machine's load
 * under the settings' for `quiet_seconds` on end. While it runs, another's work on the card that is still there after
 * 20 seconds stops it: it is asked to end (a browser check then writes what it has), its browsers with it, and the wait
 * begins anew. Returns { code, seconds, gave }: `gave`, that it gave way and did not end by itself.
 */
export async function onCard(settings, command, options, { others = othersOnCard, step = 10_000, say = console.log } = {}) {
  const { reserved, quiet_seconds, load } = settings.card;
  const taken = () => (others().length ? "another's work is on the card" : existsSync(reserved) ? "the card is reserved" : null);
  let since = Date.now(), said = false;
  while (Date.now() - since < quiet_seconds * 1000) {
    const why = taken() ?? (Number(readFileSync("/proc/loadavg", "utf8").split(" ")[0]) < load ? null : "the machine is busy");
    if (why) {
      if (!said) say(`  ${clock()} waiting: ${why}`);
      said = true;
      since = Date.now();
    }
    await sleep(Math.min(step, quiet_seconds * 1000));
  }
  if (said) say(`  ${clock()} the card is free`);
  await mkdir(options.env.CELLS_BROWSER_PROFILE_HOME, { recursive: true });
  const under = start(settings, command, options);
  let ended = null;
  under.over.then((result) => (ended = result));
  let gave = false;
  while (!ended) {
    await Promise.race([under.over, sleep(step)]);
    if (ended || !others().length) continue;
    await Promise.race([under.over, sleep(2 * step)]);
    if (ended || !others().length) continue;
    gave = true;
    say(`  ${clock()} giving way: another's work is on the card`);
    under.stop("SIGTERM");
    await Promise.race([under.over, sleep(8000)]);
    under.stop("SIGKILL");
    await under.over;
  }
  for (const signal of ["SIGTERM", "SIGKILL"]) {
    const left = browsersOf(options.env.CELLS_BROWSER_PROFILE_HOME);
    for (const pid of left) try { process.kill(pid, signal); } catch {} // it has ended
    if (left.length) await sleep(2000);
  }
  return { ...ended, gave };
}
