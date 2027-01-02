#!/usr/bin/env node
// A release of the viewer's site, from a head to the public page, in four steps. Each ends; none begins the next.
//
//   node tools/release.mjs check v78-c1 [BRANCH]     a head held to everything, staged as a candidate, its site checked whole
//   node tools/release.mjs stage v78                 main's head staged as the release and checked; says what will change, and stops
//   node tools/release.mjs publish v78 --agreed 2027-01-02 --what "one line"
//                                                    the pointer, the public page asked, the tag, the record, a draft of the note
//   node tools/release.mjs back                      the pointer to the release that the last one took the place of
//
// Where things stand on a machine is said in one file outside Git, named by CELLS_RELEASE_SETTINGS
// (tools/release.settings.example.json shows its form; every line of it is asked for, and nothing has a default):
//   repository, remote, main   a checkout of this repository (its worktrees are the clean trees the steps work in, and its
//                              artifacts.json the record), the remote the tag goes to, and the branch a release is made of;
//   work, cache                a folder for each id, kept, and what stagings share (packages, compressed copies, bodies);
//   site, public               the site's folder as its server reads it, and the address it is served at;
//   node_modules, runs         linked into each clean tree; python, engine, inputs: for the tests that read the engine;
//   limits                     the words before every command: a memory limit, a niceness, the processors;
//   tests_at_once, browsers_at_once, and the card: when a browser run may begin (tools/lib/release_run.mjs).
//
// check      runs side by side every Node test file, each a process of its own, then the files that read the engine on main
//            with the head merged on trial, and the browser's release set; when all of it is good, the release is made from the
//            clean tree into the site's r/<id>/, the site's check holds every row of it, and its views are photographed beside
//            the public release's. A second call goes on where the first stopped. One page says what was found
//            (WORK/<id>/results.txt), and WORK/<id>/pictures/index.html shows the pictures, for the eye.
// stage      makes the release of main's head, as the remote has it, the same way, and refuses one whose viewer is not the
//            newest good candidate's. Where it is that candidate staged again, the site's check is the short one
//            (tools/lib/site_passed.mjs). The public page does not change.
// publish    asks for the day the owner agreed, which goes on record, and not the owner's words; a day before the candidate was staged
//            (or the release, where it is not the candidate again) is no agreement to it. The pointer moves only from the release it named when the release was staged. The tag is
//            made only after the public page has answered with the release (tools/check_public.mjs).
// An id is used once. The unlisted page's pointer is never touched: tools/stage_site.mjs --unlisted moves it.

import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { browserSet, engineTests, nodeTests } from "./lib/release_checks.mjs";
import { atOnce, clock, git, readJson, refuse, settingsFrom } from "./lib/release_run.mjs";
import { CANDIDATE, RELEASE, askPublic, candidateOf, checkOf, checkSite, dropTree, headOf, holdTagFree, movePointer, picturesBeside, pointerOf, releaseOf, stageHead, tagRelease, treeAt, workOf, writeRecord } from "./lib/release_site.mjs";

const say = (text = "") => console.log(text);
const today = () => new Date().toISOString().slice(0, 10);
const mb = (bytes) => `${(bytes / 1e6).toFixed(2)} MB`;
const writeJson = (file, value) => writeFile(file, `${JSON.stringify(value, null, 1)}\n`);

/** One part of a check: what an earlier call found good is kept, a fault of the part's own run is its fault and stops no other. */
async function part(head, name, job) {
  const file = path.join(head.work, `${name}.json`), before = await readJson(file);
  if (before?.ok) return (say(`${clock()} ${name}: good already, ${before.says}`), before);
  say(`${clock()} ${name} begins`);
  const found = await job().catch((error) => (error.refused ? Promise.reject(error) : { ok: false, says: "did not run to its end", faults: [error.message], passed_over: [], twice: [] }));
  await writeJson(file, found);
  say(`${clock()} ${name}: ${found.ok ? "good" : "NOT GOOD"}, ${found.says}`);
  return found;
}

/** The site's check as a part says it; `why`, the reason it was the whole one where the short one was asked for. */
const siteSays = (record, why = "") => {
  const failed = record.rows.filter((row) => !row.ok);
  return { ok: record.ended && record.rows.length > 0 && !failed.length, says: `${record.rows.length - failed.length} of ${record.rows.length} rows, ${record.whole ? "the whole check" : "the short check"}${why && ` (${why})`}, ${(record.seconds / 60).toFixed(0)} min`, faults: failed.map((row) => row.name), passed_over: [], twice: [] };
};

async function check(settings, id, branch) {
  if (!CANDIDATE.test(id ?? "")) refuse("check takes a candidate's id: v78-c1");
  const head = await headOf(settings, id, branch, "HEAD");
  say(`${id}: ${head.commit}`);
  const found = {};
  await Promise.all([
    (async () => {
      found["Node tests"] = await part(head, "node", () => nodeTests(settings, head));
      found["The engine's files"] = await part(head, "engine-files", () => engineTests(settings, head));
    })(),
    (async () => (found["Browser"] = await part(head, "browser-set", () => browserSet(settings, head, say))))(),
  ]);
  if (Object.values(found).every((one) => one.ok)) {
    found["Staged"] = await part(head, "staged", async () => {
      await stageHead(settings, head);
      const { totals } = await releaseOf(settings, id);
      return { ok: true, says: `r/${id}/, ${totals.files} files of its own, ${totals.store.written.objects} of its ${totals.store.objects} objects new in the store (${mb(totals.store.written.bytes)})`, faults: [], passed_over: [], twice: [] };
    });
    if (found["Staged"].ok) await atOnce([
      async () => (found["The site's check"] = await part(head, "site", async () => siteSays(await checkSite(settings, head, { say })))),
      async () => (found["Pictures"] = await part(head, "pictures-beside", () => picturesBeside(settings, head, say))),
    ], Math.min(2, settings.browsers_at_once), (job) => job());
  } else found["The site"] = { ok: false, says: "not staged: what comes before is not good", faults: [], passed_over: [], twice: [] };
  const good = Object.values(found).every((one) => one.ok);
  const list = (title, of) => {
    const lines = Object.entries(found).flatMap(([name, one]) => one[of].map((line) => `  ${name}: ${line}`));
    return lines.length ? ["", title, ...lines.slice(0, 40), ...(lines.length > 40 ? [`  and ${lines.length - 40} more`] : [])] : [];
  };
  const page = [`${id}: ${good ? "GOOD" : "NOT GOOD"}`, `${head.commit}, ${today()} ${clock()}`, "", ...Object.entries(found).map(([name, one]) => `${one.ok ? "good" : "FAIL"}  ${name.padEnd(20)} ${one.says}`), ...(found["Pictures"] ? [`      look at ${path.join(head.work, "pictures", "index.html")}`] : []), ...list("At fault:", "faults"), ...list("Run more than once:", "twice"), ...list("Passed over:", "passed_over"), ""].join("\n");
  await writeFile(path.join(head.work, "results.txt"), page);
  await writeJson(path.join(head.work, "results.json"), { id, commit: head.commit, good });
  say(`\n${page}`);
  return good;
}

/** What the public page will have that it has not now, and the other way, by the two releases' own lists. */
function changeOf(settings, now, next) {
  const named = (release) => new Map(release.store.objects.map((object) => [object.key ?? object.role, object]));
  const [old, fresh] = [named(now), named(next)], of = (release) => release.viewer.commit;
  const list = (title, items) => (items.length ? [`  ${title}: ${items.length}${items.length ? ` (${items.slice(0, 6).join(", ")}${items.length > 6 ? ", …" : ""})` : ""}`] : []);
  const changed = [...fresh].filter(([key, object]) => old.has(key) && old.get(key).address !== object.address);
  const log = git(settings.repository, ["log", "--oneline", "--no-merges", `${of(now)}..${of(next)}`, "--", "visualizer"], { may: true })?.split("\n").filter(Boolean) ?? [];
  return [
    `  files a visitor fetches anew: ${changed.length} of ${fresh.size}${changed.length ? `, ${mb(changed.reduce((sum, [, object]) => sum + (object.br?.bytes ?? object.bytes), 0))} as sent` : ""}`,
    ...list("changed", changed.map(([key]) => key)), ...list("new", [...fresh.keys()].filter((key) => !old.has(key))), ...list("no longer there", [...old.keys()].filter((key) => !fresh.has(key))),
    `  commits of the viewer since: ${log.length}`, ...log.slice(0, 20).map((line) => `    ${line}`), ...(log.length > 20 ? [`    and ${log.length - 20} more`] : []),
  ];
}

async function stage(settings, id) {
  if (!RELEASE.test(id ?? "")) refuse("stage takes a release's id: v78");
  const { repository, remote, main } = settings;
  const candidate = (await candidateOf(settings, id)) ?? refuse(`no candidate ${id}-c… stands with a whole check that it passed: node tools/release.mjs check ${id}-c1`);
  git(repository, ["fetch", "--quiet", remote, main]);
  // The tests and the browser set were run on the candidate's viewer and on no other: asked before the id is used.
  const commitOf = async (one) => (await readJson(path.join(workOf(settings, one), "head.json")))?.commit, viewerOf = (commit) => git(repository, ["rev-parse", `${commit}:visualizer`]);
  if (viewerOf((await commitOf(id)) ?? "FETCH_HEAD") !== viewerOf(await commitOf(candidate))) refuse(`the viewer on ${remote}/${main} is not ${candidate}'s, and its tests and browser set were not run: node tools/release.mjs check ${id}-c${Number(candidate.split("-c")[1]) + 1} ${remote}/${main}`);
  const head = await headOf(settings, id, undefined, "FETCH_HEAD");
  say(`${id}: ${head.commit}, after the candidate ${candidate}`);
  await stageHead(settings, head);
  const standing = await checkOf(settings, id);
  const record = standing ?? (await checkSite(settings, head, { passed: path.join(workOf(settings, candidate), "site-check", "site-check.json"), say }));
  const result = siteSays(record, record.whole ? record.why : ""), pointer = await pointerOf(settings);
  if (!result.ok) {
    say(`\n${id} is staged and NOT GOOD: ${result.says}\n${result.faults.map((row) => `  ${row}`).join("\n")}\nNothing is public. Its faults are mended in another head, with another candidate.`);
    return false;
  }
  const next = await releaseOf(settings, id), now = pointer && (await releaseOf(settings, pointer));
  // What the owner can have agreed to: the candidate, where the release is the candidate again, and otherwise this release alone.
  const seen = record.whole ? id : candidate;
  await writeJson(path.join(head.work, "ready.json"), { id, commit: head.commit, candidate, pointer, seen, since: (await releaseOf(settings, seen)).date, check: result.says });
  const page = [
    `${id} is staged and checked: ${result.says}`, `  ${head.commit}`,
    ...(record.whole ? [`  It is not ${candidate} again: the owner agrees to ${id} itself.`] : []), "",
    `What will change: ${new URL("/", settings.public)} names ${pointer ?? "no release"} now, and will name ${id}`,
    ...(now?.store ? changeOf(settings, now, next) : []),
    `  the unlisted page's pointer stays (${(await pointerOf(settings, ".unlisted.html")) ?? "none"})`, "",
    "Nothing is public yet. With the owner's word:",
    `  node tools/release.mjs publish ${id} --agreed ${today()} --what "one line on what it brings"`, "",
  ].join("\n");
  await writeFile(path.join(head.work, "will-change.txt"), page);
  say(`\n${page}`);
  return true;
}

async function publish(settings, id, { agreed, what }) {
  if (!RELEASE.test(id ?? "")) refuse("publish takes a release's id: v78");
  const work = workOf(settings, id), ready = (await readJson(path.join(work, "ready.json"))) ?? refuse(`${id} is not staged: node tools/release.mjs stage ${id}`);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(agreed ?? "") || Number.isNaN(Date.parse(agreed))) refuse("publish takes the day the owner agreed: --agreed 2027-01-02");
  if (agreed < ready.since) refuse(`the owner agreed on ${agreed}, and ${ready.seen} was staged on ${ready.since}: that was no agreement to this release`);
  if (agreed > today()) refuse(`${agreed} is still to come`);
  if (!what?.trim() || what.length > 1000) refuse('publish takes what the release brings, for the tag and the record: --what "one line"');
  if (/\/(?:home|mnt|tmp|Users)\/|@|[0-9a-f]{8}-[0-9a-f]{4}-/.test(what)) refuse("--what goes on public record: no path of a machine, no address, no secret id");
  const held = (await checkOf(settings, id)) ?? refuse(`${id} has no check that it passed as it stands now: node tools/release.mjs stage ${id}`);
  const before = await readJson(path.join(work, "published.json")), pointer = await pointerOf(settings), tag = `viewer-${id}`;
  // Where the pointer names this release already, an earlier call moved it and stopped later: this one goes on from there.
  const moved = before && pointer === id, done = moved ? { ...before, moved: before.moved ?? new Date().toISOString() } : { ...before, id, agreed, what: what.trim(), left: ready.pointer };
  const keep = () => writeJson(path.join(work, "published.json"), done), tree = await treeAt(settings, path.join(work, "tree"), ready.commit);
  if (!moved && pointer !== ready.pointer) refuse(`the pointer names ${pointer}, and not ${ready.pointer} as when ${id} was staged: stage it again and look at what will change`);
  if (!moved && !done.tagged) holdTagFree(settings, tag);

  if (!moved) {
    await keep(); // which release it takes the place of, known before the pointer moves
    await movePointer(settings, id, path.join(work, "root-before"), say);
    done.moved = new Date().toISOString();
    await keep();
  }
  try {
    say(`${clock()} the public page is asked`);
    done.asked = await askPublic(settings, id, tree, path.join(work, "public"));
    say(`  ${done.asked}`);
  } catch (error) {
    say(`\n${id} IS PUBLIC AND DOES NOT ANSWER AS IT SHOULD: ${error.message}\nNo tag is made and nothing is on record. Ask again with the same command, or take it back: node tools/release.mjs back`);
    return false;
  }
  await keep();
  try {
    if (!done.tagged) tagRelease(settings, tag, ready.commit, `Viewer ${id}, public since ${done.moved.slice(0, 10)}\n\n${done.what}\n`);
  } catch (error) {
    say(`\n${id} is public and answers as it should, and its tag is not at the remote: ${error.message}\nNothing is on record yet. The same command goes on from here.`);
    return false;
  }
  done.tagged = tag;
  await keep();
  const date = done.moved.slice(0, 10), release = await releaseOf(settings, id);
  const entry = { id, date, agreed: done.agreed, previous: done.left, tag, viewer_revision: ready.commit, engine_revision: release.engine.revision, site_check: `${held.rows.length} of ${held.rows.length} rows${held.whole ? "" : `, the short check after ${ready.candidate}'s whole one`}`, note: done.what };
  await writeRecord(settings, (versions) => [entry, ...versions.filter((one) => one.id !== id)]);
  const note = [`# Viewer ${id}, public since ${date}`, "", done.what, "", `- Commit ${ready.commit}, tag ${tag}, in place of ${done.left ?? "nothing"}.`, `- Checks: ${ready.check}; before it the candidate ${ready.candidate} (its page: results.txt in its folder).`, `- The public page: ${done.asked}.`, ...(done.left ? changeOf(settings, await releaseOf(settings, done.left), release).filter((line) => !line.startsWith("    ")).map((line) => `- ${line.trim()}`) : []), "", "Still to do: commit artifacts.json.", ""].join("\n");
  await writeFile(path.join(work, "note.md"), note);
  for (const one of [id, ready.candidate]) await dropTree(settings, path.join(workOf(settings, one), "tree"));
  say(`\n${id} is public. The tag ${tag} is pushed, the record written (commit artifacts.json), and a draft of the note stands at ${path.join(work, "note.md")}`);
  return true;
}

async function back(settings) {
  const id = (await pointerOf(settings)) ?? refuse("the pointer names no release");
  const work = workOf(settings, id), done = await readJson(path.join(work, "published.json"));
  if (!done?.left) refuse(`no release on record here that ${id} took the place of: node tools/stage_site.mjs --site SITE --id ID --release moves the pointer by hand`);
  const ready = await readJson(path.join(work, "ready.json")), tree = await treeAt(settings, path.join(work, "tree"), ready.commit);
  await movePointer(settings, done.left, path.join(work, "root-before-back"), say);
  await writeJson(path.join(work, "published.json"), { ...done, moved: null, taken_back: new Date().toISOString() });
  await writeRecord(settings, (versions) => versions.map((one) => (one.id === id ? { ...one, taken_back: today() } : one)));
  const asked = await askPublic(settings, done.left, tree, path.join(work, "public")).catch((error) => (say(`\nThe pointer names ${done.left} again, and the public page does not answer as it should: ${error.message}`), null));
  if (asked) say(`\nThe public page is ${done.left} again: ${asked}.${done.tagged ? ` The tag ${done.tagged} stays, and the record says that ${id} was taken back (commit artifacts.json).` : ""}`);
  return Boolean(asked);
}

const [step, ...words] = process.argv.slice(2), option = (name) => (words.includes(name) ? words[words.indexOf(name) + 1] : undefined);
const plain = step === "check" ? words : words.slice(0, 1);
try {
  const steps = { check, stage, publish: (settings, id) => publish(settings, id, { agreed: option("--agreed"), what: option("--what") }), back };
  if (!steps[step]) refuse("give a step: check ID [BRANCH], stage ID, publish ID --agreed DAY --what WORDS, or back");
  const settings = settingsFrom(process.env.CELLS_RELEASE_SETTINGS, fileURLToPath(new URL("release.settings.example.json", import.meta.url)));
  await mkdir(settings.work, { recursive: true });
  process.exitCode = (await steps[step](settings, ...plain)) ? 0 : 1;
} catch (error) {
  console.error(error.refused ? `refused: ${error.message}` : error.stack);
  process.exitCode = error.refused ? 2 : 1;
}
