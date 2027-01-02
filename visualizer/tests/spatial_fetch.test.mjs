// A fetch that did not arrive is not a check that failed (src/lenses/spatial_fetch.js; VIEWER_AND_PACKAGER.md, section
// 18, "A fetch that did not arrive"), without a browser or a server: the page's fetch of a play package's files, given to
// the reader's own `httpResolver` as its `fetch`, over a fetch underneath that answers as a script says, with the pauses
// on a clock of the test's own. A fetch that did not arrive (a TypeError, a body cut off, a 5xx, 408 or 429) is tried
// again after 1, 2 and 4 s and then waits for "Try again" or the browser online again, never handed to the resolver; where the
// server says how long to wait, no sooner than that, one file after another, without a press; a 404,
// a 410, a redirect and a file over the cap are handed on at once, and the reader refuses as before; an abort ends a wait
// at once. Each "never draw" of the round is planted a fault that its row must catch.
//
// Its seconds: well under 1 (no package, no server, no lens: Responses made in memory, the clock the test's own). Its
// reason: the view's fetch is a module of its own, and no other Node test reads the resolver over HTTP; the browser
// check's rows (tools/lib/spatial_fetch_rows.mjs) read the page, the card and the browser's own dropped requests.
//
//   node --test tests/spatial_fetch.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { httpResolver } from "../src/spatial/resolver.js";
import { ReplayProblem } from "../src/spatial/contract.js";
import { COUNTED, FetchLine, FetchWaits, LONGEST, PAUSES, SPACE, fetchWords, retryAfter } from "../src/lenses/spatial_fetch.js";
import { LandingLens } from "../src/ui/landing.js";

const BASE = "http://pages.test/packages/one", PATH = "runs/solved/data/field-0002.bin";
const BYTES = Uint8Array.from({ length: 64 }, (_, n) => (n * 37) % 251);

/** Let every promise and task the module started run. */
const flush = async () => {
  for (let k = 0; k < 25; k += 1) await new Promise((resolve) => setImmediate(resolve));
};

/** The test's clock: the module's pauses are timers on it, fired one at a time by `next`. */
function clock() {
  let now = 0, id = 0;
  const due = new Map(), delays = [];
  return {
    now: () => now,
    delays,
    timers: {
      set: (fn, ms) => {
        delays.push(ms);
        due.set(++id, { fn, at: now + ms });
        return id;
      },
      clear: (key) => due.delete(key),
    },
    pending: () => due.size,
    async next() {
      const [key, item] = [...due].sort((a, b) => a[1].at - b[1].at)[0] ?? [];
      if (!item) return false;
      due.delete(key);
      now = item.at;
      item.fn();
      await flush();
      return true;
    },
  };
}

const answer = (status, bytes = BYTES) => new Response(status === 200 ? bytes.slice() : `status ${status}`, { status, headers: status === 200 ? { "content-length": String(bytes.length) } : {} });
/** A body whose bytes stop after `at` of them, as a connection cut part way. */
const cut = (at) => {
  let pulls = 0;
  return new Response(new ReadableStream({ pull(controller) { if (pulls++ === 0) controller.enqueue(BYTES.slice(0, at)); else controller.error(new TypeError("network error")); } }), { status: 200, headers: { "content-length": String(BYTES.length) } });
};

/**
 * The fetch underneath, answering from a script, one step a call: "drop" (the browser's own failure: a TypeError), a
 * status (an answer of it), "cut:N" (a body stopped after N bytes), or a function of the request.
 */
function scripted(steps) {
  const calls = [];
  const fetch = async (url, init = {}) => {
    calls.push({ url, redirect: init.redirect, cache: init.cache });
    if (init.signal?.aborted) throw init.signal.reason;
    const step = steps.length ? steps.shift() : 200;
    if (typeof step === "function") return step(url, init);
    if (step === "drop") throw new TypeError("Failed to fetch");
    if (typeof step === "string" && step.startsWith("cut:")) return cut(Number(step.slice(4)));
    return answer(step);
  };
  return { fetch, calls };
}

/** The view's fetch over a script, its resolver, and the test's clock. */
function made(steps, options = {}) {
  const time = clock(), script = scripted(steps);
  const waits = new FetchWaits({ base: BASE, fetch: script.fetch, timers: time.timers, now: time.now, online: options.online ?? new EventTarget() });
  return { time, script, waits, resolver: httpResolver(BASE, { fetch: waits.fetch }) };
}

/** A read, and whether it has settled yet. */
function reading(resolver, path = PATH, options = {}) {
  const state = { settled: false, value: undefined, error: undefined };
  state.promise = resolver.read(path, { limit: BYTES.length, ...options }).then(
    (value) => ((state.settled = true), (state.value = value)),
    (error) => ((state.settled = true), (state.error = error))
  );
  return state;
}

const same = (buffer) => buffer instanceof ArrayBuffer && Buffer.from(buffer).equals(Buffer.from(BYTES));

test("the pauses are 1, 2 and 4 s, and then the fetch waits for the visitor", () => {
  assert.deepEqual([...PAUSES], [1000, 2000, 4000]);
});

test("a fetch that did not arrive once is tried again after 1 s and read whole; the wait said, then ended", async () => {
  const { time, script, waits, resolver } = made(["drop", 200]);
  const read = reading(resolver);
  await flush();
  assert.equal(read.settled, false, "a dropped fetch is never handed to the resolver");
  assert.equal(waits.size, 1);
  const [wait] = waits.list();
  assert.deepEqual({ path: wait.path, tries: wait.tries, state: wait.state, due: wait.due, reason: wait.reason }, { path: PATH, tries: 1, state: "paused", due: 1000, reason: "Failed to fetch" });
  assert.equal(fetchWords(waits.list(), time.now()), `A file of the package could not be fetched (${PATH}: Failed to fetch): tried 1 time; tried again in 1 s. Nothing is refused for it while it is waited for.`);
  await time.next();
  await read.promise;
  assert.ok(same(read.value), "the bytes the resolver reads are the file's");
  assert.deepEqual(time.delays, [1000]);
  assert.equal(waits.size, 0);
  assert.deepEqual(waits.ended.map(({ path, tries, how }) => ({ path, tries, how })), [{ path: PATH, tries: 1, how: "arrived" }]);
  assert.equal(waits.asked.get(PATH), 2);
  // The resolver's own request, as it asks it, with a redirect asked for by hand (refused here, below).
  assert.deepEqual(script.calls.map((call) => [call.url, call.redirect, call.cache]), [[`${BASE}/${PATH}`, "manual", "no-store"], [`${BASE}/${PATH}`, "manual", "no-store"]]);
});

test("one that does not arrive three times (dropped, a 503, dropped) is tried after 1, 2 and 4 s and arrives", async () => {
  const { time, waits, resolver } = made(["drop", 503, "drop", 200]);
  const read = reading(resolver);
  await flush();
  const seen = [];
  while (!read.settled && (await time.next())) seen.push(waits.list()[0] ? { tries: waits.list()[0].tries, reason: waits.list()[0].reason } : null);
  await read.promise;
  assert.ok(same(read.value));
  assert.deepEqual(time.delays, [1000, 2000, 4000]);
  assert.deepEqual(seen.slice(0, 2), [{ tries: 2, reason: "the server answered 503" }, { tries: 3, reason: "Failed to fetch" }]);
  assert.deepEqual(waits.ended.map(({ tries, how }) => [tries, how]), [[3, "arrived"]]);
});

test("past its pauses it waits for “Try again”, never refused, and the press brings it", async () => {
  const { time, waits, resolver } = made(["drop", "drop", "drop", "drop", 200]);
  const read = reading(resolver);
  await flush();
  for (let k = 0; k < 3; k += 1) assert.ok(await time.next());
  assert.equal(time.pending(), 0, "no pause runs: it waits");
  assert.equal(read.settled, false, "never handed to the resolver as a failure");
  const [wait] = waits.list();
  assert.deepEqual({ tries: wait.tries, state: wait.state, held: waits.held, busy: waits.busy }, { tries: 4, state: "held", held: true, busy: false });
  assert.match(fetchWords(waits.list(), time.now()), /tried 4 times; it waits to be tried again: press “Try again”, or it is tried again when the browser is online again\./);
  waits.retry();
  await read.promise;
  assert.ok(same(read.value));
  assert.deepEqual(waits.ended.map(({ tries, how }) => [tries, how]), [[4, "arrived"]]);
});

test("waiting, it is tried again when the browser says it is online again", async () => {
  const online = new EventTarget();
  const { time, waits, resolver } = made(["drop", "drop", "drop", "drop", 200], { online });
  const read = reading(resolver);
  await flush();
  for (let k = 0; k < 3; k += 1) await time.next();
  assert.equal(waits.held, true);
  online.dispatchEvent(new Event("online"));
  await read.promise;
  assert.ok(same(read.value));
  assert.equal(waits.listening, null, "no listener is left once nothing waits");
});

test("a 404 and a 410 are handed on at once: the reader's path.missing, no wait, one request", async () => {
  for (const status of [404, 410]) {
    const { time, waits, resolver } = made([status]);
    const read = reading(resolver);
    await read.promise;
    assert.equal(read.error?.code, "path.missing");
    assert.equal(read.error.says, `${PATH} is not there (the server answered ${status}).`);
    assert.deepEqual({ made: waits.made, asked: waits.asked.get(PATH), delays: time.delays }, { made: 0, asked: 1, delays: [] });
  }
});

test("a 503, a 408 and a 429 are tried again, and arrive", async () => {
  for (const status of [503, 408, 429, 500]) {
    const { time, waits, resolver } = made([status, 200]);
    const read = reading(resolver);
    await flush();
    assert.equal(waits.list()[0]?.reason, `the server answered ${status}`);
    await time.next();
    await read.promise;
    assert.ok(same(read.value), `${status}`);
    assert.equal(waits.made, 1);
  }
});

/** An answer that asks to be left alone: `after`, its Retry-After, and what else its head says. */
const busy = (after, status = 429, more = {}) => () => new Response("", { status, headers: { "retry-after": after, ...more } });

test("how long the server asks for: seconds, or a date read against the answer's own clock; what cannot be read, or is over, asks for nothing", () => {
  const at = (after, more) => retryAfter(new Headers({ "retry-after": after, ...more }), Date.parse("Fri, 01 Jan 2027 10:00:00 GMT"));
  const date = { date: "Fri, 01 Jan 2027 12:00:00 GMT" };
  assert.deepEqual([at("22"), at(" 7 "), at("0"), at("-5"), at("1.5"), at("soon"), retryAfter(new Headers(), 0)], [22000, 7000, 0, 0, 0, 0, 0]);
  assert.deepEqual([at("Fri, 01 Jan 2027 12:00:30 GMT", date), at("Fri, 01 Jan 2027 10:00:30 GMT"), at("Fri, 01 Jan 2027 11:59:00 GMT", date)], [30000, 30000, 0]);
});

test("a server that says how long to wait is asked again then, by itself, as often as it says so, and never sooner; past five minutes of it the file waits for the visitor", async () => {
  {
    const { time, waits, resolver } = made([busy("22"), busy("14"), busy("3", 503), busy("9"), busy("1"), 200]);
    const read = reading(resolver), asked = [];
    await flush();
    assert.equal(fetchWords(waits.list(), 2000), `The server has had many requests and asks for a pause: the page goes on by itself in 20 s. A file of the package waits (${PATH}). Nothing is refused for it while it is waited for.`);
    while (!read.settled && (await time.next())) asked.push(time.now());
    await read.promise;
    assert.ok(same(read.value));
    assert.deepEqual(asked, [22000, 36000, 39000, 48000, 49000], "five pauses of the server's own, none of the page's three used up");
    // What can wait, waits on (RunChecks.stands) until a minute after the last 429, at 48 s; the 503 at 36 s is no count of requests.
    assert.deepEqual([waits.told, waits.crowded, waits.refused, COUNTED], [false, true, 48000, 60000]);
    waits.now = () => 48000 + COUNTED;
    assert.equal(waits.crowded, false);
  }
  // The other files that wait, whatever for, wait for the server's word too, and ask one after another; a file not asked for yet is asked for once.
  {
    const { time, script, waits, resolver } = made(["drop", "drop", busy("20"), "drop", busy("20"), busy("2"), 200, 200, 200, 200, 200, 200]);
    const reads = [], sent = [], inner = waits.inner;
    waits.inner = (url, init) => (sent.push([time.now(), url.slice(-1)]), inner(url, init));
    for (const name of ["a", "b", "c", "d", "e"]) reads.push(reading(resolver, `${PATH}.${name}`));
    await flush();
    assert.deepEqual(waits.list().map((wait) => wait.due).sort((a, b) => a - b), [0, 1, 2, 3, 4].map((k) => 20000 + k * SPACE));
    assert.match(fetchWords(waits.list(), 19950), /^The server has had many requests and asks for a pause: the page is asking again now\. 5 files of the package wait\. Nothing is refused for them/);
    while (reads.some((read) => !read.settled) && (await time.next()));
    assert.ok(reads.every((read) => same(read.value)));
    const again = sent.slice(5).map(([at]) => at);
    assert.deepEqual(again, [20000, ...[0, 1, 2, 3, 4].map((k) => 22000 + k * SPACE)], "the first is told to wait on, and no other asks before that is over");
    assert.equal(script.calls.length, 11);
  }
  // A word of over five minutes, or so many short ones, is never cut short: the visitor is told, and the press asks.
  {
    const { time, waits, resolver } = made([busy("3600"), busy("200"), busy("200"), 200]);
    const read = reading(resolver);
    await flush();
    assert.deepEqual([waits.held, time.pending()], [true, 0]);
    assert.match(fetchWords(waits.list(), 0), /asks for a pause of 60 min, and by itself the page waits 5 min at most: press “Try again” to ask now\. A file of the package waits/);
    waits.retry();
    await flush();
    assert.deepEqual([waits.held, waits.list()[0].due], [false, 200000]);
    await time.next();
    assert.deepEqual([waits.held, waits.list()[0].asks, 200000 + 200000 > LONGEST], [true, 200000, true]);
    waits.retry();
    await read.promise;
    assert.ok(same(read.value));
  }
  // Planted: the server's word not read, and the page asks sooner than it was told to and then waits for a press.
  try {
    FetchWaits.plant = "deaf";
    const { time, waits, resolver } = made([busy("22"), busy("21"), busy("19"), busy("15"), 200]);
    const read = reading(resolver);
    await flush();
    while (await time.next());
    assert.deepEqual([read.settled, waits.held, time.now()], [false, true, 7000]);
    waits.end();
    await read.promise;
  } finally {
    FetchWaits.plant = null;
  }
});

test("many files that wait ask again one after another, by themselves and when “Try again” is pressed", async () => {
  const { time, script, waits, resolver } = made([...Array(24).fill("drop")]), sent = [], inner = waits.inner;
  waits.inner = (url, init) => (sent.push(time.now()), inner(url, init));
  const reads = Array.from({ length: 6 }, (_, k) => reading(resolver, `${PATH}.${k}`));
  await flush();
  while (await time.next());
  assert.deepEqual([waits.held, waits.busy, script.calls.length], [true, false, 24], "each tried four times");
  waits.retry();
  await flush();
  assert.equal(script.calls.length, 25, "the press: one at once");
  while (await time.next());
  await Promise.all(reads.map((read) => read.promise));
  const apart = (from, to) => Math.min(...sent.slice(from, to).map((at, k, all) => (k ? at - all[k - 1] : SPACE)));
  assert.deepEqual([apart(6, 24), apart(24)], [SPACE, SPACE], `${sent}`);
});

test("a body cut off part way is fetched again and read on from where it stopped; a file not there by then is refused", async () => {
  {
    const { time, waits, resolver } = made(["cut:20", 200]);
    const read = reading(resolver);
    await flush();
    assert.equal(read.settled, false);
    assert.equal(waits.list()[0]?.reason, "its bytes stopped arriving (network error)");
    await time.next();
    await read.promise;
    assert.ok(same(read.value), "the bytes before and after the cut, once each");
  }
  {
    const { time, resolver } = made(["cut:20", 404]);
    const read = reading(resolver);
    await flush();
    await time.next();
    await read.promise;
    assert.equal(read.error?.code, "path.missing");
    assert.equal(read.error.says, `${PATH} is not there (the server answered 404).`);
  }
});

test("an abort ends a wait at once with the abort, in its pause, waiting for the visitor and in a body's wait", async () => {
  for (const where of ["paused", "held", "body"]) {
    const { time, waits, resolver } = made(where === "body" ? ["cut:8"] : ["drop", "drop", "drop", "drop"]);
    const stop = new AbortController();
    const read = reading(resolver, PATH, { signal: stop.signal });
    await flush();
    if (where === "held") for (let k = 0; k < 3; k += 1) await time.next();
    assert.equal(waits.list()[0]?.state, where === "held" ? "held" : "paused", where);
    stop.abort(new DOMException("The seek was left.", "AbortError"));
    await read.promise;
    assert.equal(read.error?.name, "AbortError", `${where}: the abort, as fetch gives it, never a file not there`);
    assert.ok(!(read.error instanceof ReplayProblem), `${where}: no problem of the reader's`);
    assert.deepEqual({ size: waits.size, pending: time.pending(), how: waits.ended.at(-1)?.how }, { size: 0, pending: 0, how: "aborted" }, where);
  }
  // And an abort while its bytes are on their way reaches the resolver as the abort (the answer's own arrayBuffer reads them).
  {
    const slow = (url, init) => new Response(new ReadableStream({ pull: (controller) => new Promise(() => init.signal.addEventListener("abort", () => controller.error(init.signal.reason), { once: true })) }), { status: 200, headers: { "content-length": String(BYTES.length) } });
    const { waits, resolver } = made([slow]);
    const stop = new AbortController();
    const read = reading(resolver, PATH, { signal: stop.signal });
    await flush();
    stop.abort(new DOMException("The seek was left.", "AbortError"));
    await read.promise;
    assert.equal(read.error?.name, "AbortError", "an abort mid-body is the abort");
    assert.equal(waits.made, 0);
  }
  // And the lens letting the package go ends every wait so.
  const { time, waits, resolver } = made(["drop", "drop", "drop", "drop"]);
  const read = reading(resolver);
  await flush();
  waits.end();
  await read.promise;
  assert.equal(read.error?.name, "AbortError");
  assert.equal(time.pending(), 0);
});

test("a redirect is refused at once, as the resolver refuses one; a file stated over the cap is refused before its body is read", async () => {
  {
    const { waits, resolver } = made([() => new Response(null, { status: 302, headers: { location: "/elsewhere" } })]);
    const read = reading(resolver);
    await read.promise;
    assert.equal(read.error?.code, "path.missing");
    assert.match(read.error.says, /could not be fetched \(the server answered with a redirect \(302\), which is refused/);
    assert.equal(waits.made, 0);
  }
  {
    let pulled = 0;
    const big = () => new Response(new ReadableStream({ pull(controller) { pulled += 1; controller.enqueue(new Uint8Array(16)); } }), { status: 200, headers: { "content-length": "4096" } });
    const { waits, resolver } = made([big]);
    const read = reading(resolver, PATH, { limit: 100 });
    await read.promise;
    assert.equal(read.error?.code, "size.cap");
    assert.equal(waits.made, 0);
    assert.ok(pulled <= 1, `its body was not read through (pulled ${pulled})`);
  }
});

test("planted: a dropped fetch handed on at once refuses the read (the old way); a 404 tried again hides a file that is not there", async () => {
  try {
    FetchWaits.plant = "hand on";
    const { waits, resolver } = made(["drop", 200]);
    const read = reading(resolver);
    await read.promise;
    // What the first rows hold fails with the fault: the read is refused as a file not there, and nothing waits.
    assert.equal(read.error?.code, "path.missing");
    assert.equal(waits.made, 0);
    FetchWaits.plant = "not there again";
    const second = made([404, 404, 200]);
    const hidden = reading(second.resolver);
    await flush();
    // What the 404 row holds fails with the fault: a wait is made, and the read is not refused at once.
    assert.equal(hidden.settled, false);
    assert.equal(second.waits.made, 1);
    second.waits.end();
    await hidden.promise;
  } finally {
    FetchWaits.plant = null;
  }
});

test("the card's line: made with the card, written in place as the wait changes, the card made again only as a line comes or goes", async () => {
  const before = globalThis.document;
  globalThis.document = fakeDocument();
  try {
    const { time, waits, resolver } = made(["drop", "drop", "drop", "drop", 200]);
    let shown = 0;
    const line = new FetchLine(waits, { shown: () => (shown += 1) });
    assert.equal(line.line(), null, "nothing waits: no line");
    const read = reading(resolver);
    await flush();
    assert.equal(shown, 1, "a wait began: the card is made again, once");
    const element = line.line();
    assert.equal(element.dataset.state, "paused");
    assert.match(element.textContent, /tried 1 time; tried again in 1 s\. .*Try again$/);
    for (let k = 0; k < 3; k += 1) await time.next();
    assert.equal(shown, 1, "the card is not made again as the wait goes on");
    assert.equal(element.dataset.state, "held", "written in place");
    assert.match(element.textContent, /\(runs\/solved\/data\/field-0002\.bin: Failed to fetch\): tried 4 times; it waits/);
    element.children.find((child) => child.className === "sp-fetch-again").click(); // “Try again”
    await read.promise;
    assert.ok(same(read.value));
    assert.equal(shown, 2, "the wait ended: the card is made again, once, with no line");
    assert.equal(line.line(), null);
    line.dispose();
  } finally {
    globalThis.document = before;
  }
});

test("the landing's list of replays: one that did not arrive is said and asked for again; past its pauses “Try again” brings it, the button standing while its press is tried; let go of, nothing is left waiting", async () => {
  const before = globalThis.document;
  globalThis.document = fakeDocument();
  try {
    /** The landing's section over a list that fails until `until` says otherwise. */
    const landing = (answers) => {
      const lens = Object.assign(Object.create(LandingLens.prototype), { box: { remove() {} } });
      lens.staged = { open() {}, list: async (waits) => (await waits.fetch("packages/index.json")).json() };
      const inner = globalThis.fetch;
      globalThis.fetch = async () => {
        if (answers.shift() === "drop") throw new TypeError("Failed to fetch");
        return new Response(JSON.stringify([{ id: "demo", title: "A demo", level: "play" }]), { status: 200 });
      };
      const section = lens.stagedSection(), find = (name) => section.children.find((child) => child.className.split(" ").includes(name));
      return { lens, waits: lens.listWaits, note: find("landing-note"), again: find("landing-staged-again"), list: find("landing-staged-list"), back: () => (globalThis.fetch = inner) };
    };
    {
      const page = landing([]);
      assert.deepEqual([page.note.textContent, page.again.hidden], ["Reading the list of replays…", true]);
      await flush();
      assert.deepEqual([page.list.children.length, page.note.hidden, page.again.hidden, page.waits.made], [1, true, true, 0], "arrived at once: as before, no wait");
      page.back();
    }
    {
      const page = landing(["drop", "drop", "drop", "drop"]);
      await flush();
      assert.deepEqual([page.note.textContent, page.again.hidden], ["The list of replays did not arrive. Asking for it again…", true]);
      for (let k = 0; k < 3; k += 1) {
        page.waits.retry(); // each pause cut short
        await flush();
      }
      assert.deepEqual([page.note.textContent, page.again.hidden, page.waits.held], ["The list of replays did not arrive.", false, true]);
      page.again.click();
      assert.deepEqual([page.note.textContent, page.again.hidden], ["The list of replays did not arrive. Asking for it again…", false]);
      await flush();
      assert.deepEqual([page.list.children.length, page.list.textContent, page.note.hidden, page.again.hidden], [1, "A demo", true, true]);
      page.back();
    }
    {
      const page = landing(["drop"]);
      await flush();
      assert.equal(page.waits.size, 1);
      page.lens.dispose();
      await flush();
      assert.deepEqual([page.waits.size, page.waits.listening, page.waits.ended.at(-1).how], [0, null, "aborted"]);
      page.back();
    }
  } finally {
    globalThis.document = before;
  }
});

/** As much of a document as the line's elements need (src/ui/dom.js, `h`). */
function fakeDocument() {
  const element = (tag) => {
    const listeners = new Map();
    return {
      nodeType: 1,
      tagName: tag.toUpperCase(),
      className: "",
      dataset: {},
      children: [],
      attributes: {},
      isConnected: true,
      type: "",
      own: "",
      hidden: false,
      replaceChildren(...nodes) {
        this.children = nodes;
      },
      addEventListener: (name, fn) => listeners.set(name, fn),
      click: () => listeners.get("click")?.(),
      setAttribute(name, value) {
        this.attributes[name] = value;
      },
      append(...nodes) {
        this.children.push(...nodes);
      },
      get textContent() {
        return this.own + this.children.map((child) => child.textContent).join("");
      },
      set textContent(value) {
        this.own = String(value);
        this.children = [];
      },
    };
  };
  return { createElement: element, createTextNode: (text) => ({ nodeType: 3, textContent: text }) };
}
