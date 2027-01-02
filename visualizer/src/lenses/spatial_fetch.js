// A fetch that did not arrive is not a check that failed (VIEWER_AND_PACKAGER.md, section 18, "A fetch that did not
// arrive"). The page's fetch of a play package's files over HTTP (src/ui/viewer.js, `pagePackage`, handed to the
// reader's `httpResolver` as its `fetch`), and the card's line that says what it waits for.
//
// A file the server says is not there (404, 410), a redirect (refused: a package's files are where its documents say
// they are), a file over the reader's cap and wrong bytes (the reader's length and digest) refuse the run, as the contract
// says: each is handed on to the resolver at once, as before. A fetch that did not arrive (the network, the server, a
// visitor gone offline) is neither: `fetch` rejecting with a TypeError, a body that stops part way, or a server answering
// 5xx, 408 or 429. Such a fetch is tried again by itself after each of PAUSES, and past them it waits, never handed to the
// resolver as a failure: until "Try again" is pressed on the card, or the browser says it is online again. An abort (a seek
// the playhead left, the view let go) ends a wait at once with the abort, as `fetch` does.
//
// Where the server says how long to wait (Retry-After, as a site's limit on requests does with its 429), its word is kept:
// no file that waits is tried again before it, none of PAUSES is used up by it, and the page goes on by itself when it is
// over, for LONGEST at most; past that the file waits for the visitor, as above. Files that wait are tried again one after
// another, SPACE apart, whatever they wait for and when “Try again” is pressed too. A file not asked for yet is still asked
// for once at once: a copy of it nearer than the server may answer.
//
// The body is read here, and only as the resolver reads it: the answer is handed on as soon as its head is in, with the
// head's length, so that the resolver refuses a file whose stated length is over its cap before any of its body is read,
// as it does today. Its bytes come through a stream of this module's own, read by the answer's own `arrayBuffer`
// (Arriving); where they stop part way, the file is fetched again (waited for as above) and read on from where it
// stopped. Where that fetch again says the file is not there now, the body ends in the reader's own problem for it
// (`path.missing`, in the resolver's words), so that the run is refused.
//
// Why here and not in src/ui: it serves the spatial view's play packages alone, and the card's line is the lens's
// (src/lenses/spatial.js makes the line from the `fetches` the page hands it; src/lenses/spatial_card.js, `own`, puts it
// under the experiment's standing). The page makes one FetchWaits for each package it opens (`pagePackage`). A folder
// the visitor chose has no network, and is read as before (`filesResolver`).

import { h } from "../ui/dom.js";
import { ReplayProblem } from "../spatial/contract.js";

/**
 * The pauses before a fetch that did not arrive is tried again by itself, in ms: after its first try, its second and its
 * third. Past the last it waits for the visitor's press, or for the browser to say it is online again. Four tries in
 * about 7 s: long enough for a server or a network that stumbled, short enough that a visitor is not left waiting unsaid.
 */
export const PAUSES = Object.freeze([1000, 2000, 4000]);

/** The least time between two files tried again, in ms: 400 a minute, which leaves room for the page's other requests under the site's own limit (600 a minute in all, deploy/caddy/site.caddy). */
export const SPACE = 150;

/** How long the site's own limit counts a request, in ms: so long after it refused one, all that was asked for before has left its count. */
export const COUNTED = 60 * 1000;

/** The longest a file waits by itself on the server's word, in ms, from the first such word: then it waits for the visitor. */
export const LONGEST = 5 * 60 * 1000;

/**
 * How long an answer asks to be left alone, in ms (its Retry-After: whole seconds, or a date, which is read against the
 * answer's own Date where it has one, so that a visitor's clock that is wrong does not matter); 0 where it says nothing
 * that can be read, or a time that is over. `now`: the visitor's clock, in ms.
 */
export function retryAfter(headers, now) {
  const word = (headers.get("retry-after") ?? "").trim();
  if (/^\d+$/.test(word)) return Number(word) * 1000;
  if (!/ GMT$/.test(word)) return 0;
  return Math.max(0, Date.parse(word) - (Date.parse(headers.get("date") ?? "") || now)) || 0;
}

/** A server's answer that is a fetch that did not arrive: its own error (5xx), a request it timed out (408), too many at once (429). */
export const NOT_ARRIVED = (status) => status === 408 || status === 429 || (status >= 500 && status <= 599);

/** The answers that say the file is not there: handed on at once, and the reader refuses the run (`path.missing`). */
const NOT_THERE = (status) => status === 404 || status === 410;

/** How many waits ended this keeps, the last ones, for the check's rows. */
const KEPT = 32;

/** An abort, as `fetch` gives one: the signal's own reason where it has one. */
const abortOf = (signal) => signal?.reason ?? new DOMException("The operation was aborted.", "AbortError");

/** The words of a failure, as the resolver cuts them. */
const wordsOf = (error) => String(error?.message || error).slice(0, 120);

/** Whether an answer asked for with `redirect: "manual"` is a redirect: the browser's opaque one, or Node's own 3xx. */
const redirected = (response) => response.type === "opaqueredirect" || (response.status >= 300 && response.status < 400);

/**
 * The page's fetches of one play package, and what each that did not arrive waits for. `fetch` is what the resolver is
 * given (a function of its own, bound). Options, for the Node test: `base`, the package's address (each wait is said by
 * its path inside it); `fetch`, the fetch underneath; `pauses`; `online`, what says the browser is online again (the
 * window: its `online` event); `timers` ({ set(fn, ms), clear(id) }) and `now()`.
 */
export class FetchWaits {
  /**
   * For the browser check's rows alone, never set by the page: a fault planted, or null. "hand on": a fetch that did not
   * arrive handed on to the resolver at once, as before this round; "not there again": a 404 or 410 tried again as a
   * fetch that did not arrive; "deaf": the server's Retry-After not read, as before 1 January 2027.
   */
  static plant = null;

  constructor({ base = "", fetch = null, pauses = PAUSES, online = null, timers = null, now = null } = {}) {
    this.root = String(base).replace(/\/+$/, "");
    this.inner = fetch ?? ((...args) => globalThis.fetch(...args));
    this.pauses = pauses;
    this.online = online;
    this.timers = timers ?? { set: (fn, ms) => setTimeout(fn, ms), clear: (id) => clearTimeout(id) };
    this.now = now ?? (() => Date.now());
    // Each fetch waited for: { path, tries, reason, state: "paused" | "trying" | "held", due, since }; `told`: it waits on the server's word.
    this.waits = new Set();
    this.notBefore = 0; // what the server said last: nothing that waits is tried again before it
    this.refused = null; // when the server last said that there were too many requests (429)
    this.made = 0; // the waits made so far
    this.ended = []; // the last waits ended: { path, tries, reasons, how: "arrived" | "handed on" | "aborted" }
    this.asked = new Map(); // path -> the requests made for it, each try counted (for the check's rows)
    this.listeners = new Set();
    this.onOnline = () => this.retry();
    this.listening = null;
    this.fetch = (url, init, what) => this.get(url, init, what);
  }

  /** A file's path inside the package, from its address. */
  pathOf(url) {
    const text = String(url);
    return this.root && text.startsWith(`${this.root}/`) ? text.slice(this.root.length + 1) : text;
  }

  /** Told as the waits change: fn({ list }) where `list` is true when a wait began or ended. Returns its letting go. */
  listen(fn) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  tell(list) {
    for (const fn of [...this.listeners]) fn({ list });
  }

  /** The waits now, oldest first. */
  list() {
    return [...this.waits];
  }

  get size() {
    return this.waits.size;
  }

  /** Whether a fetch waits for the visitor (its tries by itself spent). */
  get held() {
    for (const wait of this.waits) if (wait.state === "held") return true;
    return false;
  }

  /** Whether a fetch is being tried again by itself: in its pause, or tried again now. */
  get busy() {
    for (const wait of this.waits) if (wait.state !== "held") return true;
    return false;
  }

  /** Whether a fetch waits on the server's word: nothing is asked for meanwhile that is not needed yet. */
  get told() {
    for (const wait of this.waits) if (wait.told) return true;
    return false;
  }

  /**
   * Whether the server still counts much of what was asked for before it said there were too many requests. Its word ends
   * as the first of them leaves its count, with room for a few files and no more: what can wait, waits until all have left.
   */
  get crowded() {
    const past = this.now() - (this.refused ?? -Infinity);
    return past >= 0 && past < COUNTED;
  }

  /** Whether a data file of a run's (its store's index names it) waits for the visitor. */
  holds(run) {
    const store = run?.store, names = store?.index?.resources;
    if (!names) return false;
    const base = store.base ? `${store.base}/` : "";
    for (const wait of this.waits) if (wait.state === "held" && wait.path.startsWith(base) && Object.hasOwn(names, wait.path.slice(base.length))) return true;
    return false;
  }

  /** Every waiting fetch tried again, the first now and the others SPACE apart: the card's "Try again", and the browser online again. */
  retry() {
    const waiting = this.list().filter((wait) => wait.go);
    this.notBefore = 0; // the visitor asks: a server that still wants its pause says so to the first, and the others wait on
    for (const wait of waiting) wait.toldSince = null;
    waiting[0]?.go();
    this.line(waiting.slice(1), () => this.now() + SPACE);
  }

  /** The server asks to be left alone for `ms`: every file that was to be tried again sooner is moved back. */
  hear(ms) {
    this.notBefore = Math.max(this.notBefore, this.now() + ms);
    const sooner = this.list().filter((wait) => wait.state === "paused" && wait.due < this.notBefore);
    this.line(sooner.sort((a, b) => a.due - b.due), (wait) => wait.due);
  }

  /** The files `waits` put in the line anew, in their order, each at the time `at` gives for it or as soon after as there is room. */
  line(waits, at) {
    const wanted = waits.map((wait) => at(wait));
    for (const wait of waits) this.unset(wait);
    waits.forEach((wait, k) => this.place(wait, wanted[k]));
    if (waits.length) this.tell(false);
  }

  /** A file's next try: at `at`, or as soon after as the server's word allows and keeps SPACE between it and every other's. */
  place(wait, at) {
    const now = this.now();
    if (at < this.notBefore) {
      at = this.notBefore;
      wait.told = true;
      wait.toldSince ??= now;
      if (at - wait.toldSince > LONGEST) {
        wait.state = "held";
        wait.asks = at - now;
        return;
      }
    }
    const taken = this.list().flatMap((other) => (other !== wait && other.due !== null ? [other.due] : []));
    for (const due of taken.sort((a, b) => a - b)) if (Math.abs(due - at) < SPACE) at = due + SPACE;
    wait.state = "paused";
    wait.due = at;
    wait.timer = this.timers.set(() => wait.go?.(), at - now);
  }

  unset(wait) {
    if (wait.timer != null) this.timers.clear(wait.timer);
    wait.timer = null;
    wait.due = null;
  }

  /**
   * Every wait ended with an abort (the lens let go of the package): what waited for it is told so, as `fetch` tells an
   * abort. The fetches still to come are fetched as before.
   */
  end(words = "The view of the package was let go.") {
    const error = new DOMException(words, "AbortError");
    for (const wait of [...this.waits]) {
      wait.cut = error; // one being tried now ends at its next failure, never waited for again
      wait.stop?.(error);
    }
  }

  /**
   * The page's fetch: an answer handed on (as `fetch` gives it), or a wait until one arrives. `what` names a file that is
   * not the package's own (the page's list of its packages, which is read before any file of one), for the words of its wait.
   */
  async get(url, init = {}, what = null) {
    const signal = init.signal ?? null;
    if (signal?.aborted) throw abortOf(signal);
    const one = new Fetching(this, url, init, what);
    try {
      const response = await one.answer();
      if (!response.ok || response.body === null) {
        one.done("handed on");
        return response;
      }
      return one.readable(response);
    } catch (error) {
      one.done(error?.name === "AbortError" ? "aborted" : "handed on");
      throw error;
    }
  }

  // ---- the waits, kept by Fetching

  begin(one) {
    const wait = { path: one.path, what: one.what, tries: 0, reason: null, reasons: [], state: "trying", due: null, since: this.now(), go: null, stop: null, cut: null, timer: null, status: null, own: 0, told: false, toldSince: null, asks: 0 };
    this.waits.add(wait);
    this.made += 1;
    const online = this.online ?? globalThis.window ?? null;
    if (!this.listening && online?.addEventListener) {
      online.addEventListener("online", this.onOnline);
      this.listening = online;
    }
    this.tell(true);
    return wait;
  }

  finish(wait, how) {
    if (!this.waits.delete(wait)) return;
    this.ended.push({ path: wait.path, tries: wait.tries, reasons: wait.reasons, how });
    if (this.ended.length > KEPT) this.ended.shift();
    if (!this.waits.size && this.listening) {
      this.listening.removeEventListener("online", this.onOnline);
      this.listening = null;
    }
    this.tell(true);
  }

  count(path) {
    this.asked.set(path, (this.asked.get(path) ?? 0) + 1);
  }
}

/** One fetch of one file: its tries, its wait once it has not arrived, and its body read as the resolver reads it. */
class Fetching {
  constructor(waits, url, init, what) {
    this.waits = waits;
    this.url = url;
    this.path = waits.pathOf(url);
    this.what = what;
    this.signal = init.signal ?? null;
    // A redirect is refused by the resolver (`redirect: "error"`), and fetch then rejects as it does for a fetch that did not
    // arrive: asked for by hand, it is told apart, and refused at once.
    this.refuseRedirect = init.redirect === "error";
    this.init = this.refuseRedirect ? { ...init, redirect: "manual" } : init;
    this.wait = null;
  }

  /** An answer that is the server's last word on the file (not one of NOT_ARRIVED), or a rejection handed on. */
  async answer() {
    for (;;) {
      if (this.signal?.aborted) throw abortOf(this.signal);
      let response = null, reason = null, pause = 0;
      this.waits.count(this.path);
      try {
        response = await this.waits.inner(this.url, this.init);
      } catch (error) {
        if (this.signal?.aborted || error?.name === "AbortError") throw this.signal?.aborted ? abortOf(this.signal) : error;
        if (FetchWaits.plant === "hand on") throw error;
        reason = wordsOf(error);
      }
      if (response) {
        if (this.refuseRedirect && redirected(response)) throw new TypeError(`the server answered with a redirect${response.status ? ` (${response.status})` : ""}, which is refused: a package's files are where its documents say they are`);
        const again = NOT_ARRIVED(response.status) || (FetchWaits.plant === "not there again" && NOT_THERE(response.status));
        if (!again || FetchWaits.plant === "hand on") {
          if (this.wait && response.ok) this.done("arrived");
          return response;
        }
        reason = `the server answered ${response.status}`;
        if (FetchWaits.plant !== "deaf") pause = retryAfter(response.headers, this.waits.now());
        response.body?.cancel?.().catch(() => {});
      }
      await this.failed(reason, response?.status ?? null, pause);
    }
  }

  /**
   * It did not arrive: said, and waited for (a pause, or the visitor), then tried again. `status`: the server's answer,
   * where it gave one, and `pause` how long it asked to be left alone, in ms (0: it did not say). Rejects with an abort.
   */
  failed(reason, status = null, pause = 0) {
    const waits = this.waits;
    const wait = (this.wait ??= waits.begin(this));
    wait.tries += 1;
    wait.reason = reason;
    wait.reasons.push(reason);
    if (wait.reasons.length > 8) wait.reasons.shift();
    wait.status = status;
    if (wait.cut) return Promise.reject(wait.cut);
    wait.told = false;
    if (!pause) wait.own += 1;
    const delay = pause || waits.pauses[wait.own - 1];
    return new Promise((resolve, reject) => {
      const signal = this.signal;
      const settle = () => {
        waits.unset(wait);
        wait.go = null;
        wait.stop = null;
        signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = () => wait.stop?.(abortOf(signal));
      wait.go = () => {
        settle();
        wait.state = "trying";
        waits.tell(false);
        resolve();
      };
      wait.stop = (error) => {
        settle();
        reject(error);
      };
      if (signal?.aborted) return wait.stop(abortOf(signal));
      signal?.addEventListener("abort", onAbort, { once: true });
      const due = waits.now() + delay;
      if (status === 429) waits.refused = waits.now();
      if (pause) waits.hear(pause);
      if (delay === undefined) wait.state = "held";
      else waits.place(wait, pause ? 0 : due);
      if (!wait.told) wait.toldSince = null;
      waits.tell(false);
    });
  }

  /** The wait ended (or none was made): it arrived, was handed on, or was aborted. */
  done(how) {
    if (!this.wait) return;
    const wait = this.wait;
    this.wait = null;
    this.waits.finish(wait, how);
  }

  /**
   * The answer handed on with its head, its body read through this stream as the resolver reads it: bytes that stop part
   * way are fetched again (waited for) and read on from where they stopped.
   */
  readable(first) {
    let reader = first.body.getReader(), given = 0, skip = 0;
    const one = this;
    const body = new ReadableStream(
      {
        async pull(controller) {
          for (;;) {
            let chunk;
            try {
              chunk = await reader.read();
            } catch (error) {
              if (one.signal?.aborted || error?.name === "AbortError") return controller.error(one.signal?.aborted ? abortOf(one.signal) : error);
              if (FetchWaits.plant === "hand on") return controller.error(error);
              try {
                await one.failed(`its bytes stopped arriving (${wordsOf(error)})`);
                const again = await one.answer();
                if (!again.ok || again.body === null) {
                  one.done("handed on");
                  return controller.error(new ReplayProblem("path.missing", `${one.path} is not there (the server answered ${again.status}).`, one.path));
                }
                reader = again.body.getReader();
                skip = given;
                continue;
              } catch (failure) {
                one.done(failure?.name === "AbortError" ? "aborted" : "handed on");
                return controller.error(failure?.name === "AbortError" ? failure : new ReplayProblem("path.missing", `${one.path} could not be fetched (${wordsOf(failure)}).`, one.path));
              }
            }
            if (chunk.done) {
              one.done("arrived");
              return controller.close();
            }
            let bytes = chunk.value;
            if (skip > 0) {
              if (bytes.byteLength <= skip) {
                skip -= bytes.byteLength;
                continue;
              }
              bytes = bytes.subarray(skip);
              skip = 0;
            }
            given += bytes.byteLength;
            return controller.enqueue(bytes);
          }
        },
        cancel(reason) {
          one.done("aborted");
          return reader.cancel(reason);
        },
      },
      { highWaterMark: 0 }
    );
    return new Arriving(body, { status: first.status, statusText: first.statusText, headers: first.headers });
  }
}

/**
 * The answer handed to the resolver: a Response over the stream above, whose bytes `arrayBuffer` reads with a reader of
 * the view's own, so that an abort and the reader's problem reach the resolver as they are (the browser's own reading of
 * a body of the page's making gives a TypeError, "Failed to fetch", for any error of the stream's: measured on the card's
 * Chrome, 10 December 2026). Read once, as any body is.
 */
class Arriving extends Response {
  async arrayBuffer() {
    const reader = this.body.getReader(), parts = [];
    let length = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      length += value.byteLength;
    }
    const whole = new Uint8Array(length);
    let at = 0;
    for (const part of parts) {
      whole.set(part, at);
      at += part.byteLength;
    }
    return whole.buffer;
  }
}

/** A time in the card's words: seconds, then minutes, then hours, never said shorter than it is. */
const lengthOf = (ms) => (ms <= 99e3 ? `${Math.max(1, Math.ceil(ms / 1000))} s` : ms <= 5400e3 ? `${Math.ceil(ms / 60e3)} min` : `${Math.ceil(ms / 3600e3)} h`);

/** How long until the next of `list` is tried again, in ms; 0 where one is being tried or is next in the line; null where all wait for the visitor. */
function nextOf(list, now) {
  if (list.some((wait) => wait.state === "trying")) return 0;
  const due = Math.min(...list.flatMap((wait) => (wait.state === "paused" ? [wait.due] : [])));
  return due === Infinity ? null : due - now <= SPACE ? 0 : due - now;
}

/**
 * The card's words for the waits now, oldest first: which file, what the browser or the server said, how many times it
 * was tried, and when it is tried again (`now`, in the waits' own ms); or, while the server asks for a pause, that it does,
 * and when the page goes on.
 */
export function fetchWords(list, now) {
  if (!list.length) return "";
  const told = list.filter((wait) => wait.told), going = told.filter((wait) => wait.state !== "held");
  if (told.length) return pauseWords(going.length ? going : told, now);
  const first = list[0], several = list.length > 1, next = nextOf(list, now);
  const what = several ? `${list.length} files of the package could not be fetched (the first, ${first.path}: ${first.reason})` : `${first.what ?? "A file of the package"} could not be fetched (${first.path}: ${first.reason})`;
  const tried = `tried ${first.tries} ${first.tries === 1 ? "time" : "times"}`;
  const state = next === 0
    ? `${several ? "one is " : ""}being tried again now`
    : next !== null
      ? `${several ? "the next is " : ""}tried again in ${lengthOf(next)}`
      : `${several ? "they wait" : "it waits"} to be tried again: press “Try again”, or ${several ? "they are" : "it is"} tried again when the browser is online again`;
  return `${what}: ${tried}; ${state}. Nothing is refused for ${several ? "them while they are" : "it while it is"} waited for.`;
}

/** The same while the files wait on the server's word. */
function pauseWords(list, now) {
  const first = list[0], several = list.length > 1, next = nextOf(list, now), crowded = list.some((wait) => wait.status === 429);
  const asks = crowded ? "The server has had many requests and asks for a pause" : `The server asks for a pause${first.status ? ` (it answered ${first.status})` : ""}`;
  const goes = next === 0
    ? ": the page is asking again now"
    : next !== null
      ? `: the page goes on by itself in ${lengthOf(next)}`
      : ` of ${lengthOf(Math.max(...list.map((wait) => wait.asks)))}, and by itself the page waits ${lengthOf(LONGEST)} at most: press “Try again” to ask now`;
  return `${asks}${goes}. ${several ? `${list.length} files of the package wait` : `${first.what ?? "A file of the package"} waits (${first.path})`}. Nothing is refused for ${several ? "them while they are" : "it while it is"} waited for.`;
}

/**
 * The card's line of the waits (spatial_card.js, `own`): made with the card, and written again in place as the waits
 * change and as a pause counts down, never by making the card again; `shown` (the lens's `onChrome`) is called only
 * where a line must stand where none stood, or none where one stood.
 */
export class FetchLine {
  constructor(waits, { shown = () => {} } = {}) {
    this.waits = waits ?? null;
    this.shown = shown;
    this.element = null;
    this.words = null;
    this.ticker = null;
    this.standing = false; // whether the card made last holds a line
    this.unlisten =
      this.waits?.listen(({ list }) => {
        if (list && Boolean(this.waits.size) !== this.standing) this.shown();
        else this.write();
      }) ?? null;
  }

  /** The line for the card being made, or null while nothing waits. */
  line() {
    this.standing = Boolean(this.waits?.size);
    if (!this.standing) {
      this.element = null;
      this.stop();
      return null;
    }
    this.words = h("span", { class: "sp-fetch-words" });
    this.element = h("p", { class: "sp-fetch", role: "status" }, this.words, h("button", { type: "button", class: "sp-fetch-again", onclick: () => this.waits.retry() }, "Try again"));
    this.write();
    return this.element;
  }

  /** The line's words written again in place, where they changed; a pause counted down each second while one runs. */
  write() {
    const element = this.element;
    if (!element || !this.waits) return;
    const list = this.waits.list(), words = fetchWords(list, this.waits.now());
    if (this.words.textContent !== words) this.words.textContent = words;
    const state = list.some((wait) => wait.state === "trying") ? "trying" : list.some((wait) => wait.state === "paused") ? "paused" : list.length ? "held" : "none";
    if (element.dataset.state !== state) element.dataset.state = state;
    if (state === "paused" && !this.ticker) this.ticker = setInterval(() => (this.element?.isConnected ? this.write() : this.stop()), 1000);
    else if (state !== "paused") this.stop();
  }

  stop() {
    if (this.ticker) clearInterval(this.ticker);
    this.ticker = null;
  }

  dispose() {
    this.unlisten?.();
    this.stop();
    this.element = null;
  }
}

export const FETCH_STYLES = `
.sp-fetch{margin:0;display:flex;flex-wrap:wrap;gap:5px 8px;align-items:baseline;font-size:12px;line-height:1.4;color:var(--fg);border-left:2px dashed var(--accent);padding-left:7px;overflow-wrap:anywhere}
.sp-fetch-words{flex:1 1 14em;min-width:0}
.sp-fetch-again{border:1px solid var(--line);border-radius:6px;background:var(--bg-raised);color:var(--fg);padding:4px 9px;font:inherit;cursor:pointer}
.sp-fetch-again:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
`;
