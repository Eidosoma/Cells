// A fetch that did not arrive is not a check that failed (VIEWER_AND_PACKAGER.md, section 18, "A fetch that did not
// arrive"). The page's fetch of a play package's files over HTTP (src/ui/viewer.js, `pagePackage`, handed to the
// reader's `httpResolver` as its `fetch`), and the card's line that says what it waits for.
//
// A file the server says is not there (404, 410), a redirect (refused: a package's files are where its documents say
// they are), a file over the reader's cap and wrong bytes (the reader's length and digest) refuse the run, as the contract
// says: each is handed on to the resolver at once, as before. A fetch that did not arrive (the network, the server, a
// visitor gone offline) is neither: `fetch` rejecting with a TypeError, a body that stops part way, or a server answering
// 5xx, 408 or 429. Such a fetch is tried again by itself after each of PAUSES, and past them it waits, never handed to the
// resolver as a failure: until "Try again" is pressed on the card (every waiting fetch tried at once), or the browser says
// it is online again. An abort (a seek the playhead left, the view let go) ends a wait at once with the abort, as `fetch`
// does.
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
   * fetch that did not arrive.
   */
  static plant = null;

  constructor({ base = "", fetch = null, pauses = PAUSES, online = null, timers = null, now = null } = {}) {
    this.root = String(base).replace(/\/+$/, "");
    this.inner = fetch ?? ((...args) => globalThis.fetch(...args));
    this.pauses = pauses;
    this.online = online;
    this.timers = timers ?? { set: (fn, ms) => setTimeout(fn, ms), clear: (id) => clearTimeout(id) };
    this.now = now ?? (() => Date.now());
    this.waits = new Set(); // each fetch waited for: { path, tries, reason, state: "paused" | "trying" | "held", due, since }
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

  /** Whether a data file of a run's (its store's index names it) waits for the visitor. */
  holds(run) {
    const store = run?.store, names = store?.index?.resources;
    if (!names) return false;
    const base = store.base ? `${store.base}/` : "";
    for (const wait of this.waits) if (wait.state === "held" && wait.path.startsWith(base) && Object.hasOwn(names, wait.path.slice(base.length))) return true;
    return false;
  }

  /** Every waiting fetch tried again now: the card's "Try again", and the browser online again. */
  retry() {
    for (const wait of [...this.waits]) wait.go?.();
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
    const wait = { path: one.path, what: one.what, tries: 0, reason: null, reasons: [], state: "trying", due: null, since: this.now(), go: null, stop: null, cut: null };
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
      let response = null, reason = null;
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
        response.body?.cancel?.().catch(() => {});
      }
      await this.failed(reason);
    }
  }

  /** It did not arrive: said, and waited for (a pause, or the visitor), then tried again. Rejects with an abort. */
  failed(reason) {
    const waits = this.waits;
    const wait = (this.wait ??= waits.begin(this));
    wait.tries += 1;
    wait.reason = reason;
    wait.reasons.push(reason);
    if (wait.reasons.length > 8) wait.reasons.shift();
    if (wait.cut) return Promise.reject(wait.cut);
    const delay = waits.pauses[wait.tries - 1];
    return new Promise((resolve, reject) => {
      const signal = this.signal;
      const settle = () => {
        if (wait.timer != null) waits.timers.clear(wait.timer);
        wait.timer = null;
        wait.due = null;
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
      if (delay === undefined) wait.state = "held";
      else {
        wait.state = "paused";
        wait.due = waits.now() + delay;
        wait.timer = waits.timers.set(() => wait.go?.(), delay);
      }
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

/**
 * The card's words for the waits now, oldest first: which file, what the browser or the server said, how many times it
 * was tried, and when it is tried again (`now`, in the waits' own ms).
 */
export function fetchWords(list, now) {
  if (!list.length) return "";
  const first = list[0], several = list.length > 1;
  const what = several ? `${list.length} files of the package could not be fetched (the first, ${first.path}: ${first.reason})` : `${first.what ?? "A file of the package"} could not be fetched (${first.path}: ${first.reason})`;
  const tried = `tried ${first.tries} ${first.tries === 1 ? "time" : "times"}`;
  const paused = list.filter((wait) => wait.state === "paused").map((wait) => wait.due);
  const state = list.some((wait) => wait.state === "trying")
    ? `${several ? "one is " : ""}being tried again now`
    : paused.length
      ? `${several ? "the next is " : ""}tried again in ${Math.max(1, Math.ceil((Math.min(...paused) - now) / 1000))} s`
      : `${several ? "they wait" : "it waits"} to be tried again: press “Try again”, or ${several ? "they are" : "it is"} tried again when the browser is online again`;
  return `${what}: ${tried}; ${state}. Nothing is refused for ${several ? "them while they are" : "it while it is"} waited for.`;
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
