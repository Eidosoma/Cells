// What the visitor waits for: files on their way and pictures being made, told to one register by whoever fetches or makes them, and
// shown as one thin bar at the page's top right (`WaitBar`), so that a wait is seen to be one.
//
//   const job = waits.begin("the heart's shape");   job.at(0.4);   job.end();
//   await waits.on(loadShape(path), "a machine's shape");
//
// A thing fetched before anybody asks for it (`ahead`) is no wait: the bar says nothing of it, until the visitor comes to where it is
// needed (`job.wanted()`). No three.js and no page in the register, so that it can be tested alone.

/** The bar comes only where a wait is long enough to be noticed, and then stands long enough to be read; how often it is brought up to date (a page that is busy gives no frames to go by). In milliseconds. */
export const SHOWN = { after: 250, least: 350, every: 100 };
/** How far a job that cannot say how far it is has come: quickly at first, ever slower, never there. */
export const guess = (milliseconds) => 0.9 * (1 - Math.exp(-milliseconds / 1400));

export class Waits {
  constructor({ now = () => performance.now() } = {}) {
    Object.assign(this, { now, jobs: new Set(), over: 0, listeners: new Set() });
  }

  /** A thing is on its way: `ahead` where nobody waits for it yet. Whoever begins a job ends it, also where it fails. */
  begin(name, { ahead = false } = {}) {
    const job = {
      name, ahead, share: null, since: this.now(),
      at: (share) => ((job.share = Math.min(1, Math.max(job.share ?? 0, share))), this.changed()),
      wanted: () => job.ahead && this.jobs.has(job) && (Object.assign(job, { ahead: false, since: this.now() }), this.changed()),
      end: () => {
        if (!this.jobs.delete(job)) return;
        if (!job.ahead) this.over += 1;
        if (!this.waiting) this.over = 0;
        this.changed();
      },
    };
    this.jobs.add(job);
    this.changed();
    return job;
  }

  /** The same for a promise: given back as it is, whatever becomes of it. */
  on(promise, name, how) {
    const job = this.begin(name, how);
    promise.then(job.end, job.end);
    return promise;
  }

  /** What is waited for now, in words. */
  get names() {
    return [...this.jobs].filter((job) => !job.ahead).map((job) => job.name);
  }

  get waiting() {
    return this.names.length > 0;
  }

  /** How far all that is waited for has come, 0 to 1: what is over since the wait began counts as there. */
  get share() {
    const list = [...this.jobs].filter((job) => !job.ahead);
    if (!list.length) return 1;
    return (this.over + list.reduce((sum, job) => sum + (job.share ?? guess(this.now() - job.since)), 0)) / (this.over + list.length);
  }

  /** Calls back whenever something begins, gets on or ends. Returns how to stop it. */
  onChange(callback) {
    this.listeners.add(callback);
    return () => this.listeners.delete(callback);
  }

  changed() {
    for (const callback of this.listeners) callback(this);
  }
}

/** The page's own register. */
export const waits = new Waits();

/** The bar: an element whose one child is as wide as the share that is there. It never goes back while it stands. */
export class WaitBar {
  constructor(element, { register = waits, later = (callback, ms) => setTimeout(callback, ms), stop = (id) => clearTimeout(id) } = {}) {
    Object.assign(this, { element, register, later, stop, shown: false, share: 0, timer: null, leaving: null });
    this.off = register.onChange(() => this.follow());
    this.follow();
  }

  follow() {
    const { register, timer } = this;
    if (register.waiting) {
      if (this.leaving) {
        this.leaving = this.stop(this.leaving) ?? null; // another wait while the bar was going: it begins again
        this.show();
      }
      if (!this.shown && timer === null) this.timer = this.later(() => ((this.timer = null), register.waiting && this.show()), SHOWN.after);
      return;
    }
    if (timer !== null) this.timer = this.stop(timer) ?? null;
    if (this.shown && !this.leaving) this.leaving = this.later(() => this.hide(), Math.max(0, SHOWN.least - (register.now() - this.came)));
    if (this.shown) this.fill(1);
  }

  show() {
    if (this.growing) this.stop(this.growing);
    Object.assign(this, { shown: true, share: 0, came: this.register.now() });
    this.element.hidden = false;
    this.element.setAttribute("aria-valuetext", this.register.names[0] ?? "");
    this.grow();
  }

  grow() {
    if (!this.shown || !this.register.waiting) return;
    this.fill(this.register.share);
    this.growing = this.later(() => this.grow(), SHOWN.every);
  }

  fill(share) {
    if (share <= this.share && this.share) return;
    this.share = share;
    this.element.setAttribute("aria-valuenow", String(Math.round(share * 100)));
    this.element.firstElementChild.style.transform = `scaleX(${share.toFixed(3)})`;
  }

  hide() {
    this.leaving = null;
    if (this.register.waiting) return;
    this.shown = false;
    this.element.hidden = true;
  }

  dispose() {
    this.off();
    for (const id of [this.timer, this.leaving, this.growing]) if (id) this.stop(id);
    this.shown = false;
  }
}
