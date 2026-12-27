// The register of what the visitor waits for and its bar (src/core/waits.js), on a made-up clock.
//
//   node --test tests/waits.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { Waits, WaitBar, SHOWN, guess } from "../src/core/waits.js";

/** A clock with timers and frames of its own: `go(ms)` lets the time pass. */
function clock() {
  let time = 0, next = 1;
  const due = new Map();
  const later = (callback, ms) => (due.set(next, { at: time + ms, callback }), next++);
  return {
    now: () => time, later, stop: (id) => void due.delete(id),
    go(ms) {
      for (const until = time + ms; ; ) {
        const [id, one] = [...due].sort((a, b) => a[1].at - b[1].at)[0] ?? [];
        if (!one || one.at > until) return void (time = until);
        due.delete(id);
        time = one.at;
        one.callback();
      }
    },
  };
}
const element = () => ({ hidden: true, told: {}, setAttribute(name, value) { this.told[name] = value; }, firstElementChild: { style: {} } });
const wide = (bar) => Number(/scaleX\(([\d.]+)\)/.exec(bar.firstElementChild.style.transform)?.[1] ?? 0);
const set = () => {
  const time = clock(), register = new Waits(time), bar = element();
  return { time, register, bar, shown: new WaitBar(bar, { register, ...time }) };
};

test("a short wait shows nothing; a longer one a bar that only grows, is full at the end and then goes", () => {
  const { time, register, bar } = set();
  const short = register.begin("a small file");
  time.go(SHOWN.after - 20);
  short.end();
  time.go(1000);
  assert.equal(bar.hidden, true);

  const [one, two] = [register.begin("the heart's shape"), register.begin("a machine's shape")];
  time.go(SHOWN.after + 20);
  assert.equal(bar.hidden, false);
  assert.equal(bar.told["aria-valuetext"], "the heart's shape");
  let before = wide(bar);
  one.at(0.6);
  for (let k = 0; k < 20; k++) {
    if (k === 5) two.end();
    if (k === 9) register.begin("another").end(); // one more begun and over within the wait
    time.go(100);
    assert.ok(wide(bar) >= before && wide(bar) < 1, `${wide(bar)} after ${before}`);
    before = wide(bar);
  }
  one.end();
  assert.equal(wide(bar), 1);
  const again = register.begin("one more, while the bar is going");
  time.go(200);
  assert.ok(!bar.hidden && wide(bar) < 1, "the bar begins again");
  again.end();
  time.go(SHOWN.least + 20);
  assert.equal(bar.hidden, true);
});

test("what is fetched ahead is no wait until it is wanted, and a failure ends a wait as well", async () => {
  const { time, register, bar } = set();
  const job = register.begin("the body's finer shape", { ahead: true });
  time.go(3000);
  assert.deepEqual([bar.hidden, register.waiting, register.share], [true, false, 1]);
  job.wanted();
  time.go(SHOWN.after + 20);
  assert.equal(bar.hidden, false);
  assert.ok(register.share < guess(SHOWN.after + 40), "it is counted from when it was wanted");
  job.end();
  job.end(); // twice is once
  time.go(1000);
  assert.deepEqual([bar.hidden, register.names], [true, []]);
  await assert.rejects(register.on(Promise.reject(new Error("not there")), "a file that is not there"));
  assert.equal(register.waiting, false);
});
