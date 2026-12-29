// One headless Chrome with one page, driven through the DevTools protocol: the one way the check tools, the measuring tools
// and the makers of pictures start their browser, so that what one of them sees is the page the others see. Where a tool
// needs its page otherwise it says so here, by an option, and starts no browser of its own (tests/quality.test.mjs).
//
//   const release = await acquireBrowser();                       // a place of tools/lib/browser_lock.mjs: its profile
//   const browser = await launchPage({ profile: release.profile, width, height, emulate: { mobile: true }, onMessage });
//   await browser.page("Page.navigate", { url });
//   const value = await browser.evaluate("1 + 1");
//   await browser.end();                                          // gone, so that its profile folder can be removed
//   release();
//
// Chrome is what CHROME names (google-chrome unless set), asked for the software renderer as every check asks for it;
// tools/chrome_gpu.sh, named by CHROME, puts it on the graphics card where it may. `onMessage` is given every message
// of the protocol, the page's events among them, before any answer is handed back.

import { spawn } from "node:child_process";

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Start Chrome, open one page and attach to it. Chrome is stopped again if any of that fails.
 *
 * `within`: how long Chrome may take to say its address, in ms. `hideScrollbars`: none is drawn, so that a picture has none.
 * `webgl: false`: a browser that offers a page no 3D. `emulate`: the page's conditions, set before its first address: a page
 * of the window's size at `scale` pixels to one, a phone's page (`mobile`), a finger instead of a mouse (`touch`), the
 * theme (`theme`, light or dark) and less motion (`lessMotion`) a visitor's machine asks for. Left out, the page has what
 * room the window leaves it, and none of the others. `patience`: how long Chrome, asked to go, may take before it is made to
 * go, in ms; with `force: false` it is waited for that long and never made to. A start that fails ends in the same way.
 */
export async function launchPage({ profile, width, height, chrome = process.env.CHROME || "google-chrome", within = 20000, hideScrollbars = false, webgl = true, emulate = null, patience = 4000, force = true, onMessage = () => {} }) {
  const child = spawn(chrome, [
    "--headless=new", "--no-sandbox", "--mute-audio", ...(hideScrollbars ? ["--hide-scrollbars"] : []),
    "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", ...(webgl ? [] : ["--disable-webgl", "--disable-3d-apis"]),
    "--remote-debugging-port=0", `--window-size=${width},${height}`, `--user-data-dir=${profile}`, "--disable-breakpad", "--no-first-run", "about:blank",
  ], { stdio: ["ignore", "ignore", "pipe"] });
  const gone = new Promise((resolve) => child.once("close", resolve));
  let socket = null;
  /** Stop Chrome without waiting for it. */
  const close = () => {
    socket?.close();
    child.kill();
  };
  /** Stop Chrome and wait until it is gone. */
  const end = async () => {
    close();
    await Promise.race([gone, sleep(patience)]);
    if (!force) return;
    if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL");
    await Promise.race([gone, sleep(2000)]);
  };
  try {
    const endpoint = await new Promise((resolve, reject) => {
      let text = "";
      const timer = setTimeout(() => reject(new Error("Chrome did not report a DevTools address")), within);
      child.stderr.on("data", (chunk) => {
        text += chunk;
        const match = text.match(/DevTools listening on (ws:\/\/\S+)/);
        if (match) (clearTimeout(timer), resolve(match[1]));
      });
    });
    socket = new WebSocket(endpoint);
    await new Promise((resolve, reject) => {
      socket.onopen = resolve;
      socket.onerror = reject;
    });
    let nextId = 1;
    const waiting = new Map();
    socket.onmessage = (event) => {
      const message = JSON.parse(event.data);
      onMessage(message);
      const entry = waiting.get(message.id);
      if (!entry) return;
      waiting.delete(message.id);
      if (message.error) entry.reject(new Error(message.error.message));
      else entry.resolve(message.result);
    };
    /** Say something to Chrome and wait for no answer: the call's number, by which `onMessage` knows the answer. */
    const tell = (method, params = {}, sessionId) => {
      const id = nextId++;
      socket.send(JSON.stringify({ id, method, params, sessionId }));
      return id;
    };
    const send = (method, params, sessionId) => new Promise((resolve, reject) => waiting.set(tell(method, params, sessionId), { resolve, reject }));
    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
    const page = (method, params) => send(method, params, sessionId);
    /** An expression's value in the page, awaited where it is a promise; a script error in it is thrown here. */
    const evaluate = async (expression) => {
      const reply = await page("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
      if (reply.exceptionDetails) throw new Error(reply.exceptionDetails.exception?.description || reply.exceptionDetails.text);
      return reply.result.value;
    };
    if (emulate) {
      const { scale = 1, mobile = false, touch = false, theme = null, lessMotion = false } = emulate;
      await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile });
      if (touch) await page("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 1 });
      const features = [];
      if (theme) features.push({ name: "prefers-color-scheme", value: theme });
      if (lessMotion) features.push({ name: "prefers-reduced-motion", value: "reduce" });
      if (features.length) await page("Emulation.setEmulatedMedia", { features });
    }
    return { sessionId, send, tell, page, evaluate, close, end };
  } catch (error) {
    await end();
    throw error;
  }
}
