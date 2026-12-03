// One headless Chrome with one page, driven through the DevTools protocol: the launcher that the spatial replay's
// browser check (tools/check_spatial.mjs) and its measuring tool (tools/measure_spatial.mjs) share, so that what is
// measured is the page the check opens, in the browser it opens it in.
//
//   const release = await acquireBrowser();                       // a place of tools/lib/browser_lock.mjs: its profile
//   const browser = await launchPage({ profile: release.profile, width, height, onMessage });
//   await browser.page("Page.navigate", { url });
//   const value = await browser.evaluate("1 + 1");
//   browser.close();
//
// Chrome is what CHROME names (google-chrome unless set), asked for the software renderer as every check asks for it;
// tools/chrome_gpu.sh, named by CHROME, puts it on the graphics card where it may. `onMessage` is given every message
// of the protocol, the page's events among them, before any answer is handed back.

import { spawn } from "node:child_process";

/** Start Chrome, open one page and attach to it. Chrome is stopped again if any of that fails. */
export async function launchPage({ profile, width, height, chrome = process.env.CHROME || "google-chrome", onMessage = () => {} }) {
  const child = spawn(chrome, ["--headless=new", "--no-sandbox", "--mute-audio", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--remote-debugging-port=0", `--window-size=${width},${height}`, `--user-data-dir=${profile}`, "--disable-breakpad", "--no-first-run", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  let socket = null;
  try {
    const endpoint = await new Promise((resolve, reject) => {
      let text = "";
      const timer = setTimeout(() => reject(new Error("Chrome did not report a DevTools address")), 20000);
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
    const send = (method, params = {}, sessionId) =>
      new Promise((resolve, reject) => {
        const id = nextId++;
        waiting.set(id, { resolve, reject });
        socket.send(JSON.stringify({ id, method, params, sessionId }));
      });
    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
    const page = (method, params) => send(method, params, sessionId);
    /** An expression's value in the page, awaited where it is a promise; a script error in it is thrown here. */
    const evaluate = async (expression) => {
      const reply = await page("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
      if (reply.exceptionDetails) throw new Error(reply.exceptionDetails.exception?.description || reply.exceptionDetails.text);
      return reply.result.value;
    };
    const close = () => {
      socket.close();
      child.kill();
    };
    return { child, send, page, evaluate, close };
  } catch (error) {
    socket?.close();
    child.kill();
    throw error;
  }
}
