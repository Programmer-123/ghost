// The same few moves in two browsers, for check.mjs: Chromium, and WebKitGTK, which runs the engine Safari is built on.
// Neither is an iPhone. Each is driven through its own front door and not through Playwright, which stops every new worker
// to look at it: when a worker took over while a page was opening, that hung the page 13 times in 36, and never without it.

import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
/** Runs in the page: `fn` with its arguments, whatever it returns or throws brought back. */
const inPage = (fn, args) => `return (${fn})(...${JSON.stringify(args)})`;

export async function chrome(port) {
  const app = process.env.CHROMIUM ?? (await import("playwright")).chromium.executablePath();
  const home = await mkdtemp(path.join(tmpdir(), "regroove-chromium-"));
  const browser = spawn(app, ["--headless=new", "--no-sandbox", "--no-first-run", "--disable-background-networking", "--disable-component-update", "--window-size=390,844", `--user-data-dir=${home}`, `--remote-debugging-port=${port}`, "about:blank"], { stdio: "ignore" });
  const stop = () => browser.kill();
  process.on("exit", stop);
  let at;
  for (let i = 0; !at; i++) {
    at = await fetch(`http://127.0.0.1:${port}/json/version`).then((r) => r.json(), () => null);
    if (i > 80) throw new Error(`${app} didn't start`);
    if (!at) await wait(100);
  }
  const line = new WebSocket(at.webSocketDebuggerUrl);
  await new Promise((up) => (line.onopen = up));
  let n = 0;
  const asked = new Map(), loaded = new Map();
  line.onmessage = ({ data }) => {
    const { id, error, result, method, sessionId } = JSON.parse(data);
    if (method === "Page.loadEventFired") loaded.get(sessionId)?.();
    if (!asked.has(id)) return;
    const [done, failed] = asked.get(id);
    asked.delete(id);
    if (error) failed(new Error(error.message));
    else done(result);
  };
  const ask = (method, params = {}, sessionId) => new Promise((done, failed) => {
    asked.set(++n, [done, failed]);
    line.send(JSON.stringify({ id: n, method, params, sessionId }));
  });
  return {
    /** A phone that has never been here. Its tabs open a page afresh each time, even one they are already on. */
    async phone() {
      const { browserContextId } = await ask("Target.createBrowserContext");
      const tab = async () => {
        const { targetId } = await ask("Target.createTarget", { url: "about:blank", browserContextId });
        const { sessionId } = await ask("Target.attachToTarget", { targetId, flatten: true });
        await ask("Page.enable", {}, sessionId);
        return {
          async open(url) {
            const load = async (method, params) => {
              const there = new Promise((done) => loaded.set(sessionId, done));
              const { errorText, loaderId } = await ask(method, params, sessionId);
              if (errorText) throw new Error(`${errorText} at ${url}`);
              if (method === "Page.navigate" && !loaderId) return load("Page.reload"); // only the part after the # was new
              if ((await Promise.race([there, wait(15_000).then(() => "late")])) === "late") throw new Error(`${url} was still loading after 15 s`);
            };
            await load("Page.navigate", { url });
          },
          async run(fn, ...args) {
            const { result, exceptionDetails: threw } = await ask("Runtime.evaluate", { expression: `(async()=>{${inPage(fn, args)}})()`, awaitPromise: true, returnByValue: true }, sessionId);
            if (threw) throw new Error(threw.exception?.description ?? threw.text);
            return result.value;
          },
          close: () => ask("Target.closeTarget", { targetId }),
          /** What Chromium has against putting this page on a Home Screen. */
          async against() {
            const { errors } = await ask("Page.getAppManifest", {}, sessionId);
            const { installabilityErrors } = await ask("Page.getInstallabilityErrors", {}, sessionId);
            return [...errors.map((e) => e.message), ...installabilityErrors.map((e) => e.errorId).filter((e) => e !== "in-incognito")]; // each phone here is a private window
          },
        };
      };
      return { tab, close: () => ask("Target.disposeBrowserContext", { browserContextId }) };
    },
    async close() {
      const gone = new Promise((done) => browser.on("exit", done));
      stop();
      await gone;
      await rm(home, { recursive: true, force: true, maxRetries: 5 }).catch(() => {});
    },
  };
}

/** Needs: apt-get install webkit2gtk-driver xvfb dbus-x11. Null when it isn't installed. */
export async function webkit(port) {
  const app = ["/usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/MiniBrowser", "/usr/lib/x86_64-linux-gnu/webkitgtk-6.0/MiniBrowser"].find((f) => existsSync(f));
  if (!app || !existsSync("/usr/bin/WebKitWebDriver")) return null;
  const driver = spawn("xvfb-run", ["-a", "-s", "-screen 0 500x1000x24", "dbus-run-session", "--", "WebKitWebDriver", `--port=${port}`], { stdio: "ignore", detached: true, env: { ...process.env, WEBKIT_DISABLE_COMPOSITING_MODE: "1", no_proxy: "127.0.0.1,localhost" } });
  const stop = () => {
    try {
      process.kill(-driver.pid);
    } catch {
      // gone already
    }
  };
  process.on("exit", stop);
  const ask = async (method, at, body) => {
    const res = await fetch(`http://127.0.0.1:${port}${at}`, { method, body: body && JSON.stringify(body) });
    const { value } = await res.json();
    if (!res.ok) throw new Error(`${value.error}: ${value.message}`.slice(0, 400));
    return value;
  };
  for (let i = 0; ; i++) {
    if (await ask("GET", "/status").catch(() => null)) break;
    if (i > 60) throw new Error("WebKitWebDriver didn't start");
    await wait(250);
  }
  return {
    async phone() {
      const begin = () => ask("POST", "/session", { capabilities: { alwaysMatch: { pageLoadStrategy: "normal", "webkitgtk:browserOptions": { binary: app, args: ["--automation"] } } } });
      const { sessionId } = await begin().catch(() => wait(1500).then(begin)); // the last one can take a moment to go
      const s = `/session/${sessionId}`;
      await ask("POST", `${s}/timeouts`, { script: 20_000, pageLoad: 20_000 });
      let empty = await ask("GET", `${s}/window`); // the one in front, with nothing in it yet
      const tab = async () => {
        const handle = empty ?? (await ask("POST", `${s}/window/new`, { type: "tab" })).handle;
        empty = null;
        const here = (what) => async (...a) => {
          await ask("POST", `${s}/window`, { handle });
          return what(...a);
        };
        return {
          open: here(async (url) => {
            const page = (u) => u.split("#")[0];
            const same = page(await ask("GET", `${s}/url`)) === page(url); // then only the part after the # is new
            await ask("POST", `${s}/url`, { url });
            if (same) await ask("POST", `${s}/refresh`, {});
          }),
          run: here(async (fn, ...args) => {
            const got = await ask("POST", `${s}/execute/async`, { script: `const done=arguments[0];(async()=>{${inPage(fn, args)}})().then((v)=>done({v}),(e)=>done({e:String(e)}))`, args: [] });
            if (got.e) throw new Error(got.e);
            return got.v;
          }),
          close: here(async () => {
            // Closing the last one ends the browser, and this is only somebody putting their phone away.
            if ((await ask("GET", `${s}/window/handles`)).length === 1) empty = (await ask("POST", `${s}/window/new`, { type: "tab" })).handle;
            await ask("POST", `${s}/window`, { handle });
            const [next] = await ask("DELETE", `${s}/window`);
            await ask("POST", `${s}/window`, { handle: next }); // or the next command is sent to the closed one
          }),
        };
      };
      return { tab, close: () => ask("DELETE", s) };
    },
    close: async () => stop(),
  };
}
