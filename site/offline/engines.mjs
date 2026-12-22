// The same few moves in two browsers, for check.mjs: Chromium through Playwright, and WebKitGTK, which runs the engine
// Safari is built on, through its own driver. Neither is an iPhone.

import { spawn } from "node:child_process";
import { existsSync } from "node:fs";

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
/** Runs in the page: `fn` with its arguments, whatever it returns or throws brought back. */
const inPage = (fn, args) => `return (${fn})(...${JSON.stringify(args)})`;

export async function chrome() {
  const { chromium } = await import("playwright");
  const browser = await chromium.launch(process.env.CHROMIUM ? { executablePath: process.env.CHROMIUM } : {});
  return {
    name: "Chromium",
    /** A phone that has never been here. */
    async phone() {
      const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
      const tab = async () => {
        const page = await context.newPage();
        page.setDefaultTimeout(15_000);
        return {
          open: (url) => page.goto(url, { waitUntil: "load" }).then(() => {}),
          run: (fn, ...args) => page.evaluate(`(async()=>{${inPage(fn, args)}})()`),
          close: () => page.close(),
        };
      };
      return { tab, close: () => context.close() };
    },
    close: () => browser.close(),
  };
}

/** Needs: apt-get install webkit2gtk-driver xvfb dbus-x11. Null when it isn't installed. */
export async function webkit(port = 4640) {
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
    name: "WebKit",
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
          open: here((url) => ask("POST", `${s}/url`, { url })),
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
