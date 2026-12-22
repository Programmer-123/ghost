// Plays the site with no signal, a weak one, and new releases arriving, in Chromium and in WebKitGTK (Safari's engine):
//
//   node site/offline/check.mjs                       # builds the site first; both browsers side by side
//   node site/offline/check.mjs --built               # the site already in out/coach
//   CHROMIUM=/path/to/chromium node site/offline/check.mjs --only chromium
//   CHECK="slow line" node site/offline/check.mjs      # only the checks with those words in their name
//
// Releases A, B and C are the same site with a different mark in them, and OFF is what the switch builds. A real iPhone
// still has to be tried by hand: site/offline/README.md says which parts.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { cp, mkdtemp, readFile, readdir, rename, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { chrome, webkit } from "./engines.mjs";
import { offline } from "./make.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const only = process.argv.includes("--only") ? process.argv[process.argv.indexOf("--only") + 1] : null;
if (!process.argv.includes("--built")) assert.equal(spawnSync(process.execPath, [path.join(ROOT, "site/build.mjs")], { stdio: "inherit" }).status, 0);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- the releases -----------------------------------------------------------------------------------------------------

const TMP = await mkdtemp(path.join(tmpdir(), "regroove-"));
/** The site with a mark in its title and in its scripts, whose names change as a real change's would. */
async function release(mark, on = true) {
  const dir = path.join(TMP, mark);
  await cp(path.join(ROOT, "out/coach"), dir, { recursive: true, filter: (f) => !f.includes("/tracker/") });
  const names = (await readdir(dir)).filter((f) => /^(coach|part)-\w+\.js$/.test(f));
  const renamed = (text) => names.reduce((t, f) => t.replaceAll(f, f.replace(/\.js$/, `${mark}.js`)), text);
  for (const f of names) {
    await writeFile(path.join(dir, f), `${renamed(await readFile(path.join(dir, f), "utf8"))}\n;globalThis.MARK=${JSON.stringify(mark)};`);
    await rename(path.join(dir, f), path.join(dir, f.replace(/\.js$/, `${mark}.js`)));
  }
  for (const f of (await readdir(dir, { recursive: true })).filter((f) => path.basename(f) === "index.html")) {
    const at = path.join(dir, f);
    await writeFile(at, renamed(await readFile(at, "utf8")).replace("<title>", `<title>${mark} `));
  }
  return { dir, id: await offline(dir, { on, say: () => {} }) };
}
const [A, B, C, OFF] = await Promise.all(["A", "B", "C"].map((m) => release(m)).concat(release("OFF", false)));

// ---- a site whose signal can be lost ----------------------------------------------------------------------------------

const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2", ".ico": "image/x-icon", ".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json", ".webmanifest": "application/manifest+json", ".wasm": "application/wasm" };
/** The headers the build wrote for the host, so a policy that stops the worker is found here and not on a phone. */
async function headersFor(dir, at) {
  const out = {};
  let on = false;
  for (const line of (await readFile(path.join(dir, "_headers"), "utf8")).split("\n")) {
    if (/^\//.test(line)) on = new RegExp(`^${line.trim().replace(/[.+?^${}()|[\]\\]/g, "\\$&").replaceAll("*", ".*")}$`).test(at);
    else if (on && /^\s+\S+:/.test(line)) out[line.slice(0, line.indexOf(":")).trim().toLowerCase()] = line.slice(line.indexOf(":") + 1).trim();
  }
  delete out["strict-transport-security"];
  return out;
}
/** A tracker file as Wi-Fi sends it, a piece at a time: 46 MB in about four seconds. It stops dead when the signal goes. */
async function trickle(file, res, up) {
  const body = await readFile(file).catch(() => null);
  if (!body) return res.writeHead(404).end();
  res.writeHead(200, { "content-type": TYPES[path.extname(file)] ?? "application/octet-stream" });
  for (let i = 0; i < body.length; i += 200_000) {
    if (!up()) return res.destroy();
    res.write(body.subarray(i, i + 200_000));
    await wait(40);
  }
  res.end();
}
async function site(port) {
  const s = { from: A, signal: "up", asked: [], broken: null, dir: path.join(TMP, String(port)) }; // dir: room for a check's own releases
  const server = createServer(async (req, res) => {
    const at = new URL(req.url, "http://x").pathname;
    s.asked.push(at);
    if (at === "/blank") return res.writeHead(200, { "content-type": "text/html" }).end("<!DOCTYPE html><title>blank</title>");
    if (at.startsWith("/api/")) return res.writeHead(200, { "content-type": "application/json" }).end(`{"asked":${s.asked.filter((a) => a === at).length}}`);
    const { dir } = s.from;
    // "pages" lets the pages through and nothing else: a signal that dies halfway.
    const page = !path.extname(at) || at === "/release.json";
    if (s.signal === "down" || (s.signal === "pages" && !page)) return req.socket.destroy();
    if (s.signal === "hang") return; // connected, and nothing ever comes
    if (s.signal === "error") return res.writeHead(503).end("busy");
    if (s.signal === "slow") await wait(page ? 200 : 4500);
    if (at.startsWith("/tracker/")) return trickle(path.join(ROOT, "out/coach", at), res, () => s.signal === "up");
    let body = await readFile(path.join(dir, at.endsWith("/") ? `${at}index.html` : at)).catch(() => null);
    if (s.broken?.test(at) && body) body = Buffer.concat([body, Buffer.from(" ")]);
    res.writeHead(body ? 200 : 404, { "content-type": TYPES[path.extname(at) || ".html"] ?? "text/plain", "cache-control": "public, max-age=0, must-revalidate", ...(await headersFor(dir, at)) }).end(body ?? "not found");
  });
  server.keepAliveTimeout = 1;
  await new Promise((up) => server.listen(port, "127.0.0.1", up));
  return Object.assign(s, { url: `http://localhost:${port}/`, close: () => (server.closeAllConnections(), server.close()) });
}

// ---- made-up players --------------------------------------------------------------------------------------------------

const planJs = (await build({ stdin: { contents: 'export { encode } from "@/app/coach/plan";', resolveDir: ROOT }, bundle: true, write: false, format: "esm", platform: "node", logLevel: "error" })).outputFiles[0].text;
const { encode } = await import(`data:text/javascript;base64,${Buffer.from(planJs).toString("base64")}`);
const NOW = Math.round(Date.now() / 60_000) * 60_000;
const maya = { id: "player01", made: NOW - 20 * 86_400_000, coach: "Coach Sam", player: "Maya", hand: "right", aim: { on: "words", shot: "Serve", target: "In the back third" }, fix: null, cue: "Reach up", drill: "", gap: 2, other: "", counts: [{ at: NOW - 19 * 86_400_000, kind: "first", hit: 12, of: 40 }] };
const PLANS = "ghost.coach.plans.v1", MINE = "ghost.coach.mine.v1";
const COUNT = "#/p/player01/count/practice";

// ---- what a check can do on a page ------------------------------------------------------------------------------------

const until = async (what, get, ms = 12_000) => {
  const end = Date.now() + ms;
  let last;
  for (;;) {
    try {
      if ((last = await get())) return last;
    } catch (e) {
      last = e; // a page being swapped can't answer
    }
    if (Date.now() > end) throw new Error(`waited ${ms / 1000} s for ${what}; last: ${last}`);
    await wait(100);
  }
};
const hasText = (t) => document.body.innerText.toLowerCase().includes(t.toLowerCase());
const press = (name) => {
  const it = [...document.querySelectorAll("button, a")].find((b) => (b.getAttribute("aria-label") ?? b.innerText).trim().toLowerCase().startsWith(name.toLowerCase()));
  if (!it) throw new Error(`no button called ${name}`);
  it.click();
};
const see = (tab, t) => until(`"${t}"`, () => tab.run(hasText, t));
const mark = (tab) => tab.run(() => globalThis.MARK ?? null);
const stored = (tab, key) => tab.run((k) => JSON.parse(localStorage.getItem(k) ?? "null"), key);
const keptNow = (tab) => tab.run(async () => {
  if (!(await caches.keys()).some((n) => n.startsWith("regroove-site"))) return [];
  const cache = await caches.open("regroove-site-1");
  const lists = await Promise.all((await cache.keys()).filter((k) => k.url.includes("/kept/release/")).map(async (k) => (await cache.match(k)).json()));
  return lists.sort((a, b) => b.at - a.at).map((r) => r.id);
});
const holds = (tab, r) => until(`release ${path.basename(r.dir)} on the phone`, async () => (await keptNow(tab))[0] === r.id);
const controlled = (tab) => until("the worker", () => tab.run(() => Boolean(navigator.serviceWorker?.controller)));
/** The phone is locked, or another app is opened, and later the page is looked at again. */
const away = (tab, minutes = 5) => tab.run((ms) => {
  const now = (window.realNow ??= performance.now.bind(performance)); // under the page's own clock, without waiting
  window.skipped = (window.skipped ?? 0) + ms;
  performance.now = () => now() + window.skipped;
  for (const v of ["hidden", "visible"]) {
    Object.defineProperty(document, "visibilityState", { value: v, configurable: true });
    document.dispatchEvent(new Event("visibilitychange"));
  }
}, minutes * 60_000);

/** A phone that has opened release A once, with one player on it, and is ready for no signal. */
async function ready(phone, s, at = "") {
  s.from = A;
  s.signal = "up";
  s.broken = null;
  const tab = await phone.tab();
  await tab.open(`${s.url}blank`);
  await tab.run((k, v) => localStorage.setItem(k, JSON.stringify(v)), PLANS, { coach: "Coach Sam", plans: [maya], open: null });
  await tab.open(s.url + at);
  await holds(tab, A);
  await controlled(tab);
  return tab;
}
const balls = async (tab, n) => {
  for (let i = 0; i < n; i++) await tab.run(press, i % 3 ? "In" : "Out");
};

// ---- the checks -------------------------------------------------------------------------------------------------------

const CHECKS = {
  async "every page opens with no signal, after one visit to one of them"(phone, s) {
    const tab = await ready(phone, s);
    await tab.close();
    s.signal = "down";
    const { pages } = JSON.parse(await readFile(path.join(A.dir, "release.json"), "utf8"));
    const again = await phone.tab();
    for (const p of pages) {
      const link = ["plan/", "count/", "result/", "join/"].includes(p);
      await again.open(`${s.url}${p}${link ? "#/players" : ""}`);
      assert.match(await again.run(() => document.title), /^A /, `/${p}`);
      await until(`/${p} to start`, () => mark(again));
      const fonts = await again.run(async () => (await document.fonts.load("16px ghost-body")).length);
      assert.ok(fonts > 0, "the font is there too");
    }
    for (const [at, text] of [["#/film", "Film it on what"], ["#/swing", "Compare two swings"]]) {
      await again.open(`${s.url}blank`).catch(() => {}); // a fresh page, so the part is fetched and not remembered
      await again.open(s.url + at);
      await see(again, text); // parts that are only fetched when they're opened
    }
  },

  async "a coach counts with no signal, reloads, finishes, and nothing is lost"(phone, s) {
    await (await ready(phone, s)).close();
    s.signal = "down";
    const tab = await phone.tab();
    await tab.open(s.url + COUNT);
    await see(tab, "Out");
    await balls(tab, 7);
    await tab.open(s.url + COUNT);
    await see(tab, "7 of 20");
    await tab.open(`${s.url}blank`).catch(() => {});
    await tab.open(s.url + COUNT);
    await see(tab, "7 of 20");
    await balls(tab, 13);
    await until("the count to be saved", async () => (await stored(tab, PLANS)).plans[0].counts.length === 2);
    s.signal = "up";
    await tab.open(s.url);
    assert.equal((await stored(tab, PLANS)).plans[0].counts[1].of, 20);
  },

  async "a player's link opened at home works on court"(phone, s) {
    s.from = A;
    s.signal = "up";
    const link = `${s.url}plan/#plan=${encode(maya)}`;
    const tab = await phone.tab();
    await tab.open(link);
    await see(tab, "Reach up");
    await holds(tab, A);
    await tab.close();
    s.signal = "down";
    const court = await phone.tab();
    await court.open(link);
    await see(court, "Reach up");
    await court.run(press, "Count 20 balls");
    await balls(court, 20);
    await see(court, "just now");
    assert.equal((await stored(court, MINE)).plans[0].counts.length, 2);
  },

  async "a signal that hangs, and a site that's down, still give a page"(phone, s) {
    await (await ready(phone, s)).close();
    for (const signal of ["hang", "error"]) {
      s.signal = signal;
      const tab = await phone.tab();
      const from = Date.now();
      await tab.open(`${s.url}#/players`);
      await see(tab, "Maya");
      assert.ok(Date.now() - from < 8000, `${signal} took ${Date.now() - from} ms`);
      await tab.close();
    }
  },

  async "a new release is there the first time the site is opened after it"(phone, s) {
    await (await ready(phone, s)).close();
    s.from = B;
    const tab = await phone.tab();
    await tab.open(`${s.url}#/players`);
    await see(tab, "Maya");
    assert.equal(await mark(tab), "B");
    assert.deepEqual(await keptNow(tab), [B.id, A.id]);
    s.signal = "down";
    await tab.open(`${s.url}blank`).catch(() => {});
    await tab.open(`${s.url}#/players`);
    await see(tab, "Maya");
    assert.equal(await mark(tab), "B");
  },

  async "a signal that dies halfway through a new release gives the whole old one, then the new one"(phone, s) {
    await (await ready(phone, s)).close();
    s.from = B;
    s.signal = "pages";
    const tab = await phone.tab();
    await tab.open(`${s.url}#/players`);
    await see(tab, "Maya");
    assert.equal(await mark(tab), "A");
    s.signal = "up";
    await tab.open(`${s.url}blank`);
    await tab.open(`${s.url}#/players`);
    await see(tab, "Maya");
    assert.equal(await mark(tab), "B");
  },

  async "a slow line shows the old page at once and changes to the new one by itself"(phone, s) {
    await (await ready(phone, s)).close();
    s.from = B;
    s.signal = "slow";
    const tab = await phone.tab();
    const from = Date.now();
    await tab.open(`${s.url}#/players`);
    await see(tab, "Maya");
    assert.ok(Date.now() - from < 5000, `it took ${Date.now() - from} ms`);
    assert.equal(await mark(tab), "A");
    await until("the new release to take over", async () => (await mark(tab)) === "B", 20_000);
    await see(tab, "Maya");
  },

  async "a phone two releases behind gets the newest, and its old tab still works"(phone, s) {
    const old = await ready(phone, s, "#/players");
    await old.run(() => dispatchEvent(new Event("pointerdown"))); // in use, so it stays as it is
    s.from = B;
    const second = await phone.tab();
    await second.open(s.url);
    await holds(second, B);
    s.from = C;
    await second.open(`${s.url}blank`);
    await second.open(`${s.url}#/players`);
    await see(second, "Maya");
    assert.equal(await mark(second), "C");
    assert.equal(await mark(old), "A");
    await old.run((id) => {
      sessionStorage.setItem("regroove.swapped", id); // so the old page has to fetch it, not the new one
      location.hash = "#/film"; // a part the site itself no longer has
    }, C.id);
    await see(old, "Film it on what");
    assert.equal(await mark(old), "A");
  },

  async "a phone that slept through two releases opens the newest"(phone, s) {
    await (await ready(phone, s)).close();
    s.from = B;
    s.from = C;
    const tab = await phone.tab();
    await tab.open(`${s.url}#/players`);
    await see(tab, "Maya");
    assert.equal(await mark(tab), "C");
    assert.deepEqual(await keptNow(tab), [C.id, A.id]);
  },

  async "a new worker taking over while a page is opening never holds it up"(phone, s) {
    const tab = await ready(phone, s, "#/players");
    for (const pause of [0, 5, 10, 20, 40, 80]) {
      const dir = path.join(s.dir, `worker-${pause}`);
      await cp(A.dir, dir, { recursive: true });
      await writeFile(path.join(dir, "sw.js"), `${await readFile(path.join(A.dir, "sw.js"), "utf8")}\n// ${pause}`);
      s.from = { dir, id: A.id };
      await tab.run(async () => void (await (await navigator.serviceWorker.getRegistration()).update()));
      await wait(pause);
      const from = Date.now();
      await tab.open(`${s.url}?${pause}#/players`);
      await see(tab, "Maya");
      assert.ok(Date.now() - from < 4000, `it took ${Date.now() - from} ms`);
    }
  },

  async "a release never interrupts a count, and takes over after it"(phone, s) {
    const tab = await ready(phone, s, COUNT);
    await see(tab, "Out");
    await balls(tab, 9);
    s.from = B;
    await away(tab);
    await holds(tab, B);
    await wait(700);
    assert.equal(await mark(tab), "A");
    await see(tab, "9 of 20");
    await balls(tab, 2);
    await away(tab);
    await wait(700);
    await see(tab, "11 of 20");
    assert.equal(await mark(tab), "A");
    await tab.run(press, "Close"); // back to the player, with the count half done
    await until("the new release", async () => (await mark(tab)) === "B");
    assert.equal((await stored(tab, PLANS)).open.marks.length, 11);
    await tab.run((h) => (location.hash = h), COUNT);
    await see(tab, "11 of 20");
  },

  async "a tab left open for days changes by itself when it's looked at again, once"(phone, s) {
    const tab = await ready(phone, s, "#/players");
    s.from = B;
    await tab.run(() => dispatchEvent(new Event("pointerdown"))); // it was used before it was left
    await away(tab);
    await until("the new release", async () => (await mark(tab)) === "B");
    await see(tab, "Maya");
    s.asked.length = 0;
    await wait(1500);
    assert.equal(s.asked.filter((a) => a === "/").length, 0, "it doesn't go round again");
  },

  async "a form half filled in, a video just chosen and a count the phone couldn't save are never swapped away"(phone, s) {
    for (const [what, at, before] of [
      ["a form", "#/new", null],
      ["a video", "#/swing", () => document.querySelector('input[type="file"]').dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }))],
      ["a full phone", "#/players", () => (document.documentElement.dataset.unsaved = "ghost.coach.plans.v1")],
    ]) {
      const tab = await ready(phone, s, at);
      await until(what, () => tab.run(() => document.querySelector("h1, h2") !== null));
      if (before) await tab.run(before);
      s.from = B;
      await away(tab);
      await holds(tab, B);
      await wait(700);
      assert.equal(await mark(tab), "A", what);
      await tab.run(async () => {
        for (const r of await navigator.serviceWorker.getRegistrations()) await r.unregister();
        for (const n of await caches.keys()) await caches.delete(n);
      });
      await tab.close();
    }
  },

  async "the page says so on <html> when the browser won't save a count"(phone, s) {
    const tab = await ready(phone, s, COUNT);
    await see(tab, "Out");
    await tab.run(() => {
      window.set = Storage.prototype.setItem;
      Storage.prototype.setItem = () => {
        throw new DOMException("full", "QuotaExceededError");
      };
    });
    await balls(tab, 1);
    assert.equal(await tab.run(() => document.documentElement.dataset.unsaved), PLANS);
    await tab.run(() => void (Storage.prototype.setItem = window.set));
    await balls(tab, 1);
    assert.equal(await tab.run(() => document.documentElement.dataset.unsaved ?? null), null);
    assert.equal((await stored(tab, PLANS)).open.marks.length, 2);
  },

  async "a release that can't be kept is still shown"(phone, s) {
    await (await ready(phone, s)).close();
    s.from = B;
    s.broken = /^\/coach-\w+\.js$/; // a file that never matches its fingerprint
    const tab = await phone.tab();
    await tab.open(`${s.url}#/players`);
    await see(tab, "Maya");
    assert.equal(await mark(tab), "B");
    assert.deepEqual(await keptNow(tab), [A.id]);
    s.broken = null;
    await tab.open(`${s.url}blank`);
    await tab.open(s.url);
    await holds(tab, B);
  },

  async "the switch takes every kept file off the phone and leaves the players, and can be switched back"(phone, s) {
    const tab = await ready(phone, s);
    await tab.run(async () => void (await (await caches.open("regroove-tracker-x")).put("/tracker/x.bin", new Response("x"))));
    await tab.run(async () => void (await caches.open("someone-elses")));
    s.from = OFF;
    await tab.open(`${s.url}blank`);
    await tab.open(`${s.url}#/players`);
    await see(tab, "Maya");
    const left = () => tab.run(async () => [(await navigator.serviceWorker.getRegistrations()).length, ...(await caches.keys())]);
    await until("everything to go", async () => (await left()).join() === "0,someone-elses");
    await tab.open(`${s.url}blank`);
    await tab.open(`${s.url}#/players`);
    await see(tab, "Maya");
    assert.equal(await mark(tab), "OFF");
    assert.equal((await stored(tab, PLANS)).plans.length, 1);
    s.from = A;
    await tab.open(`${s.url}blank`);
    await tab.open(s.url);
    await holds(tab, A);
  },

  async "a tab left open hears about the switch too"(phone, s) {
    const tab = await ready(phone, s, "#/players");
    s.from = OFF;
    await away(tab);
    await until("the page without kept copies", async () => (await mark(tab)) === "OFF");
    await until("everything to go", async () => (await tab.run(async () => (await navigator.serviceWorker.getRegistrations()).length + (await caches.keys()).length)) === 0);
    await see(tab, "Maya");
  },

  async "the switch frees a phone from a worker that never asks the site for anything"(phone, s) {
    const tab = await ready(phone, s);
    // The worst mistake this could ship: the page and its scripts answered from the phone for ever.
    const bad = "self.addEventListener('install',(e)=>e.waitUntil(self.skipWaiting()));self.addEventListener('activate',(e)=>e.waitUntil(self.clients.claim()));self.addEventListener('fetch',(e)=>{if(!e.request.url.endsWith('/blank'))e.respondWith(new Response('<title>STUCK</title>stuck',{headers:{'content-type':'text/html'}}))});";
    const worse = path.join(s.dir, "stuck");
    await cp(A.dir, worse, { recursive: true });
    await writeFile(path.join(worse, "sw.js"), bad);
    s.from = { dir: worse, id: A.id };
    await tab.run(async () => void (await (await navigator.serviceWorker.getRegistration()).update()));
    await until("the phone to be stuck", async () => {
      await tab.open(s.url);
      return tab.run(() => document.title === "STUCK");
    });
    s.from = OFF;
    await until("the phone to be free", async () => {
      await tab.open(`${s.url}?${Date.now()}#/players`); // stuck the first time, while the browser looks for a new sw.js behind it
      await wait(2500); // Chromium looks a second after the page has opened, and starts that second again at each open
      return (await mark(tab)) === "OFF";
    }, 20_000);
    await see(tab, "Maya");
  },

  async "the body tracker downloads at home, with pause and carry on, and is there with no signal"(phone, s) {
    const tab = await ready(phone, s, "#/swing");
    const done = () => tab.run(() => Number(document.querySelector('[role="progressbar"]')?.getAttribute("aria-valuenow") ?? -1));
    const whole = () => tab.run(async () => (await Promise.all((await caches.keys()).filter((n) => n.startsWith("regroove-tracker-")).map(async (n) => (await (await caches.open(n)).keys()).map((k) => new URL(k.url).pathname)))).flat());
    await see(tab, "Get the body tracker before court");
    assert.deepEqual(await whole(), [], "nothing is downloaded before it's asked for");
    await tab.run(press, "Download it now");
    await until("some of it to arrive", async () => (await done()) >= 12);
    await tab.run(press, "Pause");
    await see(tab, "Carry on");
    const first = await whole();
    assert.ok(first.length > 0 && first.length < 10, `${first.length} files kept at the pause`);
    await wait(600);
    const asked = s.asked.length;
    await wait(600);
    assert.equal(s.asked.length, asked, "nothing is asked for while it's paused");

    await tab.open(`${s.url}#/swing`); // the phone was put away
    await see(tab, "Carry on");
    assert.ok((await done()) > 0, "it says how much is here");
    await tab.run(press, "Carry on");
    await until("more to arrive", async () => (await done()) >= 20);
    s.signal = "down";
    await wait(1200);
    s.signal = "up";
    await see(tab, "The body tracker is on this phone");
    for (const f of first) assert.equal(s.asked.filter((a) => a === f).length, 1, `${f} came once`);

    s.signal = "down";
    await tab.close();
    const court = await phone.tab();
    await court.open(`${s.url}#/swing`);
    await see(court, "The body tracker is on this phone");
    for (const f of (await readdir(path.join(ROOT, "out/coach/tracker"))).filter((f) => !f.endsWith(".txt"))) {
      const size = (await readFile(path.join(ROOT, "out/coach/tracker", f))).length;
      assert.equal(await court.run(async (u) => (await (await fetch(u)).arrayBuffer()).byteLength, `/tracker/${f}`), size, f);
    }
  },

  async "signing in, paying and moving are never answered from the phone"(phone, s) {
    const tab = await ready(phone, s);
    const ask = () => tab.run(async () => (await (await fetch("/api/keep/book")).json()).asked);
    const n = await ask();
    assert.equal(await ask(), n + 1);
    s.signal = "down";
    for (const at of ["/move/", "/pay/", "/order/"]) assert.equal(await tab.run((u) => fetch(u).then(() => "answered", () => "nothing"), at), "nothing", at);
    const names = await tab.run(async () => (await (await caches.open("regroove-site-1")).keys()).map((k) => new URL(k.url).pathname));
    assert.ok(!names.some((u) => /api|\/pay\/|order|move|404/.test(u)), names.join(" "));
  },
};

// ---- both browsers, side by side --------------------------------------------------------------------------------------

/** Two lanes for each browser, each with its own site and its own browser, so it all takes half as long. */
const LANES = 2;
async function lane(name, start, n, port) {
  const mine = Object.entries(CHECKS).filter(([what], i) => i % LANES === n && (!process.env.CHECK || what.includes(process.env.CHECK)));
  if (!mine.length) return 0;
  const engine = await start(port + 10);
  if (!engine) return null;
  const s = await site(port);
  let failed = 0;
  for (const [what, check] of mine) {
    const from = Date.now();
    Object.assign(s, { from: A, signal: "up", broken: null, asked: [] });
    let phone;
    try {
      phone = await engine.phone();
      await check(phone, s);
      console.log(`ok    ${name}: ${what} (${((Date.now() - from) / 1000).toFixed(1)} s)`);
    } catch (e) {
      failed++;
      console.log(`FAIL  ${name}: ${what}\n      ${String(e.stack ?? e).split("\n").slice(0, 6).join("\n      ")}`);
    }
    await phone?.close().catch(() => {});
  }
  s.close();
  await engine.close();
  return failed;
}
const start = Date.now();
const PORT = Number(process.env.PORT ?? 4630);
const lanes = [["chromium", "Chromium", chrome], ["webkit", "WebKit", webkit]].filter(([id]) => !only || id === only).flatMap(([, name, begin], e) => Array.from({ length: LANES }, (_, n) => lane(name, begin, n, PORT + e * LANES + n)));
const done = await Promise.all(lanes);
await rm(TMP, { recursive: true, force: true });
if (done.includes(null)) console.log("WebKit isn't installed here, so Safari's engine was NOT checked: apt-get install webkit2gtk-driver xvfb dbus-x11");
const bad = done.reduce((n, f) => n + (f ?? 0), 0);
console.log(bad ? `${bad} FAILED` : `all passed in ${Math.round((Date.now() - start) / 1000)} s`);
process.exit(bad ? 1 : 0);
