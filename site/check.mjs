// Plays the move from the old address to the new one in a real browser, with made-up players:
//
//   node site/check.mjs                                  # needs a Playwright browser
//   CHROMIUM=/path/to/chromium node site/check.mjs       # or any Chromium
//   SHOTS=/some/folder node site/check.mjs               # and keep a picture of each page
//
// Two servers stand in for the two addresses. A browser treats them as strangers, as it will the real ones.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdir, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OLD = "http://localhost:4601/ghost/";
const NEW = "http://localhost:4602/";
const env = { ...process.env, OLD_SITE_URL: OLD, COACH_SITE_URL: NEW, SELLER_NAME: "Test Seller", SELLER_ADDRESS: "1 Example Street, London", SELLER_EMAIL: "hello@example.com" };
for (const args of [[], ["--old"]]) assert.equal(spawnSync(process.execPath, [path.join(ROOT, "site/build.mjs"), ...args], { env, stdio: "inherit" }).status, 0);

const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2", ".ico": "image/x-icon", ".jpg": "image/jpeg", ".png": "image/png" };
const BLANK = '<!DOCTYPE html><title>blank</title><link rel="icon" href="data:,">'; // a page that does nothing
const serve = (dir, base, port) =>
  new Promise((up) => {
    const server = createServer(async (req, res) => {
      const at = new URL(req.url, "http://x").pathname;
      if (at === "/blank") return res.writeHead(200, { "content-type": "text/html" }).end(BLANK);
      const file = path.join(ROOT, dir, at.replace(base, "/").replace(/\/$/, "/index.html"));
      const body = at.startsWith(base) && (await readFile(file).catch(() => null));
      res.writeHead(body ? 200 : 404, { "content-type": TYPES[path.extname(file)] ?? "text/plain" }).end(body || "not found");
    }).listen(port, "127.0.0.1", () => up(server));
  });
const servers = [await serve("out/old", "/ghost/", 4601), await serve("out/coach", "/", 4602)];
const browser = await chromium.launch(process.env.CHROMIUM ? { executablePath: process.env.CHROMIUM } : {});
const shots = process.env.SHOTS;
if (shots) await mkdir(shots, { recursive: true });

const DAY = 86_400_000;
const NOW = Math.round(Date.now() / 60_000) * 60_000;
const player = (id, name, counts) => ({ id, made: NOW - 20 * DAY, coach: "Coach Sam", player: name, hand: "right", aim: { on: "words", shot: "Serve", target: "In the back third" }, fix: null, cue: "Reach up", drill: "", gap: 2, other: "", counts });
const first = { at: NOW - 19 * DAY, kind: "first", hit: 12, of: 40 };
const practice = (days, hit) => ({ at: NOW - days * DAY, kind: "practice", hit, of: 20 });

/** A fresh phone, with these things saved at the old address. */
async function phone(saved = {}, picture = false) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  const problems = [];
  context.on("page", (p) => {
    p.on("pageerror", (e) => problems.push(String(e)));
    p.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  });
  const page = await context.newPage();
  page.setDefaultTimeout(8000);
  await page.goto(new URL("/blank", OLD).href);
  await page.evaluate(async ({ saved, picture }) => {
    for (const [k, v] of Object.entries(saved)) localStorage.setItem(k, JSON.stringify(v));
    if (!picture) return;
    const canvas = Object.assign(document.createElement("canvas"), { width: 1600, height: 900 });
    canvas.getContext("2d").fillRect(0, 0, 800, 900);
    const image = await (await new Promise((done) => canvas.toBlob(done, "image/jpeg"))).arrayBuffer();
    const db = await new Promise((done) => {
      const asked = indexedDB.open("ghost.coach.stills", 1);
      asked.onupgradeneeded = () => asked.result.createObjectStore("stills");
      asked.onsuccess = () => done(asked.result);
    });
    await new Promise((done) => {
      const t = db.transaction("stills", "readwrite");
      t.objectStore("stills").put({ image, w: 1600, h: 900, view: { zoom: 1, x: 0.5, y: 0.5 }, marks: [] }, "player01:before");
      t.oncomplete = done;
    });
    db.close();
  }, { saved, picture });
  return { context, page, problems };
}
const shot = async (page, name) => shots && page.screenshot({ path: path.join(shots, `${name}.png`), fullPage: true });
const at = (page, key) => page.evaluate((k) => JSON.parse(localStorage.getItem(k) ?? "null"), key);
const PLANS = "ghost.coach.plans.v1";
const MINE = "ghost.coach.mine.v1";
const store = (...plans) => ({ coach: "Coach Sam", plans, open: null });
let passed = 0;
async function check(what, run, ...setup) {
  const p = await phone(...setup);
  await run(p);
  assert.deepEqual(p.problems, [], what);
  await p.context.close();
  passed += 1;
  console.log(`ok   ${what}`);
}

const two = store(player("player01", "Maya", [first, practice(10, 9)]), player("player02", "Theo", [first]));

await check("nothing saved: a link goes straight on, with the part after # kept", async ({ page }) => {
  await page.goto(`${OLD}#/new`);
  await page.waitForURL(`${NEW}#/new`);
});

await check("made-up players are nothing to bring", async ({ page }) => {
  await page.goto(OLD);
  await page.waitForURL(NEW);
}, { [PLANS]: store({ ...player("sample01", "Alex", [first]), sample: true }) });

await check("a coach's players and their pictures come across in one tap, and only once", async ({ context, page }) => {
  await page.goto(`${OLD}#/players`);
  await page.getByRole("heading", { name: "Ghost is now Regroove." }).waitFor();
  await shot(page, "old-address-coach");
  const [fresh] = await Promise.all([context.waitForEvent("page"), page.getByRole("button", { name: "Bring my players" }).click()]);
  await fresh.waitForURL(`${NEW}#/players`);
  await fresh.getByText("Maya").first().waitFor();
  await fresh.getByText("Theo").first().waitFor();
  await page.getByRole("heading", { name: "That's everything." }).waitFor();
  await shot(page, "old-address-done");
  const kept = await at(fresh, PLANS);
  assert.equal(kept.coach, "Coach Sam");
  assert.deepEqual(kept.plans.map((p) => [p.player, p.counts.length]), [["Maya", 2], ["Theo", 1]]);
  const picture = await fresh.evaluate(() => new Promise((done) => {
    const asked = indexedDB.open("ghost.coach.stills", 1);
    asked.onsuccess = () => {
      const got = asked.result.transaction("stills").objectStore("stills").get("player01:before");
      got.onsuccess = () => done(got.result && { w: got.result.w, bytes: got.result.image.byteLength });
    };
  }));
  assert.ok(picture?.w === 1600 && picture.bytes > 1000);
  assert.equal(await at(page, PLANS), null, "nobody's counts stay behind at the old address");
  await page.goto(`${OLD}#/new`); // the next old link doesn't ask again
  await page.waitForURL(`${NEW}#/new`);
}, { [PLANS]: two }, true);

await check("players already at the new address are joined, not replaced", async ({ context, page }) => {
  const there = await context.newPage();
  await there.goto(`${NEW}blank`);
  await there.evaluate(([k, v]) => localStorage.setItem(k, JSON.stringify(v)), [PLANS, store(player("player01", "Maya", [first, practice(3, 14)]), player("player09", "Ines", [first]))]);
  await page.goto(OLD);
  const [fresh] = await Promise.all([context.waitForEvent("page"), page.getByRole("button", { name: "Bring my players" }).click()]);
  await fresh.getByText("Theo").first().waitFor();
  const kept = await at(fresh, PLANS);
  assert.deepEqual(kept.plans.map((p) => [p.player, p.counts.length]).sort(), [["Ines", 1], ["Maya", 3], ["Theo", 1]]);
}, { [PLANS]: two });

await check("a player's own counts come with them", async ({ context, page }) => {
  await page.goto(OLD);
  await shot(page, "old-address-player");
  const [fresh] = await Promise.all([context.waitForEvent("page"), page.getByRole("button", { name: "Bring my counts" }).click()]);
  await page.getByRole("heading", { name: "That's everything." }).waitFor();
  await fresh.waitForURL((u) => !u.pathname.startsWith("/move/")); // it goes on by itself, and can't be read as it does
  assert.equal((await at(fresh, MINE)).plans[0].counts.length, 3);
  assert.equal(await at(fresh, PLANS), null);
}, { [MINE]: store(player("player01", "Maya", [first, practice(10, 9), practice(5, 11)])) });

await check("a blocked window loses nothing, and offers the copy", async ({ page }) => {
  await page.addInitScript(() => (window.open = () => null));
  await page.goto(OLD);
  await page.getByRole("button", { name: "Bring my players" }).click();
  await page.getByRole("heading", { name: "That didn't work." }).waitFor();
  await shot(page, "old-address-blocked");
  const [file] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Save a copy instead" }).click()]);
  const text = await readFile(await file.path(), "utf8");
  assert.equal(JSON.parse(text).plans.length, 2);
  assert.equal(await at(page, "ghost.coach.moved.v1"), null);
}, { [PLANS]: two });

for (const [what, breaks] of [
  ["a picture the new address can't keep is never called done", () => location.port === "4602" && (indexedDB.open = () => { throw new Error("no room"); })],
  ["a copy that can't be made says so at once", () => location.port === "4601" && (window.btoa = () => { throw new Error("broken"); })],
]) {
  await check(what, async ({ context, page }) => {
    await context.addInitScript(breaks);
    await page.goto(OLD);
    await page.getByRole("button", { name: "Bring my players" }).click();
    await page.getByRole("heading", { name: "That didn't work." }).waitFor();
    assert.equal(await at(page, "ghost.coach.moved.v1"), null);
  }, { [PLANS]: two }, true);
}

await check("the new page ignores a hand-over from anywhere else", async ({ context, page }) => {
  const stranger = createServer((_, res) => res.writeHead(200, { "content-type": "text/html" }).end(BLANK)).listen(4603, "127.0.0.1");
  await page.goto("http://localhost:4603/");
  const [fresh] = await Promise.all([context.waitForEvent("page"), page.evaluate((url) => { window.w = window.open(url); }, `${NEW}move/`)]);
  await fresh.getByRole("heading", { name: "Bringing them across." }).waitFor();
  await page.evaluate(([copy, mine]) => window.w.postMessage({ ghost: "hand-over", copy, mine, hash: "" }, "*"), [JSON.stringify({ ghost: "players", ...two, pictures: [] }), "{}"]);
  await fresh.waitForTimeout(500);
  assert.equal(await at(fresh, PLANS), null);
  stranger.close();
}).catch((e) => {
  // The browser itself says in the console that a message went to the wrong address. That is the check working.
  if (!String(e.message).includes("the new page ignores") || !JSON.stringify(e.actual ?? []).includes("postMessage")) throw e;
  passed += 1;
  console.log("ok   the new page ignores a hand-over from anywhere else");
});

await check("the new page opened by itself says there is nothing to do", async ({ page }) => {
  await page.goto(`${NEW}move/`);
  await page.getByRole("heading", { name: "Nothing to bring." }).waitFor();
});

await check("the terms and the privacy notice are one tap from the front page, with the seller's details in", async ({ page }) => {
  for (const [link, title] of [["Player terms", "Terms for the two-week fix"], ["Coach terms", "Terms for coaches"], ["Privacy", "Privacy notice"]]) {
    await page.goto(NEW);
    await page.getByRole("contentinfo").getByRole("link", { name: link }).click();
    await page.getByRole("heading", { level: 1, name: title }).waitFor();
    assert.ok((await page.textContent("main")).includes("Test Seller"));
    assert.ok(!/[{}]|\*\*|\]\(/.test(await page.textContent("main")));
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    assert.equal(wide, 0, `${link} scrolls sideways`);
    await shot(page, link.toLowerCase().replace(" ", "-"));
  }
  await page.goto(NEW);
  await page.getByRole("link", { name: "Set up a player" }).first().waitFor();
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  if (shots) await page.screenshot({ path: path.join(shots, "front-foot.png") });
});

await browser.close();
for (const s of servers) s.close();
console.log(`${passed} checks passed`);
