// Plays the real page from start to finish in a headless browser with a made-up player in front of the camera, saves
// pictures of every screen, and fails if anything breaks, if a request leaves the page's own address, or if the ball
// leaves the hand too long after the swing. Takes about two minutes:
//
//   npm run build:rally -- --test
//   node apps/rally/play.mjs [folder for the pictures] [wide|phone] [gentle|club|fast]

import assert from "node:assert/strict";
import { createServer } from "node:http";
import { mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SITE = path.join(ROOT, "out/play-test"), shots = path.resolve(process.argv[2] ?? path.join(ROOT, "build/browser-tests/rally"));
const size = process.argv[3] ?? "wide", pace = process.argv[4] ?? "gentle";
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".woff2": "font/woff2" };
await mkdir(shots, { recursive: true });

const server = createServer((req, res) => {
  const name = path.normalize(new URL(req.url, "http://x").pathname).replace(/\/$/, "/index.html");
  readFile(path.join(SITE, name)).then((body) => { res.writeHead(200, { "content-type": TYPES[path.extname(name)] ?? "application/octet-stream" }); res.end(body); }, () => { res.writeHead(404); res.end(); });
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const home = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({ executablePath: process.env.CHROME ?? undefined, args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"] });
const view = size === "phone" ? { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true } : { viewport: { width: 1440, height: 900 } };
const context = await browser.newContext({ ...view, permissions: ["camera", "clipboard-read", "clipboard-write"] });
const page = await context.newPage(), wrong = [], outside = [];
page.on("pageerror", (e) => wrong.push(e.message));
page.on("request", (r) => { if (!r.url().startsWith(home) && !/^(blob|data):/.test(r.url())) outside.push(r.url()); });
const picture = (name) => page.screenshot({ path: path.join(shots, `${size}-${pace}-${name}.png`) });
const until = (stage, ms = 60_000) => page.waitForFunction((s) => Rally.peek().stage === s, stage, { timeout: ms, polling: 50 });

await page.goto(`${home}/?cpu`);
await page.getByRole("button", { name: pace, exact: false }).first().click();
await page.waitForTimeout(2600); await picture("1-home");
await page.waitForFunction(() => Rally.peek().eyes.progress === 1, null, { timeout: 60_000 });

// Stand the made-up player in front of the camera: thirty pictures a second, each seen 70 ms late, as on a real one.
await page.evaluate(() => {
  const see = Rally.actor({ size: 0.7, noise: 0.004 }), rnd = Rally.random(5), bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const me = (window.me = { raise: null, absent: false, waits: [], swings: 0, balls: 0 }); let ball = null, at = -1e9;
  Rally.peek().eyes.watch = () => {};
  setInterval(() => {
    const now = performance.now(), t = now - 70, p = Rally.peek(), b = p.rally?.ball ?? null;
    if (b?.phase === "in" && b !== ball) {
      ball = b; me.balls++; const x = p.rally.bonus ? (p.rally.bonus.col - 3) / 3 : 0;
      // A slightly late, uneven player who leaves one ball in twelve.
      at = rnd() < 0.08 && p.stage === "play" ? -1e9 : p.start + b.end + 60 + x * 130 * b.side + bell() * 45; me.at = at;
    } else if (b?.phase === "out" && b !== ball) { if (ball && p.stage === "play") me.waits.push(p.start + b.start - at); ball = b; }
    Rally.onPicture(t, me.absent ? null : see(t, t - at, { raise: me.raise }));
  }, 1000 / 30);
});

await page.getByRole("button", { name: "Turn on the camera" }).click();
await until("frame"); await page.waitForTimeout(900); await picture("2-frame");
const began = Date.now();
await until("raise"); await page.waitForTimeout(500);
await page.evaluate(() => { me.raise = "right"; }); await page.waitForTimeout(1100); await picture("3-raise");
await until("warm"); await page.evaluate(() => { me.raise = null; });
await page.waitForTimeout(3000); await picture("4-warm");
await until("count"); await page.waitForTimeout(200); await picture("5-count");
await until("play"); const ready = (Date.now() - began) / 1000;
for (const [i, ms] of [[1, 9000], [2, 1700], [3, 14_300]]) { await page.waitForTimeout(ms); await picture(`6-play-${i}`); }
// Walk off and come back: the clock must wait.
const clock = () => page.locator("#clock").textContent().then(Number);
await page.evaluate(() => { me.absent = true; }); await page.waitForTimeout(2600); const stopped = await clock(); await page.waitForTimeout(1500);
assert.equal(await clock(), stopped, "the clock stops when nobody is there"); await picture("7-away");
await page.evaluate(() => { me.absent = false; });
await until("end", 90_000); await page.waitForTimeout(2300); await picture("8-end");
const said = await page.evaluate(() => { const s = me.waits.toSorted((a, b) => a - b); return { panel: document.getElementById("panel").innerText.replace(/\s+/g, " "), wait: Math.round(s[s.length >> 1]), waits: s.length, feel: Rally.peek().feel, usual: Rally.peek().usual }; });

await page.getByRole("button", { name: "Send your ghost" }).click(); await page.getByLabel("Your name on the ghost").fill("Sam <b>"); await page.evaluate(() => { delete Navigator.prototype.share; });
await page.locator("form button").click(); await page.waitForTimeout(300);
const link = await page.evaluate(() => navigator.clipboard.readText()); await picture("9-send");
await page.evaluate(() => { me.raise = "both"; }); await until("raise", 8000); await page.evaluate(() => { me.raise = null; });

const other = await context.newPage(); await other.goto(link.match(/http\S+/)[0]); await other.waitForTimeout(1500); await other.screenshot({ path: path.join(shots, `${size}-${pace}-a-friend.png`) });
const friend = await other.locator("#panel").innerText();
await browser.close(); server.close();
console.log(JSON.stringify({ size, pace, secondsFromPictureToPlaying: ready, ...said, link: link.length, wrong, outside }, null, 1));
assert.match(friend, /Sam b left you a ghost/); assert.deepEqual(wrong, []); assert.deepEqual(outside, []);
assert.ok(said.wait < 240, `the ball left ${said.wait} ms after the swing`);
