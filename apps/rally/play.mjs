// Plays the real page from start to finish in a headless browser with a made-up player in front of the camera, saves
// pictures of every screen, and fails if anything breaks, if a request leaves the page's own address, or if the better
// swing doesn't win. A minute or so each:
//
//   npm run build:rally -- --test
//   node apps/rally/play.mjs [folder for the pictures] [wide|phone|tv] [live|match|flick|duel|week|sofa]
//
// "live" is two people at once, the better one on the right. "flick" is a player who times the ball well and does nothing else: they must lose, and then get the lesson.

import assert from "node:assert/strict";
import { createServer } from "node:http";
import { mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SITE = path.join(ROOT, "out/play-test"), shots = path.resolve(process.argv[2] ?? path.join(ROOT, "build/browser-tests/rally"));
const size = process.argv[3] ?? "wide", game = process.argv[4] ?? "match";
/** The delays are checked in real time in the match; the longer games run on a faster clock. */
const QUICK = game === "match" || game === "sofa" ? 1 : 2.5;
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".woff2": "font/woff2" };
await mkdir(shots, { recursive: true });

const server = createServer((req, res) => {
  const name = path.normalize(new URL(req.url, "http://x").pathname).replace(/\/$/, "/index.html");
  readFile(path.join(SITE, name)).then((body) => { res.writeHead(200, { "content-type": TYPES[path.extname(name)] ?? "application/octet-stream" }); res.end(body); }, () => { res.writeHead(404); res.end(); });
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const site = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({ executablePath: process.env.CHROME ?? undefined, args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"] });
const view = size === "phone" ? { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true } : size === "tv" ? { viewport: { width: 1920, height: 1080 } } : { viewport: { width: 1440, height: 810 } };
const context = await browser.newContext({ ...view, permissions: ["camera"] });
await context.addInitScript((k) => {
  if (k === 1) return; const now = performance.now.bind(performance), wait = window.setTimeout.bind(window), draw = window.requestAnimationFrame.bind(window);
  performance.now = () => now() * k; window.setTimeout = (f, ms, ...a) => wait(f, (ms ?? 0) / k, ...a); window.requestAnimationFrame = (f) => draw(() => f(performance.now()));
}, QUICK);
const page = await context.newPage(), wrong = [], outside = [];
page.on("pageerror", (e) => wrong.push(e.message));
page.on("request", (r) => { if (!r.url().startsWith(site) && !/^(blob|data):/.test(r.url())) outside.push(r.url()); });
const picture = (name) => page.screenshot({ path: path.join(shots, `${size}-${game}-${name}.png`) });
const until = (stage, ms = 60_000) => page.waitForFunction((s) => Rally.peek().stage === s, stage, { timeout: ms, polling: 40 });
const when = (what, ms = 60_000) => page.waitForFunction(what, null, { timeout: ms, polling: 20 });
const pause = (ms) => page.waitForTimeout(ms / QUICK), panel = () => page.locator("#panel").innerText().then((t) => t.replace(/\s+/g, " "));
const call = () => page.locator("#call").innerText().then((t) => t.replace(/\s+/g, " ").trim());

await page.goto(`${site}/?cpu`); await pause(3300); await picture("1-home");

if (game === "sofa") {
  // No camera: hold to lift the hand, let go to swing.
  await page.getByRole("button", { name: "Play without a camera" }).click(); await pause(1500); await picture("2-count"); await until("play");
  const began = Date.now(); let seen = 0;
  while (Date.now() - began < 90_000) {
    const w = await page.evaluate(() => { const p = Rally.peek(), f = p.match?.incoming; return p.stage !== "play" ? null : f ? [f.met, p.start + f.met - performance.now()] : [0, 0]; }); if (!w) break;
    if (w[0] && w[0] !== seen && w[1] < 900) { seen = w[0]; await page.keyboard.down(" "); await page.waitForTimeout(Math.max(0, w[1] - 40)); await page.keyboard.up(" "); if (seen && Date.now() - began > 4000 && Date.now() - began < 9000) await picture("3-play"); }
    await page.waitForTimeout(30);
  }
  await until("end", 5000); await pause(1800); await picture("4-end"); const text = await panel(); console.log(text); assert.match(text, /You beat Steady/);
} else if (game === "live") {
  await when(() => Rally.peek().eyes.progress === 1);
  // Two made-up players, each in their own half of the picture. The right-hand one has the better swing.
  await page.evaluate(() => {
    const rnd = Rally.random(9), bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd()), aspect = 8 / 9;
    const see = [1, 2].map((seed) => Rally.actor({ noise: 0.004, aspect, torso: 0.2, seed })), late = [60, 40];
    const kinds = { good: { up: 0.92, through: 0.92 }, fair: { up: 0.45, through: 0.7 } }, me = (window.me = { raise: [null, null], hands: ["right", "right"], absent: [false, false], kinds: ["fair", "good"], waits: [], first: 0 });
    const at = [-1e9, -1e9], act = [{}, {}], miss = [0, 0], had = [0, 0]; let last = 0, left = null; const now = performance.now.bind(performance), pictures = new MessageChannel(); Rally.peek().eyes.watchPair = () => {};
    pictures.port1.onmessage = () => {
      const n = now();
      if (n - last >= 33) {
        last = n; const t = n - 70, v = Rally.peek().versus, m = v.match, f = m?.incoming ?? null;
        if (f && f.start !== had[f.to]) { const w = f.to, k = kinds[me.kinds[w]]; had[w] = f.start; miss[w] = bell() * 30 + late[w]; act[w] = { up: rnd() < k.up, through: rnd() < k.through }; me.first ||= n; }
        if (f) at[f.to] = v.start + f.met + miss[f.to];
        if (f && left !== f.start && f.who !== null) { left = f.start; me.waits.push(v.start + f.start - at[f.who]); }
        for (const w of [0, 1]) v.see(w, t, me.absent[w] ? null : see[w](t, t - at[w], { ...act[w], raise: me.raise[w], hand: me.hands[w] }));
      }
      setTimeout(() => pictures.port2.postMessage(0), 4);
    };
    pictures.port2.postMessage(0);
  });
  const raise = (a, b) => page.evaluate((w) => { me.raise = w; }, [a, b]), match = (what, ms) => when(new Function(`const m = Rally.peek().versus.match, v = Rally.peek().versus, at = performance.now() - v.start, f = m?.incoming; return ${what}`), ms);
  await page.getByRole("button", { name: "Two players", exact: true }).click(); const began = Date.now(); await until("frame"); await when(() => Rally.peek().eyes.paired); await pause(900); await picture("2-frame");
  await raise("right", null); await pause(900); await picture("3-one-ready"); await raise("right", "right"); await until("count", 8000); await raise(null, null); await pause(1300); await picture("4-count"); await until("play");
  await when(() => me.first); const ready = ((Date.now() - began) / 1000) * QUICK;
  await match("m.shots >= 1 && f && f.to === 1 && at > f.met - 260"); await picture("5-coming"); await match("m.shots >= 2 && f && f.to === 0"); await pause(330); await picture("6-hit");
  await match("f && f.chance && at > f.start + 700", 120_000); await picture("7-chance"); await match("m.flight?.dead && m.score[0] + m.score[1] > 0", 120_000); await pause(150); await picture("8-point"); await match("v.replay && v.replay.from < 1e14", 120_000); await pause(1050); await picture("9-replay");
  await match("f && m.shots > 3 && at < f.met - 700", 120_000); const clock = () => page.evaluate(() => JSON.stringify([Rally.peek().versus.match.score, Rally.peek().versus.match.shots]));
  await page.evaluate(() => { me.absent[1] = true; }); await pause(2600); const stopped = await clock(); await pause(1500); assert.equal(await clock(), stopped, "the game waits when one of them has gone"); await picture("a-paused"); assert.match(await call(), /Player 2, step back in/); await page.evaluate(() => { me.absent[1] = false; });
  await until("end", 300_000); await pause(2300); await picture("b-end"); const text = await panel();
  const got = await page.evaluate(() => { const s = me.waits.toSorted((a, b) => a - b); return { wait: Math.round(s[s.length >> 1]), swings: s.length, late: Rally.peek().versus.sides.map((x) => Math.round(x.late.offset)) }; }); console.log(JSON.stringify({ size, game, ready, text, ...got }, null, 1));
  assert.match(text, /Player 2 wins, 5/); assert.ok(ready < 20, `${ready} s from the button to the first ball`); assert.ok(Math.abs(got.late[0] - 60) < 40 && Math.abs(got.late[1] - 40) < 40, `learned ${got.late}, and they were 60 and 40`);
  // Any hand says "go again", and it doesn't change which hand they play with.
  await raise("left", null); await pause(1300); await picture("c-one-up-for-it"); await raise("left", "right"); await until("count", 8000); await raise(null, null); assert.equal(await page.evaluate(() => Rally.peek().versus.sides[0].hand), "right"); await until("play"); await match("m.shots >= 1");
  // Both walk off: the next two start afresh. One of them is left-handed and raises the wrong hand, and the game works it out.
  await page.evaluate(() => { me.absent = [true, true]; }); await pause(2600); assert.match(await call(), /Both of you, step back in/); await until("frame", 20_000); await page.evaluate(() => { me.absent = [false, false]; me.hands[1] = "left"; }); await raise("right", "right"); await until("count", 12_000); await raise(null, null);
  await until("play"); assert.deepEqual(await page.evaluate(() => Rally.peek().versus.match.score), [0, 0]); await when(() => Rally.peek().versus.sides[1].hand === "left", 90_000); await match("m.flight?.who === 1 && at > m.flight.start + 200", 60_000); await picture("d-left-hander");
  await page.getByRole("button", { name: "Stop" }).click(); await pause(900); await picture("e-home"); assert.match(await panel(), /Today: 1 two-player game\. 1 time the same two went again/);
} else {
  await when(() => Rally.peek().eyes.progress === 1);
  // Stand the made-up player in front of the camera: thirty pictures a second, each seen 70 ms late, as on a real one.
  await page.evaluate(({ game }) => {
    const see = Rally.actor({ noise: 0.004 }), rnd = Rally.random(5), bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
    // How often the hand goes up in time and carries on through. The second player of two is the better one.
    const kinds = { good: { up: 0.92, through: 0.9 }, fair: { up: 0.4, through: 0.85 }, flick: { up: 0, through: 0 } };
    const me = (window.me = { raise: null, absent: false, waits: [], kind: game === "flick" ? "flick" : "fair" }); let ball = null, at = -1e9, act = {};
    Rally.peek().eyes.watch = () => {}; const now = performance.now.bind(performance), pictures = new MessageChannel(); let last = 0;
    pictures.port1.onmessage = () => {
      const n = now();
      if (n - last >= 33) {
        last = n; const t = n - 70, p = Rally.peek(), f = p.match?.flight ?? null, k = kinds[p.duel ? (p.duel.turn ? "good" : "fair") : me.kind];
        if (p.match?.incoming && f !== ball) { ball = f; at = p.start + f.met + 60 + bell() * 30; act = { up: rnd() < k.up, through: p.match.short ? false : rnd() < k.through }; }
        else if (f?.by === "you" && f !== ball) { ball = f; me.waits.push(p.start + f.start - at); }
        Rally.onPicture(t, me.absent ? null : see(t, t - at, { ...act, raise: me.raise, hand: p.duel?.turn ? "left" : "right" }));
      }
      setTimeout(() => pictures.port2.postMessage(0), 4);
    };
    pictures.port2.postMessage(0);
  }, { game });
  const raise = async (which) => { await page.evaluate((w) => { me.raise = w; }, which); };

  await page.getByRole("button", { name: game === "duel" ? (size === "phone" ? "Two players" : "Two players, taking turns") : game === "week" ? "This week" : "Play Steady" }).click();
  await until("frame"); await pause(700); await picture("2-frame"); const began = Date.now(); await until("raise"); await pause(300);
  if (game === "duel") {
    for (let turn = 0, shot = 0; turn < 12; turn++) {
      const left = (await page.evaluate(() => Rally.peek().duel?.turn)) ? "left" : "right"; await pause(900); if (turn < 2) await picture(`3-raise-${turn}`);
      await when(() => ["raise", "count", "play"].includes(Rally.peek().stage)); if ((await page.evaluate(() => Rally.peek().stage)) === "raise") await raise(left);
      await until("count", 30_000); await raise(null); await until("play"); await when(() => Rally.peek().match.balls === 2); await pause(200); if (shot++ < 3) await picture(`4-turn-${turn}`);
      await when(() => Rally.peek().stage !== "play"); if (turn === 1) { await pause(500); await picture("5-round"); }
      if ((await page.evaluate(() => Rally.peek().stage)) === "end") break;
    }
    await until("end", 5000); await pause(2000); await picture("6-end"); const text = await panel(); console.log(text); assert.match(text, /Player 2 wins/);
  } else {
    await raise("right"); await pause(600); await picture("3-raise"); await until("count"); await raise(null); await pause(500); await picture("4-count"); await until("play");
    const ready = (Date.now() - began) / 1000 * QUICK, said = [];
    // Four moments of one ball: the hand up at the bounce, the ball nearly there, just hit, and the verdict.
    await when(() => Rally.peek().match.shots >= 1); await when(() => { const p = Rally.peek(), f = p.match.incoming; return f && performance.now() - p.start > f.onFloor + 60; }); await picture("5-bounce");
    await when(() => { const p = Rally.peek(), f = p.match.incoming; return f && performance.now() - p.start > f.met - 60; }); await picture("6-hit"); await when(() => Rally.peek().match.flight?.by === "you"); await pause(150); await picture("7-away"); await pause(600); said.push(await call()); await picture("8-said");
    if (game === "match") {
      const clock = () => page.evaluate(() => JSON.stringify([Rally.peek().match.score, Rally.peek().match.shots])); await raise(null);
      await page.evaluate(() => { me.absent = true; }); await pause(2600); const stopped = await clock(); await pause(1500); assert.equal(await clock(), stopped, "the game waits when nobody is there"); await picture("9-paused"); await page.evaluate(() => { me.absent = false; });
    }
    await until("end", 240_000); await pause(2200); await picture("a-end"); const text = await panel();
    const got = await page.evaluate(() => { const s = me.waits.toSorted((a, b) => a - b); return { wait: Math.round(s[s.length >> 1]), swings: s.length, offset: Math.round(Rally.peek().offset) }; }); console.log(JSON.stringify({ size, game, ready, said, text, ...got }, null, 1));
    if (QUICK === 1) assert.ok(got.wait < 240, `the ball left ${got.wait} ms after the swing`); assert.ok(Math.abs(got.offset - 60) < 45, `learned ${got.offset} ms late, and it was 60`);
    if (game === "match") assert.match(text, /You beat Steady\. Hand up sooner/);
    if (game === "week") assert.match(text, /Out of 60/);
    if (game === "flick") {
      assert.match(text, /Steady won that one\. Hand up sooner/); await page.evaluate(() => { me.kind = "good"; }); await raise("right"); await until("count", 12_000); await raise(null); await pause(800); await picture("b-lesson");
      await until("play"); await when(() => Rally.peek().match.balls === 3); await pause(1700); await picture("c-lesson"); await until("end"); await pause(1700); await picture("d-lesson-end"); const after = await panel(); console.log(after); assert.match(after, /It was 0 of/);
      await raise("right"); await until("play", 12_000); await raise(null); assert.equal(await page.evaluate(() => Rally.peek().plan.kind), "match");
    }
  }
}
await browser.close(); server.close(); console.log(JSON.stringify({ wrong, outside })); assert.deepEqual(wrong, []); assert.deepEqual(outside, []);
