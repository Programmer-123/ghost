// The whole of saving and signing in, in a real browser against the test store: a coach saves their players with a
// passkey, loses the phone, signs in again, adds a laptop, and so on.
//
//   COACH_KEEP=on npm run build:coach && node site/keep/journey.mjs [folder for screenshots]
//
// Or build the whole site, with "saving": true in site/address.json, and its security policy is in force as well.
//
// CHROMIUM is the path of a browser, when it isn't the one Playwright downloaded. It gets a made-up passkey holder. Then
// comes a shorter run in Safari's engine, when it's on this machine (tests/journeys/get-webkit.sh, or WEBKIT is its path),
// with spare keys, because it can't be given a passkey holder. Every player here is made up.
//
// With "posting": true as well (or COACH_POST=on), players on phones of their own send their counts to the coach.
// PART=saving, counts or safari does one part, so all three can go at once.
//
// THROUGH=http://127.0.0.1:8787 saves in a "wrangler dev" that has the store, and THROUGH=https://getregroove.com in the
// real one, which it leaves empty again. Neither tries the earlier days, which need a clock that can be moved on.

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { mkdir, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, webkit } from "@playwright/test";
import { build } from "esbuild";
import { headerRules } from "../../tests/journeys/serve.mjs";
import { fakeStore } from "./fake.mjs";
import { keep } from "./keep.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SITE = path.join(ROOT, "out/coach");
const SHOTS = process.argv[2];
const THROUGH = process.env.THROUGH;
const POSTING = process.env.COACH_POST === "on" || JSON.parse(await readFile(path.join(ROOT, "site/address.json"), "utf8")).posting === true;
const rules = headerRules(await readFile(path.join(SITE, "_headers"), "utf8").catch(() => "")); // the page's own security policy, when site/build.mjs built it
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2", ".jpg": "image/jpeg", ".png": "image/png", ".ico": "image/x-icon" };
const DAY = 86_400_000;
const NOW = Math.round(Date.now() / 60_000) * 60_000;
if (SHOTS) await mkdir(SHOTS, { recursive: true });

const fake = fakeStore(Date.now());
const server = { down: false, sent: [], from: new Set() };
const web = createServer(async (q, r) => {
  const { pathname } = new URL(q.url, "http://x");
  if (pathname.startsWith("/api/keep/")) {
    const body = Buffer.concat(await Array.fromAsync(q));
    server.sent.push(body);
    server.from.add(q.headers.authorization);
    if (server.down) return void q.socket.destroy();
    const headers = Object.fromEntries(Object.entries({ ...q.headers, "accept-encoding": "identity" }).filter(([k]) => k !== "host" && k !== "connection"));
    const got = THROUGH ? await fetch(THROUGH + q.url, { method: q.method, headers, body: body.length ? body : undefined }) : await keep(new Request(`http://localhost${q.url}`, { method: q.method, headers: { ...q.headers, "cf-connecting-ip": "1.1.1.1" }, body: body.length ? body : undefined }), () => fake.store);
    return void r.writeHead(got.status, Object.fromEntries(got.headers)).end(Buffer.from(await got.arrayBuffer()));
  }
  const file = path.join(SITE, pathname.replace(/\/$/, "/index.html"));
  const found = await readFile(file).catch(() => null);
  r.writeHead(found ? 200 : 404, { ...rules(pathname), "content-type": TYPES[path.extname(file)] ?? "application/octet-stream" }).end(found ?? "no");
}).listen(0);
await new Promise((done) => web.once("listening", done));
const HOME = `http://localhost:${web.address().port}/`;

const plan = (id, player, counts) => ({ id, made: NOW - 20 * DAY, coach: "Sam", player, hand: "right", aim: { on: "words", shot: "Serve", target: "In the back third" }, fix: null, cue: "Reach up to the ball", drill: "", gap: 2, other: "", counts });
const TEAM = { ...plan("team0001", "", []), team: { id: "team0001", name: "First team" } };
const PLAYERS = {
  coach: "Sam", open: null,
  plans: [plan("player01", "Maya", [{ at: NOW - 15 * DAY, kind: "first", hit: 12, of: 40 }, { at: NOW - 1 * DAY, kind: "retest", hit: 23, of: 40 }]), plan("player02", "Theo", [{ at: NOW - 9 * DAY, kind: "first", hit: 18, of: 40 }]), plan("player03", "Priya", [])],
};

// How a small page of ours, such as a receipt, asks who is signed in (app/keep/pass.ts).
const small = await build({ entryPoints: [path.join(ROOT, "app/keep/pass.ts")], bundle: true, write: false, format: "iife", globalName: "small", define: { "process.env.COACH_KEEP": '"on"' } });
const PASS = `${small.outputFiles[0].text}; small.pass()`;

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM || undefined });
const SAFARI = [process.env.WEBKIT, path.join(os.homedir(), ".cache/regroove-webkit/pw_run.sh"), webkit.executablePath()].find((f) => f && existsSync(f));
const safari = SAFARI ? await webkit.launch({ executablePath: SAFARI }) : null;
const problems = [];
const open = new Map(); // everybody's page, to see where it stood when a step fails
/** Somebody's phone or laptop, with a passkey holder that has nothing in it yet. */
async function device(name, { wide = false, passkeys = true, on = browser } = {}) {
  const context = await on.newContext({ viewport: wide ? { width: 1280, height: 900 } : { width: 390, height: 844 }, deviceScaleFactor: SHOTS ? 2 : 1, ...(on === browser ? { permissions: ["clipboard-read", "clipboard-write"] } : {}) });
  const page = await context.newPage();
  open.set(name, page);
  page.setDefaultTimeout(6000);
  page.on("pageerror", (e) => problems.push(`${name}: ${e}`));
  if (passkeys) {
    const cdp = await context.newCDPSession(page);
    await cdp.send("WebAuthn.enable");
    await cdp.send("WebAuthn.addVirtualAuthenticator", { options: { protocol: "ctap2", ctap2Version: "ctap2_1", transport: "internal", hasResidentKey: true, hasUserVerification: true, isUserVerified: true, hasPrf: true, automaticPresenceSimulation: true } });
  }
  let minutes = 0;
  const it = {
    page,
    tap: (words, opts) => page.getByRole("button", { name: words, ...opts }).first().click(),
    sees: (words) => page.getByText(words).first().waitFor(),
    open: (hash) => page.goto(`${HOME}${hash}`),
    top: (words) => page.locator("header a[href='#/account']", { hasText: new RegExp(`^${words}$`, "i") }).waitFor({ state: "attached" }), // a phone with players on it has room for it only when it's "Not saved"
    shot: (file) => SHOTS && page.screenshot({ path: path.join(SHOTS, `${file}.png`), fullPage: true }),
    /** The link in a message that's on the screen. */
    link: async (what) => (await page.locator("main span", { hasText: `#${what}=` }).last().textContent()).trim(),
    /** One set of balls, from the player's own page or the coach's, until the count is on the screen. */
    count: async (balls = 20) => {
      minutes += 1; // counts are told apart by the minute they ended in, and nobody hits these balls in seconds
      await page.evaluate((ms) => {
        const real = (window.real ??= Date.now.bind(Date));
        Date.now = () => real() + ms;
      }, minutes * 60_000);
      await page.getByRole("button", { name: new RegExp(`^Count ${balls} balls`) }).click();
      for (let i = 0; i < balls; i += 1) await it.tap(i % 3 ? /^In\b/ : /^Out\b/);
      await it.sees(/, just now$/);
    },
    names: () => page.evaluate(() => JSON.parse(localStorage.getItem("ghost.coach.plans.v1") ?? '{"plans":[]}').plans.map((p) => p.player).sort().join()),
    has: (names) => page.waitForFunction((want) => JSON.parse(localStorage.getItem("ghost.coach.plans.v1") ?? '{"plans":[]}').plans.map((p) => p.player).sort().join() === want, names),
    /** The page is looked at again, which is when it asks what the others have done. */
    look: () => page.evaluate(() => document.dispatchEvent(new Event("visibilitychange"))),
    /** The phone is locked, and picked up again. */
    lock: () => page.evaluate(() => {
      Object.defineProperty(document, "visibilityState", { configurable: true, value: "hidden" });
      document.dispatchEvent(new Event("visibilitychange"));
    }),
    unlock: () => page.evaluate(() => {
      delete document.visibilityState;
      document.dispatchEvent(new Event("visibilitychange"));
    }),
    /** A newer release of the site is ready (site/offline/page.ts), and somebody comes back to the page. */
    update: () => page.evaluate(() => {
      window.before = true;
      navigator.serviceWorker.dispatchEvent(new MessageEvent("message", { data: { regroove: "kept", id: "0123456789abcdef" } }));
      document.dispatchEvent(new Event("visibilitychange"));
    }),
    wipe: async () => {
      await page.goto(`${HOME}preview.png`);
      await page.evaluate(async () => {
        localStorage.clear();
        for (const d of await indexedDB.databases()) await new Promise((done) => (indexedDB.deleteDatabase(d.name).onsuccess = done));
      });
    },
    put: async (store) => {
      await page.goto(`${HOME}preview.png`);
      await page.evaluate((s) => localStorage.setItem("ghost.coach.plans.v1", JSON.stringify(s)), store);
    },
  };
  return it;
}
let stepped = Date.now();
const step = (words) => {
  console.log(`ok  ${words} (${Date.now() - stepped} ms)`);
  stepped = Date.now();
};

/** This many counts are in the coach's list on this device, which looks again until they are. */
async function arrives(it, id, n) {
  const there = () => it.page.evaluate((id) => JSON.parse(localStorage.getItem("ghost.coach.plans.v1")).plans.find((p) => p.id === id)?.counts.length ?? 0, id);
  for (let i = 0; i < 25 && (await there()) !== n; i += 1) {
    await it.look();
    await it.page.waitForTimeout(200);
  }
  assert.equal(await there(), n, `${id}'s counts`);
}

/** Players on phones of their own, and a coach with two. */
async function counts() {
  const [court, office] = [await device("the coach's phone"), await device("the coach's laptop", { wide: true, passkeys: false })];
  await court.put({ ...PLAYERS, by: { phone: "447700900123" }, plans: PLAYERS.plans.map((p) => (p.player === "Priya" ? { ...p, cue: "", remote: true } : p)), teams: [TEAM] });
  await court.open("#/account");
  await court.tap("Save my players");
  await court.tap("Not now");
  await court.sees("All saved.");
  await court.tap("Add a phone or laptop");
  await office.page.goto((await court.page.locator("main p", { hasText: "#add=" }).last().textContent()).trim());
  await office.tap("I made it, open them");
  await office.page.waitForURL("**/#/players");
  await office.open("#/p/player02");
  await office.shot("22-coach-has-theo");
  const link = await office.link("plan");

  const before = server.sent.length;
  const theo = await device("Theo's phone", { passkeys: false });
  await theo.page.goto(link);
  await theo.sees("When you finish, it goes to Sam.");
  await theo.shot("23-theo-plan");
  await theo.count();
  await theo.shot("24-theo-finished");
  assert.equal(server.sent.slice(before).some((b) => b.length > 0), false, "a count went while the last ball could still be undone");
  await theo.tap("Undo last ball");
  await theo.tap(/^In\b/);
  await theo.tap("Send it to Sam");
  await theo.sees("Sent to Sam.");
  await theo.shot("25-theo-sent");
  for (const secret of ["Theo", "Sam", "player02", "Reach up", "447700900123"]) assert.ok(!Buffer.concat(server.sent.slice(before)).toString("latin1").includes(secret), `the server was sent "${secret}"`);
  await arrives(court, "player02", 2);
  await court.open("#/players");
  await court.sees("Just in");
  await court.shot("26-just-in");
  await arrives(office, "player02", 2);
  await court.open("#/p/player02");
  await court.sees("1 new count");
  await court.shot("27-new-count");
  await court.top("Saved");
  await court.open("#/players");
  assert.equal(await court.page.getByText("Just in").count(), 0, "still new after the coach has looked");
  await office.look();
  await office.page.waitForFunction(() => !JSON.parse(localStorage.getItem("ghost.coach.plans.v1")).plans.some((p) => p.news));
  step("a player's count reaches the coach by itself, and is new until they look, on both");

  server.down = true;
  await theo.count();
  await theo.page.getByRole("button", { name: /^Close/ }).click();
  await theo.sees("No signal.");
  await theo.shot("28-no-signal");
  await theo.page.reload();
  await theo.sees("No signal.");
  server.down = false;
  await theo.page.evaluate(() => window.dispatchEvent(new Event("online")));
  await theo.sees("Sent to Sam.");
  await arrives(court, "player02", 3);
  step("with no signal it waits on the player's phone, and goes by itself when there is some");

  await theo.count();
  await theo.lock();
  await arrives(court, "player02", 4);
  await theo.unlock();
  await theo.sees("Sent to Sam.");
  step("and goes as the phone is put away");

  await court.open("#/team/team0001");
  await court.shot("29-team");
  const zoe = await device("a noticeboard", { passkeys: false });
  await zoe.page.goto(await court.link("team"));
  await zoe.page.getByLabel("Your first name").fill("Zoë");
  await zoe.shot("30-join");
  await zoe.page.locator("form button[type=submit]").click();
  await zoe.count(40);
  await zoe.shot("31-zoe-finished");
  await zoe.tap("Send it to Sam");
  await zoe.sees("Sent to Sam.");
  await court.look();
  await court.sees("Zoë");
  await court.shot("32-on-the-list");
  await court.has("Maya,Priya,Theo,Zoë");
  assert.equal(await court.page.evaluate(() => JSON.parse(localStorage.getItem("ghost.coach.plans.v1")).plans.some((p) => p.by || p.post)), false, "the coach's own number is kept in one place");
  step("somebody from a team's link is on the captain's list once they've counted");

  await court.open("#/p/player03");
  await court.shot("36-send-priya-the-link");
  const priya = await device("Priya's phone", { passkeys: false });
  await priya.page.goto(await court.link("plan"));
  await priya.count(40);
  await priya.tap("Send it to Sam");
  await priya.sees("Sent to Sam.");
  await priya.shot("37-priya-sent");
  await arrives(court, "player03", 1);
  step("a player their coach hasn't seen yet sends the first count the same way");

  if (!THROUGH) {
    await fake.clock.pass(8 * DAY);
    await theo.count();
    await theo.tap("Send it to Sam");
    await theo.sees(/hasn't opened Regroove for a week or more/);
    await theo.shot("33-coach-away");
    await arrives(court, "player02", 5);
    step("the player is told when their coach hasn't been for a week");
  }

  await court.open("#/account");
  await court.page.getByText("Sign out, or delete it all").click();
  await court.tap("Delete everything saved");
  await court.tap("Tap again to delete it all");
  await court.sees("On every phone you use.");
  await court.shot("34-sign-in-again");
  await theo.count();
  await theo.tap("Send it to Sam");
  await theo.sees("It couldn't go by itself this time, so send it as a message.");
  await theo.shot("35-as-a-message");
  await court.page.goto(await theo.link("counts"));
  await court.sees("1 new count");
  await arrives(court, "player02", THROUGH ? 5 : 6);
  await court.open("#/p/player02");
  assert.equal((await court.link("plan")).length < link.length + 200, true);
  step("once the coach has deleted it all, the count goes as a message, as it always could");
}

/** A coach on their own, with every phone and laptop they have. */
async function saving() {
  const phone = await device("phone");
  await phone.put(PLAYERS);
  await phone.open("#/players");
  await phone.top("Sign in");
  await phone.shot("1-players");
  // A swing picture, so there is one to bring back.
  await phone.open("#/p/player01/result/before");
  const [choose] = await Promise.all([phone.page.waitForEvent("filechooser"), phone.tap(/picture|video|open|choose/i)]);
  await choose.setFiles({ name: "a.jpg", mimeType: "image/jpeg", buffer: await readFile(path.join(ROOT, "public/coach/example-swing.jpg")) });
  await phone.tap("Use this frame");
  await phone.page.locator("img[alt*='swing' i]").first().waitFor();

  await phone.open("#/account");
  await phone.sees("On every phone you use.");
  await phone.shot("2-save");
  await phone.tap("Save my players");
  await phone.sees("Now a spare key.");
  await phone.shot("3-spare");
  await phone.tap("Make a spare key");
  await phone.sees("Anyone with this link");
  await phone.shot("4-spare-key");
  const spare = await phone.page.locator("main p", { hasText: "#key=" }).last().textContent();
  await phone.tap("Copy");
  const updates = await phone.page.locator("meta[name=regroove-release]").count(); // the whole site, and not only the coach page
  if (updates) {
    await phone.update();
    await phone.page.waitForTimeout(500);
    assert.ok(await phone.page.evaluate(() => window.before), "a newer release took a spare key off the screen before it was kept");
  }
  await phone.tap("I've kept it");
  await phone.sees("All saved.");
  if (updates) {
    await phone.look();
    await phone.page.waitForFunction(() => !window.before);
    await phone.sees("All saved.");
  }
  await phone.top("Saved");
  await phone.page.waitForTimeout(400);
  await phone.shot("5-saved");
  step("saved with a passkey, and a spare key kept");

  const all = Buffer.concat(server.sent).toString("latin1");
  for (const secret of ["Maya", "Theo", "Priya", "Sam", "Reach up", "player01", spare.trim().slice(-43)]) assert.ok(!all.includes(secret), `the server was sent "${secret}"`);
  assert.ok(!all.includes("\xff\xd8\xff"), "the server was sent a picture anyone could open");
  assert.ok(server.sent.some((b) => b.length > 20_000), "no picture was sent");
  step("nothing the server was sent can be read");

  await phone.wipe();
  await phone.open("");
  await phone.top("Sign in");
  await phone.shot("6-new-phone");
  await phone.page.locator("header a[href='#/account']").click();
  await phone.sees("The same players, here too.");
  await phone.shot("7-sign-in");
  await phone.tap("Sign in");
  await phone.page.waitForURL("**/#/players");
  await phone.has("Maya,Priya,Theo");
  await phone.open("#/p/player01/result");
  await phone.page.locator("img[alt*='swing' i]").first().waitFor();
  step("a wiped phone signs in with the passkey and has everything back, its picture too");

  await phone.page.goto(`${HOME}preview.png`);
  const who = await phone.page.evaluate(PASS);
  assert.ok(who?.startsWith("Bearer ") && server.from.has(who), "a small page didn't get the coach's pass");
  const stranger = await device("stranger");
  await stranger.page.goto(`${HOME}preview.png`);
  assert.equal(await stranger.page.evaluate(PASS), null);
  assert.equal(await stranger.page.evaluate(async () => (await indexedDB.databases()).length), 0);
  step("a small page of ours knows who is signed in, and leaves nothing behind when nobody is");

  await phone.open("#/account");
  await phone.tap("Add a phone or laptop");
  const add = (await phone.page.locator("main p", { hasText: "#add=" }).last().textContent()).trim();
  await phone.shot("8-add");
  const laptop = await device("laptop", { wide: true });
  await laptop.page.goto(add);
  await laptop.sees("Open your players here?");
  await laptop.shot("9-open-here");
  await laptop.tap("I made it, open them");
  await laptop.page.waitForURL("**/#/players"); // and the link is out of the address
  await laptop.has("Maya,Priya,Theo");
  await laptop.shot("10-laptop");
  const thief = await device("somebody else");
  await thief.page.goto(add);
  await thief.tap("I made it, open them");
  await thief.sees("This link has run out, or it has been used.");
  step("a laptop joins by link, once");

  await laptop.open("#/p/player02/count/practice");
  for (let i = 0; i < 20; i += 1) await laptop.tap(i % 3 ? /^In\b/ : /^Out\b/);
  await laptop.sees("Theo, just now");
  await phone.open("#/p/player02/edit");
  await phone.page.getByLabel("What you'll say to them").fill("Snap the wrist");
  await phone.page.locator("form button[type=submit]").click();
  await laptop.top("Saved");
  await phone.top("Saved");
  await phone.look();
  await laptop.look();
  for (const d of [phone, laptop]) {
    await d.page.waitForFunction(() => {
      const theo = JSON.parse(localStorage.getItem("ghost.coach.plans.v1")).plans.find((p) => p.id === "player02");
      return theo.cue === "Snap the wrist" && theo.counts.length === 2;
    });
  }
  step("a count on one and new words on the other both reach both");

  await phone.open("#/p/player02/report");
  await phone.page.getByLabel("Your note").fill("Great length on the last ten");
  await phone.lock();
  const arrived = () => laptop.page.evaluate(() => localStorage.getItem("ghost.coach.plans.v1").includes("Great length on the last ten"));
  for (let i = 0; i < 25 && !(await arrived()); i += 1) {
    await laptop.look();
    await laptop.page.waitForTimeout(200);
  }
  await phone.unlock();
  await laptop.open("#/p/player02");
  await laptop.sees("Great length on the last ten");
  step("a lesson report is on the laptop too, even when the phone was locked straight after the last word");

  await phone.open("#/details");
  await phone.page.getByLabel("A line under it").fill("Head coach, Test Club");
  await phone.page.getByLabel("WhatsApp number").fill("+44 7700 900123");
  const [badge] = await Promise.all([phone.page.waitForEvent("filechooser"), phone.tap("Choose a picture")]);
  await badge.setFiles({ name: "me.jpg", mimeType: "image/jpeg", buffer: await readFile(path.join(ROOT, "public/coach/example-swing.jpg")) });
  await phone.page.getByAltText("Your photo or badge").waitFor();
  await phone.tap("Save", { exact: true });
  await laptop.open("#/details"); // open there already, and the photo turns up in it
  for (let i = 0; i < 25 && !(await laptop.page.getByAltText("Your photo or badge").count()); i += 1) {
    await laptop.look();
    await laptop.page.waitForTimeout(200);
  }
  await laptop.page.getByAltText("Your photo or badge").waitFor();
  await laptop.open("#/players");
  await laptop.open("#/details");
  assert.equal(await laptop.page.getByLabel("WhatsApp number").inputValue(), "+447700900123");
  await laptop.sees("saved with your players");
  await laptop.shot("17-details");
  await laptop.tap("Take it off");
  await laptop.tap("Save", { exact: true });
  await phone.open("#/details");
  const none = phone.page.getByRole("button", { name: "Choose a picture" }); // and not only a photo that hasn't been read yet
  for (let i = 0; i < 25 && !(await none.count()); i += 1) {
    await phone.look();
    await phone.page.waitForTimeout(200);
  }
  assert.equal(await none.count(), 1, "the photo is still on the phone");
  assert.ok(await phone.page.evaluate(() => localStorage.getItem("ghost.coach.plans.v1").includes("447700900123")));
  step("the coach's own number and photo are on the laptop too, and the photo goes from both");

  server.down = true;
  await phone.open("#/p/player03/edit");
  await phone.page.getByLabel("What you'll say to them").fill("Watch it onto the strings");
  await phone.page.locator("form button[type=submit]").click();
  await phone.top("Not saved");
  await phone.open("#/account");
  await phone.sees("Not saved yet.");
  await phone.shot("11-offline");
  const again = phone.page.getByRole("button", { name: "Try now" });
  await again.waitFor();
  server.down = false;
  await again.click({ timeout: 1000 }).catch(() => {}); // unless it has just tried again by itself
  await phone.sees("All saved.");
  await phone.sees(/^Spare key made/);
  step("says when it isn't saved, and saves when it can");

  if (!THROUGH) {
    await fake.clock.pass(DAY);
    await laptop.open("#/p/player03");
    await laptop.tap("Remove Priya");
    await laptop.tap("Tap again to remove");
    await laptop.has("Maya,Theo");
    await laptop.top("Saved");
    await phone.look();
    await phone.has("Maya,Theo");
    step("a player removed on one is gone from the other");

    await phone.page.getByText("Removed somebody by mistake?").click();
    await phone.tap("Bring back");
    await phone.shot("12-earlier");
    await phone.tap("Tap again");
    await phone.sees("1 player came back.");
    await laptop.look();
    await laptop.has("Maya,Priya,Theo");
    step("and comes back from an earlier day");
  }

  const tablet = await device("tablet", { passkeys: false });
  await tablet.put({ coach: "", open: null, plans: [plan("player09", "Ali", [])] });
  await tablet.page.goto(spare.trim());
  await tablet.sees("The player already here joins them.");
  await tablet.shot("13-spare-open");
  await tablet.tap("I made it, open them");
  await tablet.has("Ali,Maya,Priya,Theo");
  await phone.look();
  await phone.has("Ali,Maya,Priya,Theo");
  step("the spare key opens them on a third, whose own player joins");

  await phone.page.getByText("Lost a phone, or a link got out?").click();
  await phone.shot("14-shut-out");
  await phone.tap("Shut out all the others");
  await phone.tap("Tap again to shut them out");
  await phone.sees("Done. Only this device is signed in now.");
  await phone.page.waitForFunction(() => !/Spare key made/.test(document.body.innerText));
  for (const d of [laptop, tablet]) {
    await d.open("#/account");
    await d.look();
    await d.sees("Not saving here.");
  }
  await laptop.shot("15-shut-out-laptop");
  await thief.page.goto(spare.trim());
  await thief.page.reload();
  await thief.tap("I made it, open them");
  await thief.sees("This key doesn't open anything any more.");
  await phone.tap("Add a phone or laptop");
  const fresh = (await phone.page.locator("main p", { hasText: "#add=" }).last().textContent()).trim();
  await laptop.tap("Carry on");
  await laptop.sees("On every phone you use.");
  await laptop.page.goto(fresh);
  await laptop.tap("I made it, open them");
  await laptop.page.waitForURL("**/#/players");
  await laptop.has("Ali,Maya,Priya,Theo");
  await laptop.open("#/p/player01/result");
  await laptop.page.locator("img[alt*='swing' i]").first().waitFor();
  step("after losing one, every other device and key is shut out, and their own laptop joins again");

  await phone.page.getByText("Sign out, or delete it all").click();
  await phone.shot("16-leaving");
  await phone.tap("Sign out on this device");
  await phone.tap("Tap again to sign out");
  await phone.top("Sign in");
  assert.equal(await phone.names(), "");
  step("signing out takes them off that phone");

  await laptop.open("#/account");
  await laptop.has("Ali,Maya,Priya,Theo");
  await laptop.page.getByText("Sign out, or delete it all").click();
  await laptop.shot("17-account-laptop");
  await laptop.tap("Delete everything saved");
  await laptop.tap("Tap again to delete it all");
  await laptop.sees("On every phone you use.");
  assert.equal(await laptop.names(), "Ali,Maya,Priya,Theo");
  await tablet.open("#/account");
  await tablet.look();
  await tablet.sees("Not saving here.");
  await tablet.shot("18-gone");
  await tablet.tap("Carry on");
  await tablet.sees("On every phone you use.");
  assert.equal(await tablet.names(), "Ali,Maya,Priya,Theo");
  await phone.open("#/account");
  await phone.tap("Sign in");
  await phone.sees("Nothing is saved with that passkey any more.");
  step("deleting it all closes every way in, and leaves each device its players");

  const train = await device("on a train");
  await train.put(PLAYERS);
  await train.open("#/account");
  await train.sees("On every phone you use.");
  server.down = true;
  await train.tap("Save my players");
  await train.sees("Not saved yet.");
  await train.sees("You're offline.");
  await train.shot("19-first-save-offline");
  server.down = false;
  await train.page.getByText("All saved.").first().waitFor({ timeout: 12_000 }); // by itself
  await train.sees(/^Passkey made/);
  await train.wipe();
  await train.open("#/account");
  await train.tap("Sign in");
  await train.has("Maya,Priya,Theo");
  await train.open("#/account");
  await train.page.getByText("Sign out, or delete it all").click();
  await train.tap("Delete everything saved");
  await train.tap("Tap again to delete it all");
  await train.sees("On every phone you use.");
  step("a first save with no signal finishes by itself, and the passkey made then opens it");
}

/** The shorter run, in Safari's engine. */
async function inSafari() {
  const [iphone, ipad] = [await device("iPhone", { on: safari, passkeys: false }), await device("iPad", { on: safari, passkeys: false, wide: true })];
  const saveWithKey = async () => {
    await iphone.page.getByRole("button", { name: /spare key/i }).first().click();
    await iphone.sees("Keep this key.");
    const key = (await iphone.page.locator("main p", { hasText: "#key=" }).last().textContent()).trim();
    await iphone.tap("Copy");
    await iphone.tap("I've kept it");
    return key;
  };
  await iphone.put(PLAYERS);
  await iphone.open("#/p/player01/result/before");
  const [pick] = await Promise.all([iphone.page.waitForEvent("filechooser"), iphone.tap(/picture|video|open|choose/i)]);
  await pick.setFiles({ name: "a.jpg", mimeType: "image/jpeg", buffer: await readFile(path.join(ROOT, "public/coach/example-swing.jpg")) });
  await iphone.tap("Use this frame");
  await iphone.page.locator("img[alt*='swing' i]").first().waitFor();
  await iphone.open("#/account");
  const key = await saveWithKey();
  await iphone.sees("All saved.");
  await iphone.shot("20-iphone-saved");
  await ipad.page.goto(key);
  await ipad.tap("I made it, open them");
  await ipad.page.waitForURL("**/#/players");
  await ipad.has("Maya,Priya,Theo");
  await ipad.open("#/p/player01/result");
  await ipad.page.locator("img[alt*='swing' i]").first().waitFor();
  await ipad.shot("21-ipad");
  await ipad.open("#/p/player03/edit");
  await ipad.page.getByLabel("What you'll say to them").fill("Watch it onto the strings");
  await ipad.page.locator("form button[type=submit]").click();
  await ipad.top("Saved");
  await iphone.look();
  await iphone.page.waitForFunction(() => localStorage.getItem("ghost.coach.plans.v1").includes("Watch it onto the strings"));
  step("in Safari's engine: saved with a spare key, opened on another, its picture too, and new words reach the first");

  if (POSTING) {
    const theo = await device("Theo's iPhone", { on: safari, passkeys: false });
    await ipad.open("#/p/player02");
    await theo.page.goto(await ipad.link("plan"));
    await theo.count();
    await theo.tap("Send it to Sam");
    await theo.sees("Sent to Sam.");
    await theo.shot("40-theos-iphone");
    await theo.count();
    await theo.lock();
    await arrives(iphone, "player02", 3);
    await arrives(ipad, "player02", 3);
    await iphone.open("#/players");
    await iphone.sees("Just in");
    await iphone.shot("41-iphone-just-in");
    await iphone.open("#/account");
    step("in Safari's engine: a player's counts reach both, the last as their phone is put away");
  }

  await iphone.page.getByText("Lost a phone, or a link got out?").click();
  await iphone.tap(/make a new spare key/);
  await iphone.tap("Tap again to shut them out");
  await iphone.sees("Keep this key.");
  await iphone.tap("Copy");
  await iphone.tap("I've kept it");
  await iphone.sees("All saved.");
  await ipad.open("#/account");
  await ipad.look();
  await ipad.sees("Not saving here.");
  await iphone.page.getByText("Sign out, or delete it all").click();
  await iphone.tap("Delete everything saved");
  await iphone.tap("Tap again to delete it all");
  await iphone.sees("On every phone you use.");
  assert.equal(await iphone.names(), "Maya,Priya,Theo");
  step("in Safari's engine: the other device is shut out, and deleting it all leaves the players here");
}

try {
  for (const [name, part] of Object.entries({ saving, ...(POSTING ? { counts } : {}), ...(safari ? { safari: inSafari } : {}) })) if (!process.env.PART || process.env.PART === name) await part();
  if (!safari) console.log("not tried in Safari's engine, which isn't on this machine");

  assert.deepEqual(problems, []); // a page's own errors, on anybody's phone
  console.log("every step passed");
} catch (e) {
  if (SHOTS) for (const [name, page] of open) await page.screenshot({ path: path.join(SHOTS, `failed-${name.replace(/\W+/g, "-")}.png`) }).catch(() => {});
  throw e;
} finally {
  await browser.close();
  await safari?.close();
  web.close();
}
