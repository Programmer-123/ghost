import assert from "node:assert/strict";
import { test } from "node:test";
import { addCount, dropPlan, parseStore, planOf, putPlan, stamp, type Count, type Plan, type Store } from "../coach/plan";
import { samplePlans } from "../coach/sample";
import type { Touched } from "../coach/touched";
import { fakeStore } from "../../site/keep/fake.mjs";
import { keep } from "../../site/keep/keep.mjs";

import { engine, type Disk, type Saved } from "./engine";
import { FIELDS } from "./fields";
import { random, readSecret, toText } from "./lock";

const NOW = stamp(1_797_000_000_000);
const DAY = 86_400_000;
const people = samplePlans(NOW, "Sam").map((p, i) => ({ ...p, sample: undefined, id: `player0${i}`, player: ["Maya", "Theo", "Priya", "Ali", "Jo"][i] ?? `P${i}` })) as Plan[];
const [maya, theo, priya] = people;
const count = (min: number, hit = 9): Count => ({ at: NOW + min * 60_000, kind: "practice", hit, of: 20 });

/** The server, and what is wrong with it now. `sent` is every request that reached it. */
function world() {
  const fake = fakeStore(NOW);
  const w = { ...fake, sent: [] as { method: string; path: string; body: string }[], down: false, /** Answers are lost after the server has done as it was asked. */ deaf: false };
  const fetch = async (path: string, init: RequestInit): Promise<Response> => {
    if (w.down) throw new TypeError("Failed to fetch");
    w.sent.push({ method: init.method!, path, body: typeof init.body === "string" ? init.body : init.body ? Buffer.from(init.body as Uint8Array).toString("latin1") : "" });
    const got = await keep(new Request(`https://getregroove.com${path}`, { method: init.method, headers: { ...(init.headers as object), "cf-connecting-ip": "1.1.1.1" }, body: init.body }), () => fake.store);
    if (w.deaf) throw new TypeError("Failed to fetch");
    return got;
  };
  return Object.assign(w, { fetch });
}

/** One phone or laptop, with the page open on it. */
function device(w: ReturnType<typeof world>, store: Partial<Store> = {}) {
  let raw: string | null = JSON.stringify({ coach: "", plans: [], open: null, ...store });
  let saved: Saved | null = null;
  let flag: string[] | null = null;
  let touched: Touched = {};
  let tick = 0;
  const pics = new Map<string, Uint8Array<ArrayBuffer>>();
  const disk: Disk = {
    load: async () => structuredClone(saved),
    save: async (s) => void (saved = structuredClone(s)),
    raw: () => raw,
    put: (text) => void (raw = text),
    wrote: () => flag,
    sign: (on) => void (flag = on ? [...FIELDS] : null),
    touched: () => ({ ...touched }),
    untouch: (done) => void (touched = Object.fromEntries(Object.entries(touched).filter(([k, at]) => done[k] !== at))),
    pictureKeys: (id) => [`s:${id}:before`, `s:${id}:after`, `b:${id}:before`],
    picture: async (k) => pics.get(k) ?? null,
    putPicture: async (k, p, changed) => {
      pics.set(k, p);
      if (changed) touched[k] = tick += 1;
    },
    dropPicture: async (k) => void pics.delete(k),
  };
  const e = engine({ disk, fetch: w.fetch, now: () => w.clock.now });
  const d = {
    e, pics, disk,
    get store() {
      return parseStore(raw);
    },
    get names() {
      return d.store.plans.map((p) => p.player).sort();
    },
    /** A change on the screen: read, changed, and stored as the page would. */
    set(change: (s: Store) => Store) {
      raw = JSON.stringify(change(parseStore(raw)));
      e.touch();
    },
    draw(key: string, bytes: Uint8Array<ArrayBuffer> | null) {
      if (bytes) pics.set(key, bytes);
      else pics.delete(key);
      if (flag) touched[key] = tick += 1;
      e.touch();
    },
    /** Safari clearing the page after a week, or only the half of it that localStorage is. */
    clear(all: boolean) {
      raw = null;
      flag = null;
      touched = {};
      if (all) {
        saved = null;
        pics.clear();
      }
    },
    saved: () => saved,
  };
  return d;
}

const both = { coach: "Sam", plans: [maya, theo] };
async function signedIn(w = world()) {
  const phone = device(w, both);
  const secret = random(32);
  await phone.e.start("passkey", secret);
  const laptop = device(w);
  await laptop.e.join(await laptop.e.look(secret));
  return { w, phone, laptop, secret };
}

test("a coach saves their players on a phone and opens them on a laptop", async () => {
  const { phone, laptop } = await signedIn();
  assert.deepEqual(phone.e.status(), { signed: true, busy: false, owed: false, at: NOW, trouble: null, pictures: 0 });
  assert.deepEqual(laptop.store, parseStore(JSON.stringify(both)));
  assert.deepEqual((await laptop.e.ways()).map((x) => x.kind), ["passkey"]);
});

test("nothing that leaves the phone can be read", async () => {
  const w = world();
  const phone = device(w, both);
  phone.pics.set(`s:${maya.id}:before`, new TextEncoder().encode("PICTURE OF MAYA") as Uint8Array<ArrayBuffer>);
  const secret = random(32);
  await phone.e.start("passkey", secret);
  await phone.e.newSecret("spare");
  const all = w.sent.map((s) => `${s.path} ${s.body}`).join("\n");
  assert.ok(w.sent.some((s) => s.path.includes("pictures/")));
  for (const word of ["Maya", "Theo", "Sam", maya.id, "PICTURE", "before", toText(secret), toText(phone.saved()!.master)]) assert.ok(!all.includes(word), word);
  assert.ok(!all.includes(Buffer.from("Maya").toString("base64").slice(0, 5)));
});

test("each device sees what the other did, and nothing is lost when both change at once", async () => {
  const { phone, laptop } = await signedIn();
  phone.set((s) => putPlan(s, addCount(planOf(s, maya.id)!, count(1))));
  laptop.set((s) => putPlan(putPlan(s, { ...planOf(s, maya.id)!, cue: "Wrist firm" }), priya));
  await Promise.all([phone.e.sync(), laptop.e.sync()]);
  await phone.e.sync();
  await laptop.e.sync();
  for (const d of [phone, laptop]) {
    assert.deepEqual(d.names, ["Maya", "Priya", "Theo"]);
    assert.equal(planOf(d.store, maya.id)!.cue, "Wrist firm");
    assert.equal(planOf(d.store, maya.id)!.counts.length, maya.counts.length + 1);
  }
});

test("removing a player removes them everywhere, and their pictures from the server in two weeks", async () => {
  const { w, phone, laptop } = await signedIn();
  const key = `s:${maya.id}:before`;
  phone.draw(key, random(50));
  await phone.e.sync();
  await laptop.e.sync();
  assert.ok(laptop.pics.has(key));
  const id = phone.saved()!.base!.pics[key];
  laptop.set((s) => dropPlan(s, maya.id));
  laptop.draw(key, null);
  phone.set((s) => putPlan(s, addCount(planOf(s, maya.id)!, count(1))));
  await laptop.e.sync();
  await phone.e.sync();
  await laptop.e.sync();
  assert.deepEqual([phone.names, laptop.names], [["Theo"], ["Theo"]]);
  assert.equal(phone.pics.size, 0);
  const ask = (await signedInApi(phone, w));
  assert.equal((await ask(`pictures/${id}`)).status, 200);
  await w.clock.pass(15 * DAY);
  assert.equal((await ask(`pictures/${id}`)).status, 404);
  assert.deepEqual(await (await ask("days")).json(), { days: [] });
});
async function signedInApi(d: ReturnType<typeof device>, w: ReturnType<typeof world>) {
  const { keysOf } = await import("./lock");
  const { token } = await keysOf(d.saved()!.master);
  return (path: string) => w.fetch(`/api/keep/${path}`, { method: "GET", headers: { authorization: `Bearer ${token}` } });
}

test("a phone that cleared the page gets everybody back, and takes nobody away from the others", async () => {
  const { phone, laptop, secret } = await signedIn();
  phone.clear(false); // still signed in, its players gone
  await phone.e.sync();
  assert.deepEqual([phone.names, phone.store.coach], [["Maya", "Theo"], "Sam"]);
  phone.clear(true); // as new
  await phone.e.sync();
  assert.equal(phone.e.status().signed, false);
  await phone.e.join(await phone.e.look(secret));
  await laptop.e.sync();
  for (const d of [phone, laptop]) assert.deepEqual(d.names, ["Maya", "Theo"]);
});

test("a page that stored an old list over a new one hasn't removed anybody", async () => {
  const { phone, laptop } = await signedIn();
  const old = phone.store; // what a slow screen on the phone is still holding
  laptop.set((s) => putPlan(s, priya));
  await laptop.e.sync();
  await phone.e.sync();
  assert.ok(phone.names.includes("Priya"));
  phone.set(() => old);
  await phone.e.sync();
  await laptop.e.sync();
  for (const d of [phone, laptop]) assert.deepEqual(d.names, ["Maya", "Priya", "Theo"]);
});

test("signing in on a phone that already has players adds them to the others", async () => {
  const { w, phone, secret } = await signedIn();
  const other = device(w, { coach: "Someone", plans: [priya, addCount(maya, count(4))] });
  await other.e.join(await other.e.look(secret));
  await phone.e.sync();
  for (const d of [phone, other]) assert.deepEqual([d.names, d.store.coach, planOf(d.store, maya.id)!.counts.length], [["Maya", "Priya", "Theo"], "Sam", maya.counts.length + 1]);
});

test("the rest of our server is told which coach this is, the same one on every device", async () => {
  assert.equal(await device(world()).e.bearer(), null);
  const { phone, laptop } = await signedIn();
  assert.match((await phone.e.bearer())!, /^Bearer [\w-]{43}$/);
  assert.equal(await laptop.e.bearer(), await phone.e.bearer());
});

test("made-up players stay on the phone they're on", async () => {
  const w = world();
  const phone = device(w, { plans: samplePlans(NOW, "") });
  const secret = random(32);
  await phone.e.start("passkey", secret);
  assert.ok(phone.store.plans.length > 0 && phone.store.plans.every((p) => p.sample));
  const laptop = device(w);
  await laptop.e.join(await laptop.e.look(secret));
  assert.deepEqual(laptop.store.plans, []);
});

test("with no signal the page carries on, says so, and saves when it's back", async () => {
  const { w, phone, laptop } = await signedIn();
  w.down = true;
  phone.set((s) => putPlan(s, addCount(planOf(s, maya.id)!, count(1))));
  await phone.e.sync();
  assert.deepEqual([phone.e.status().trouble, phone.e.status().owed, phone.e.status().signed], ["offline", true, true]);
  phone.set((s) => putPlan(s, addCount(planOf(s, maya.id)!, count(2))));
  w.down = false;
  laptop.set((s) => putPlan(s, addCount(planOf(s, maya.id)!, count(3))));
  await laptop.e.sync();
  await phone.e.sync();
  await laptop.e.sync();
  assert.deepEqual([phone.e.status().trouble, phone.e.status().owed], [null, false]);
  for (const d of [phone, laptop]) assert.equal(planOf(d.store, maya.id)!.counts.length, maya.counts.length + 3);
});

test("an answer that is lost on the way back doubles nothing", async () => {
  const { w, phone, laptop } = await signedIn();
  w.deaf = true;
  phone.set((s) => putPlan(s, addCount(planOf(s, maya.id)!, count(1))));
  await phone.e.sync();
  assert.equal(phone.e.status().trouble, "offline");
  w.deaf = false;
  phone.set((s) => dropPlan(s, theo.id));
  await phone.e.sync();
  await laptop.e.sync();
  for (const d of [phone, laptop]) assert.deepEqual([d.names, planOf(d.store, maya.id)!.counts.length], [["Maya"], maya.counts.length + 1]);
});

test("when nothing can be saved at the start, the phone isn't signed in and still has its players", async () => {
  const w = world();
  const phone = device(w, both);
  w.down = true;
  await assert.rejects(phone.e.start("passkey", random(32)), { why: "offline" });
  assert.deepEqual([phone.saved(), phone.e.status().signed, phone.names], [null, false, ["Maya", "Theo"]]);
  w.down = false;
  const secret = random(32);
  await phone.e.start("passkey", secret);
  assert.equal(phone.e.status().signed, true);
});

test("pictures: sent once, fetched, changed, and dropped", async () => {
  const { w, phone, laptop } = await signedIn();
  const [before, after, body] = [`s:${maya.id}:before`, `s:${maya.id}:after`, `b:${maya.id}:before`];
  const [p, q, r] = [random(5000), random(5000), random(5000)];
  phone.draw(before, p);
  phone.draw(body, r);
  phone.draw(after, p); // the same picture in two places is one on the server
  w.sent.length = 0;
  await phone.e.sync();
  assert.equal(w.sent.filter((s) => s.method === "PUT" && s.path.includes("pictures/")).length, 2);
  await laptop.e.sync();
  assert.deepEqual([laptop.pics.get(before), laptop.pics.get(after), laptop.pics.get(body)], [p, p, r]);
  laptop.draw(before, q);
  laptop.draw(body, null);
  await laptop.e.sync();
  await phone.e.sync();
  assert.deepEqual([phone.pics.get(before), phone.pics.get(after), phone.pics.get(body)], [q, p, undefined]);
  w.sent.length = 0;
  await phone.e.sync();
  await laptop.e.sync();
  assert.deepEqual(w.sent.map((s) => s.method), ["GET", "GET"]); // nothing going back and forth
});

test("pictures a phone couldn't finish sending go next time", async () => {
  const { w, phone, laptop } = await signedIn();
  const key = `s:${maya.id}:before`;
  const [real, p] = [w.fetch, random(500)];
  phone.draw(key, p);
  let cut = true;
  const e = engine({ disk: phone.disk, now: () => w.clock.now, fetch: (path, init) => (cut && path.includes("pictures/") ? Promise.reject(new TypeError("Failed to fetch")) : real(path, init)) });
  await e.sync();
  assert.equal(e.status().trouble, "offline");
  await laptop.e.sync();
  assert.equal(laptop.pics.size, 0);
  assert.equal(laptop.e.status().trouble, null);
  cut = false;
  await e.sync();
  await laptop.e.sync();
  assert.deepEqual(laptop.pics.get(key), p);
});

test("a ten-minute link adds a device once", async () => {
  const { w, phone } = await signedIn();
  const link = readSecret(await phone.e.newSecret("device"))!;
  const tablet = device(w);
  await tablet.e.join(await tablet.e.look(link));
  assert.deepEqual(tablet.names, ["Maya", "Theo"]);
  await assert.rejects(device(w).e.look(link), { why: "gone" });
  assert.equal((await phone.e.ways()).length, 1);
});

test("a spare key opens it until it's closed", async () => {
  const { w, phone } = await signedIn();
  const spare = readSecret(await phone.e.newSecret("spare"))!;
  const tablet = device(w);
  await tablet.e.join(await tablet.e.look(spare));
  assert.deepEqual(tablet.names, ["Maya", "Theo"]);
  const way = (await phone.e.ways()).find((x) => x.kind === "spare")!;
  await phone.e.dropWay(way.name);
  await assert.rejects(device(w).e.look(spare), { why: "gone" });
});

test("a device that is signed in to one coach's players won't take in another's", async () => {
  const { w, phone } = await signedIn();
  const other = device(w, { coach: "Other", plans: [priya] });
  await other.e.start("passkey", random(32));
  const link = readSecret(await other.e.newSecret("device"))!;
  await assert.rejects(phone.e.join(await phone.e.look(link)), { why: "clash" });
  assert.deepEqual(phone.names, ["Maya", "Theo"]);
});

test("signing out waits until everything is saved, then leaves nothing behind", async () => {
  const { w, phone, laptop } = await signedIn();
  let cleared = 0;
  phone.set((s) => putPlan(s, priya));
  w.down = true;
  await assert.rejects(phone.e.leave(async () => void (cleared += 1)), { why: "offline" });
  assert.deepEqual([cleared, phone.saved() !== null], [0, true]);
  w.down = false;
  await phone.e.leave(async () => void (cleared += 1));
  assert.deepEqual([cleared, phone.saved(), phone.e.status().signed], [1, null, false]);
  await laptop.e.sync();
  assert.ok(laptop.names.includes("Priya"));
});

test("deleting everything saved closes every way in, and every device keeps its players", async () => {
  const { w, phone, laptop, secret } = await signedIn();
  await phone.e.erase();
  assert.deepEqual([phone.e.status().signed, phone.names], [false, ["Maya", "Theo"]]);
  await laptop.e.sync();
  assert.deepEqual([laptop.e.status().trouble, laptop.names], ["gone", ["Maya", "Theo"]]);
  await assert.rejects(device(w).e.look(secret), { why: "gone" });
  await laptop.e.forget(); // then it can start again
  await laptop.e.start("passkey", random(32));
  assert.equal(laptop.e.status().trouble, null);
});

test("a server that is switched off, or a page in between, is never taken for a deletion", async () => {
  const { w, phone } = await signedIn();
  for (const answer of [new Response('{"error":"off"}', { status: 404 }), new Response("<html>", { status: 404 }), new Response("", { status: 500 })]) {
    const e = engine({ disk: phone.disk, fetch: async () => answer.clone(), now: () => w.clock.now });
    await e.sync();
    assert.deepEqual([e.status().trouble, e.status().signed], ["later", true]);
  }
});

test("going back to an earlier day adds back who was there, with their pictures", async () => {
  const { w, phone, laptop } = await signedIn();
  const key = `s:${maya.id}:before`;
  const p = random(300);
  phone.draw(key, p);
  await phone.e.sync();
  await laptop.e.sync();
  await w.clock.pass(DAY);
  phone.set((s) => putPlan(dropPlan(s, maya.id), priya));
  phone.draw(key, null);
  await phone.e.sync();
  const [day] = await phone.e.days();
  await phone.e.goBack(day);
  assert.deepEqual([phone.names, phone.pics.get(key)], [["Maya", "Priya", "Theo"], p]);
  await laptop.e.sync();
  assert.deepEqual([laptop.names, laptop.pics.get(key)], [["Maya", "Priya", "Theo"], p]);
  await phone.e.forgetDays();
  assert.deepEqual(await phone.e.days(), []);
});

test("a server that hands back something else, or an old version as if it were new, changes nothing here", async () => {
  const { w, phone, laptop } = await signedIn();
  let first: string | null = null;
  const seen = w.sent.find((s) => s.method === "PUT" && s.path.endsWith("/book"))!;
  first = JSON.parse(seen.body).book as string;
  phone.set((s) => putPlan(s, priya));
  await phone.e.sync();
  const lie = async (body: object) => {
    const e = engine({ disk: laptop.disk, fetch: async () => Response.json(body), now: () => w.clock.now });
    await e.sync();
    return e.status().trouble;
  };
  assert.equal(await lie({ version: 9, book: first, missing: [] }), "locked");
  assert.equal(await lie({ version: 9, book: "AAAA", missing: [] }), "locked");
  assert.deepEqual(laptop.names, ["Maya", "Theo"]);
  await laptop.e.sync();
  assert.deepEqual(laptop.names, ["Maya", "Priya", "Theo"]);
});

test("a page older than the one that saved says to load it again, and writes nothing", async () => {
  const { w, phone, laptop } = await signedIn();
  const { keysOf, lockJson } = await import("./lock");
  const keys = await keysOf(phone.saved()!.master);
  const { version, base } = phone.saved()!;
  await w.fetch("/api/keep/book", { method: "PUT", headers: { authorization: `Bearer ${keys.token}` }, body: JSON.stringify({ was: version, pictures: [], book: await lockJson(keys.book, "book", { ...base, v: 2, n: version! + 1 }) }) });
  laptop.set((s) => putPlan(s, priya));
  await laptop.e.sync();
  assert.equal(laptop.e.status().trouble, "newer");
  assert.ok(laptop.names.includes("Priya"));
});

test("a ball tapped while a round is on its way is kept, and saved by the next", async () => {
  const { w, phone, laptop } = await signedIn();
  const real = w.fetch;
  let tapped = 0;
  const e = engine({
    disk: phone.disk, now: () => w.clock.now,
    fetch: async (path, init) => {
      const got = await real(path, init);
      if (init.method === "PUT" && tapped < 3) {
        tapped += 1;
        phone.set((s) => putPlan(s, addCount(planOf(s, maya.id)!, count(tapped))));
        e.touch();
      }
      return got;
    },
  });
  phone.set((s) => putPlan(s, priya));
  await e.sync();
  assert.equal(planOf(phone.store, maya.id)!.counts.length, maya.counts.length + 3);
  await laptop.e.sync();
  assert.equal(planOf(laptop.store, maya.id)!.counts.length, maya.counts.length + 3);
});

test("three devices, bad signal, and everything happening at once: all three end the same, with every count", async () => {
  let seed = 11;
  const r = (n: number) => (seed = (seed * 1103515245 + 12345) % 2147483648) % n;
  for (let round = 0; round < 12; round += 1) {
    const { w, phone, laptop, secret } = await signedIn();
    const tablet = device(w);
    await tablet.e.join(await tablet.e.look(secret));
    const all = [phone, laptop, tablet];
    let made = 0;
    for (let step = 0; step < 40; step += 1) {
      w.down = r(4) === 0;
      w.deaf = r(6) === 0;
      const d = all[r(3)];
      const what = r(5);
      if (what < 2) d.set((s) => putPlan(s, addCount(planOf(s, r(2) ? maya.id : theo.id)!, count((made += 1)))));
      else if (what === 2) d.set((s) => ({ ...s, plans: s.plans.map((p) => (p.id === maya.id ? { ...p, cue: `Cue ${step}` } : p)) }));
      else if (what === 3) d.draw(`s:${maya.id}:${r(2) ? "before" : "after"}`, random(40));
      if (r(2)) await d.e.sync();
      if (r(5) === 0) await Promise.all(all.map((x) => x.e.sync()));
      await w.clock.pass(61_000);
    }
    w.down = w.deaf = false;
    for (let i = 0; i < 3; i += 1) for (const d of all) await d.e.sync();
    const [a, ...others] = all;
    assert.equal(a.store.plans.reduce((n, p) => n + p.counts.length, 0), maya.counts.length + theo.counts.length + made, `round ${round}`);
    for (const d of others) {
      assert.deepEqual(d.store, a.store, `round ${round}`);
      assert.deepEqual([...d.pics].sort(), [...a.pics].sort(), `pictures, round ${round}`);
    }
  }
});
