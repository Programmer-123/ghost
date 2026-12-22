import assert from "node:assert/strict";
import { test } from "node:test";
import { addCount, dropCount, dropPlan, joined, parseStore, planOf, putPlan, putTeam, stamp, type Count, type Plan, type Store, type Team } from "../coach/plan";
import { samplePlans } from "../coach/sample";
import type { Touched } from "../coach/touched";
import { fakeStore } from "../../site/keep/fake.mjs";
import { keep } from "../../site/keep/keep.mjs";

import { ME } from "./book";
import { engine, type Disk, type Saved } from "./engine";
import { FIELDS } from "./fields";
import { takeLetters } from "./letters";
import { random, readSecret, toText } from "./lock";
import { sendLetter, setDue, writeLetter, type Posted } from "./posting";

const NOW = stamp(1_797_000_000_000);
const DAY = 86_400_000;
const people = samplePlans(NOW, "Sam").map((p, i) => ({ ...p, sample: undefined, id: `player0${i}`, player: ["Maya", "Theo", "Priya", "Ali", "Jo"][i] ?? `P${i}` })) as Plan[];
const [maya, theo, priya] = people;
const count = (min: number, hit = 9): Count => ({ at: NOW + min * 60_000, kind: "practice", hit, of: 20 });

/** The server, and what is wrong with it now. `sent` is every request that reached it. `posting` = players' counts come
 *  in by themselves. */
function world({ posting = false } = {}) {
  const fake = fakeStore(NOW);
  const w = { ...fake, posting, sent: [] as { method: string; path: string; body: string; token: string }[], down: false, /** Answers are lost after the server has done as it was asked. */ deaf: false };
  const fetch = async (path: string, init: RequestInit): Promise<Response> => {
    if (w.down) throw new TypeError("Failed to fetch");
    w.sent.push({ method: init.method!, path, token: new Headers(init.headers).get("authorization") ?? "", body: typeof init.body === "string" ? init.body : init.body ? Buffer.from(init.body as Uint8Array).toString("latin1") : "" });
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
    pictureKeys: (id) => (id === ME ? [PHOTO] : [`s:${id}:before`, `s:${id}:after`, `b:${id}:before`]),
    picture: async (k) => pics.get(k) ?? null,
    putPicture: async (k, p, changed) => {
      pics.set(k, p);
      if (changed) touched[k] = tick += 1;
    },
    dropPicture: async (k) => void pics.delete(k),
    take(letters) {
      const was = parseStore(raw);
      const { store, keep } = takeLetters(was, letters);
      if (store !== was) raw = JSON.stringify(store);
      return { changed: store !== was, keep };
    },
    address: (a) => void (d.address = a),
  };
  const e = engine({ disk, fetch: w.fetch, posting: w.posting, now: () => w.clock.now });
  const d = {
    e, pics, disk,
    address: null as string | null,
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

const PHOTO = "m:me:photo";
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
  assert.deepEqual(phone.e.status(), { signed: true, busy: false, owed: false, at: NOW, trouble: null, pictures: 0, spare: null, shutting: false });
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

test("the coach's number, booking page and photo reach the laptop, and go from both when they're taken off", async () => {
  const w = world();
  const by = { line: "Head coach", phone: "447700900123", book: "https://club.example/lessons" };
  const phone = device(w, { ...both, by, was: ["Sammy"] });
  const face = random(40);
  phone.pics.set(PHOTO, face); // from before they signed in
  const secret = random(32);
  await phone.e.start("passkey", secret);
  const laptop = device(w);
  await laptop.e.join(await laptop.e.look(secret));
  await laptop.e.sync();
  assert.deepEqual([laptop.store.by, laptop.store.was, laptop.pics.get(PHOTO)], [by, ["Sammy"], face]);
  const sent = w.sent.map((s) => s.body).join("\n");
  for (const word of ["447700900123", "club.example", "Head coach", "Sammy"]) assert.ok(!sent.includes(word), word);

  const badge = random(40);
  laptop.set((s) => ({ ...s, by: { ...by, phone: "447700900456" } }));
  laptop.draw(PHOTO, badge);
  phone.set((s) => ({ ...s, by: { ...by, line: "Coach" } }));
  for (const d of [laptop, phone, laptop]) await d.e.sync();
  for (const d of [phone, laptop]) assert.deepEqual([d.store.by, d.pics.get(PHOTO)], [{ ...by, line: "Coach", phone: "447700900456" }, badge]);

  phone.set((s) => ({ ...s, coach: "", by: undefined, was: undefined }));
  phone.draw(PHOTO, null);
  for (const d of [phone, laptop]) await d.e.sync();
  for (const d of [phone, laptop]) assert.deepEqual([d.store.coach, d.store.by, d.store.was, d.pics.has(PHOTO)], ["", undefined, undefined, false]);
  assert.deepEqual(laptop.names, ["Maya", "Theo"]);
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

test("a first save with no signal is never called saved, and finishes by itself with the same passkey", async () => {
  const w = world();
  const phone = device(w, both);
  const secret = random(32);
  w.down = true;
  await phone.e.start("passkey", secret);
  assert.deepEqual([phone.e.status().trouble, phone.e.status().owed, phone.e.status().at, phone.names], ["offline", true, null, ["Maya", "Theo"]]);
  w.down = false;
  await phone.e.sync();
  assert.deepEqual([phone.e.status().trouble, phone.e.status().owed, phone.e.status().at], [null, false, NOW]);
  const laptop = device(w);
  await laptop.e.join(await laptop.e.look(secret));
  assert.deepEqual(laptop.names, ["Maya", "Theo"]);
});

test("a first save whose answer is lost, with players changed since, makes one box and not two", async () => {
  const w = world();
  const phone = device(w, both);
  const secret = random(32);
  w.deaf = true;
  await phone.e.start("passkey", secret);
  assert.equal(phone.e.status().at, null);
  w.deaf = false;
  phone.set((s) => putPlan(dropPlan(s, theo.id), priya));
  await phone.e.sync();
  const laptop = device(w);
  await laptop.e.join(await laptop.e.look(secret));
  for (const d of [phone, laptop]) assert.deepEqual(d.names, ["Maya", "Priya"]);
  assert.equal(new Set(w.sent.filter((s) => s.path.endsWith("/book")).map((s) => s.token)).size, 1);
});

test("nothing is called saved until something would open it on another phone", async () => {
  const w = world();
  const phone = device(w, both);
  const secret = random(32);
  let cut = true;
  const fetch: typeof w.fetch = (path, init) => (cut && path.includes("doors/") ? Promise.reject(new TypeError("Failed to fetch")) : w.fetch(path, init));
  const e = engine({ disk: phone.disk, fetch, now: () => w.clock.now });
  await e.start("passkey", secret);
  assert.deepEqual([e.status().trouble, e.status().owed, e.status().at], ["offline", true, null]);
  await assert.rejects(device(w).e.look(secret), { why: "gone" });
  await assert.rejects(e.leave(async () => assert.fail("it would be lost")), { why: "offline" });
  cut = false;
  await phone.e.sync(); // the page was closed, and opened again later
  assert.deepEqual([phone.e.status().trouble, phone.e.status().owed, phone.e.status().at], [null, false, NOW]);
  await device(w).e.look(secret);
});

test("a spare key is shown again until they say they've kept it", async () => {
  const w = world();
  const phone = device(w, both);
  const secret = random(32);
  await phone.e.start("spare", secret);
  const again = engine({ disk: phone.disk, fetch: w.fetch, now: () => w.clock.now });
  await again.sync();
  assert.equal(again.status().spare, toText(secret));
  await again.kept();
  await phone.e.sync();
  assert.deepEqual([again.status().spare, phone.e.status().spare, phone.saved()!.spare], [null, null, undefined]);
});

test("signing in never takes a player off either device, whatever was tidied away before", async () => {
  const { w, phone, laptop, secret } = await signedIn();
  await laptop.e.leave(async () => laptop.clear(true));
  phone.set((s) => putPlan(dropPlan(s, theo.id), addCount(planOf(s, maya.id)!, count(1))));
  await phone.e.sync();
  const old = device(w, both); // a copy brought to this one months ago, and Maya removed there since
  old.set((s) => dropPlan(s, maya.id));
  await old.e.join(await old.e.look(secret));
  await phone.e.sync();
  for (const d of [phone, old]) assert.deepEqual([d.names, planOf(d.store, maya.id)!.counts.length], [["Maya", "Theo"], maya.counts.length + 1]);
  old.set((s) => dropPlan(s, maya.id)); // from here on, removed is removed
  await old.e.sync();
  await phone.e.sync();
  assert.deepEqual([old.names, phone.names], [["Theo"], ["Theo"]]);
});

test("a player removed, with the answer lost, then brought back before the next round, stays", async () => {
  const { w, phone, laptop } = await signedIn();
  const was = phone.store;
  w.deaf = true;
  phone.set((s) => dropPlan(s, maya.id));
  await phone.e.sync();
  w.deaf = false;
  phone.set(() => ({ ...was, plans: was.plans.map((p) => (p.id === maya.id ? addCount(p, count(1)) : p)) }));
  await phone.e.sync();
  await laptop.e.sync();
  for (const d of [phone, laptop]) assert.deepEqual([d.names, planOf(d.store, maya.id)!.counts.length], [["Maya", "Theo"], maya.counts.length + 1]);
});

test("pictures from before signing in stay, though the first save doesn't get through or somebody else's is first", async () => {
  for (const what of ["lost", "clash"]) {
    const { w, phone, secret } = await signedIn();
    const [key, p] = [`s:${priya.id}:before`, random(300)];
    const tablet = device(w, { plans: [priya] });
    tablet.pics.set(key, p);
    let once = true;
    const fetch: typeof w.fetch = async (path, init) => {
      if (init.method !== "PUT" || !once) return w.fetch(path, init);
      once = false;
      if (what === "lost") throw new TypeError("Failed to fetch");
      phone.set((s) => putPlan(s, addCount(planOf(s, maya.id)!, count(1))));
      await phone.e.sync();
      return w.fetch(path, init);
    };
    const e = engine({ disk: tablet.disk, fetch, now: () => w.clock.now });
    await e.join(await e.look(secret));
    await e.sync();
    await phone.e.sync();
    assert.deepEqual([tablet.pics.get(key), phone.pics.get(key)], [p, p], what);
  }
});

test("a picture stored before its player waits for them", async () => {
  const { phone, laptop } = await signedIn();
  const [key, p] = [`s:${priya.id}:before`, random(300)];
  phone.draw(key, p);
  await phone.e.sync(); // while a copy is still being brought back
  assert.deepEqual(phone.pics.get(key), p);
  phone.set((s) => putPlan(s, priya));
  await phone.e.sync();
  await laptop.e.sync();
  assert.deepEqual([phone.pics.get(key), laptop.pics.get(key)], [p, p]);
});

test("shutting the other devices out: they get nothing more, no old key opens it, and nothing is lost", async () => {
  const { w, phone, laptop, secret } = await signedIn();
  const [key, p] = [`s:${maya.id}:before`, random(300)];
  phone.draw(key, p);
  const spare = readSecret(await phone.e.newSecret("spare"))!;
  await phone.e.shutOut("passkey", secret);
  assert.deepEqual([phone.e.status().trouble, phone.e.status().shutting, phone.e.status().owed], [null, false, false]);
  phone.set((s) => putPlan(s, priya));
  await phone.e.sync();
  await laptop.e.sync();
  assert.deepEqual([laptop.e.status().trouble, laptop.names], ["gone", ["Maya", "Theo"]]);
  await assert.rejects(laptop.e.newSecret("device"), { why: "gone" });
  await assert.rejects(device(w).e.look(spare), { why: "gone" });
  await laptop.e.erase(); // whoever has it can only delete what isn't there any more
  await laptop.e.join(await laptop.e.look(secret)); // and their own laptop signs in again, with the same passkey
  await laptop.e.sync();
  assert.deepEqual([laptop.names, laptop.pics.get(key)], [["Maya", "Priya", "Theo"], p]);
  assert.deepEqual((await phone.e.ways()).map((x) => x.kind), ["passkey"]);
});

test("shutting out that is cut off anywhere is finished later, and the passkey opens it all the way through", async () => {
  for (let stop = 1; stop < 9; stop += 1) {
    const { w, phone, secret } = await signedIn();
    phone.draw(`s:${maya.id}:before`, random(300));
    await phone.e.sync();
    let left = stop;
    const fetch: typeof w.fetch = async (path, init) => {
      if ((left -= 1) < 0) throw new TypeError("Failed to fetch");
      const got = await w.fetch(path, init);
      if (!left) throw new TypeError("Failed to fetch"); // done, and the answer lost
      return got;
    };
    const e = engine({ disk: phone.disk, fetch, now: () => w.clock.now });
    await e.shutOut("passkey", secret).catch(() => {});
    const other = device(w);
    await other.e.join(await other.e.look(secret));
    assert.deepEqual(other.names, ["Maya", "Theo"], `cut off after ${stop}`);
    await phone.e.sync();
    assert.deepEqual([phone.e.status().trouble, phone.e.status().owed, phone.e.status().shutting], [null, false, false], `cut off after ${stop}`);
    const last = device(w);
    await last.e.join(await last.e.look(secret));
    await last.e.sync();
    assert.deepEqual([last.names, last.pics.size], [["Maya", "Theo"], 1], `cut off after ${stop}`);
  }
});

test("too many pictures never stop a count being saved, and aren't sent again and again", async () => {
  const { w, phone, laptop } = await signedIn();
  const real = w.fetch;
  let sent = 0;
  const e = engine({ disk: phone.disk, now: () => w.clock.now, fetch: async (path, init) => (init.method === "PUT" && path.includes("pictures/") ? ((sent += 1), Response.json({ error: "soon" }, { status: 507 })) : real(path, init)) });
  for (const slot of ["before", "after"]) phone.draw(`s:${maya.id}:${slot}`, random(300));
  phone.set((s) => putPlan(s, priya));
  await e.sync();
  await e.sync();
  assert.deepEqual([e.status().trouble, e.status().owed, sent], ["soon", false, 1]);
  await laptop.e.sync();
  assert.ok(laptop.names.includes("Priya"));
  await w.clock.pass(2 * 3_600_000);
  await e.sync();
  assert.equal(sent, 2);
});

test("bringing back an earlier day says when their pictures didn't come, and a second try gets them", async () => {
  const { w, phone } = await signedIn();
  const [key, p] = [`s:${maya.id}:before`, random(300)];
  phone.draw(key, p);
  await phone.e.sync();
  await w.clock.pass(20 * DAY); // and after a long break there is still a day to go back to
  phone.set((s) => dropPlan(s, maya.id));
  phone.draw(key, null);
  await phone.e.sync();
  let cut = true;
  const e = engine({ disk: phone.disk, now: () => w.clock.now, fetch: (path, init) => (cut && path.includes("pictures/") ? Promise.reject(new TypeError("Failed to fetch")) : w.fetch(path, init)) });
  const [day] = await e.days();
  assert.equal(await e.goBack(day), 1);
  assert.deepEqual([phone.names, phone.pics.has(key)], [["Maya", "Theo"], false]);
  cut = false;
  assert.equal(await e.goBack(day), 0);
  assert.deepEqual(phone.pics.get(key), p);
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

// ---- a player's counts coming in by themselves

/** A player's phone, with the plan their coach sent, and its counts since. */
function player(w: ReturnType<typeof world>, plan: Plan) {
  let posted: Posted = {};
  const d = {
    plan,
    async counts(...cs: Count[]) {
      d.plan = cs.reduce(addCount, d.plan);
      posted = setDue(posted, plan.id, cs);
      return sendLetter(w.fetch, await writeLetter(w.fetch, posted, d.plan));
    },
  };
  return d;
}
const letterbox = (w: ReturnType<typeof world>, address: string) => w.storage("post", address)!.db.prepare("SELECT COUNT(*) AS n FROM letter").get()!.n;
const countsOf = (d: ReturnType<typeof device>, id: string) => planOf(d.store, id)?.counts.length;
async function posting() {
  const got = await signedIn(world({ posting: true }));
  await got.phone.e.sync(); // signing in answers as soon as the players are there, and this comes after
  await got.laptop.e.sync();
  const address = got.phone.address!;
  assert.match(address, /^[\w-]{22}$/);
  return { ...got, address, theirs: player(got.w, { ...maya, post: address }) };
}

test("a player's count reaches every device of the coach's by itself, once", async () => {
  const { w, phone, laptop, address, theirs } = await posting();
  assert.equal(laptop.address, address, "both devices send players to the same letterbox");
  assert.deepEqual(await theirs.counts(count(1)), { away: false });
  await laptop.e.sync();
  assert.equal(countsOf(laptop, maya.id), maya.counts.length + 1);
  assert.deepEqual([laptop.e.status().owed, laptop.e.status().trouble, letterbox(w, address)], [false, null, 0]);
  await phone.e.sync();
  assert.deepEqual([countsOf(phone, maya.id), planOf(phone.store, maya.id)!.news], [maya.counts.length + 1, 1]);
  await theirs.counts(count(2));
  await Promise.all([phone.e.sync(), laptop.e.sync()]);
  await phone.e.sync();
  await laptop.e.sync();
  assert.deepEqual([countsOf(phone, maya.id), planOf(phone.store, maya.id)!.news, letterbox(w, address)], [maya.counts.length + 2, 2, 0]);
  assert.deepEqual(phone.store, laptop.store);
  assert.ok(!JSON.stringify(phone.store).includes(address), "the address goes in links, not in the list");
});

test("a letter stays until what was in it is saved, wherever it is cut off", async () => {
  for (let stop = 0; stop < 7; stop += 1) {
    const { w, phone, address, theirs, secret } = await posting();
    await phone.e.sync();
    await theirs.counts(count(1));
    let left = stop;
    const fetch: typeof w.fetch = async (path, init) => {
      if ((left -= 1) < 0) throw new TypeError("Failed to fetch");
      const got = await w.fetch(path, init);
      if (!left) throw new TypeError("Failed to fetch");
      return got;
    };
    await engine({ disk: phone.disk, fetch, posting: true, now: () => w.clock.now }).sync();
    phone.clear(true); // and that phone is never seen again
    const other = device(w);
    await other.e.join(await other.e.look(secret));
    await other.e.sync();
    assert.deepEqual([countsOf(other, maya.id), letterbox(w, address), other.e.status().trouble], [maya.counts.length + 1, 0, null], `cut off after ${stop}`);
  }
});

test("nothing a player sends can be read on the way, or says whose it is", async () => {
  const { w, theirs } = await posting();
  w.sent.length = 0;
  await theirs.counts(count(1));
  assert.ok(w.sent.length >= 2);
  for (const s of w.sent) {
    assert.equal(s.token, "");
    for (const word of ["Maya", "Sam", maya.id]) assert.ok(!`${s.path} ${s.body}`.includes(word), word);
  }
});

test("a player only another of the coach's devices knows waits for it", async () => {
  const { w, phone, laptop, address } = await posting();
  laptop.set((s) => putPlan(s, priya)); // and sent the link, before this was saved
  await player(w, { ...priya, post: address }).counts(count(1));
  await phone.e.sync();
  assert.deepEqual([countsOf(phone, priya.id), letterbox(w, address)], [undefined, 1]);
  await laptop.e.sync();
  await phone.e.sync();
  assert.deepEqual([countsOf(phone, priya.id), letterbox(w, address)], [priya.counts.length + 1, 0]);
});

test("nobody the coach hasn't got is let in, and their letters don't pile up", async () => {
  const { w, phone, address } = await posting();
  await player(w, { ...priya, id: "stranger", post: address }).counts(count(1));
  await phone.e.sync();
  assert.deepEqual([phone.names, letterbox(w, address)], [["Maya", "Theo"], 1]);
  w.clock.now += 15 * DAY;
  await phone.e.sync(); // it has looked at this one, and nobody new has been added since
  await engine({ disk: phone.disk, fetch: w.fetch, posting: true, now: () => w.clock.now }).sync(); // the page opened afresh
  assert.deepEqual([phone.names, letterbox(w, address)], [["Maya", "Theo"], 0]);
});

test("a player the coach removed, and a count they took out, stay gone", async () => {
  const { w, phone, laptop, address, theirs } = await posting();
  await theirs.counts(count(1));
  await phone.e.sync();
  phone.set((s) => putPlan(s, dropCount(planOf(s, maya.id)!, count(1))));
  await phone.e.sync();
  await theirs.counts(count(2)); // that phone still has the first, and a letter holds them all
  await laptop.e.sync();
  assert.deepEqual(planOf(laptop.store, maya.id)!.counts.slice(-1), [count(2)]);
  assert.equal(countsOf(laptop, maya.id), maya.counts.length + 1);
  laptop.set((s) => dropPlan(s, maya.id));
  await laptop.e.sync();
  await theirs.counts(count(3));
  await phone.e.sync();
  await laptop.e.sync();
  assert.deepEqual([phone.names, laptop.names, letterbox(w, address)], [["Theo"], ["Theo"], 0]);
});

test("somebody who joins by a team's link is on the coach's list as soon as they've counted", async () => {
  const { w, phone, laptop, address } = await posting();
  const team: Team = { ...maya, id: "team0001", player: "", counts: [], team: { id: "team0001", name: "First team" } };
  phone.set((s) => putTeam(s, team));
  await phone.e.sync();
  await player(w, joined({ ...team, post: address }, "Zoë", "left")).counts({ ...count(1), kind: "first" });
  await laptop.e.sync();
  await phone.e.sync();
  assert.deepEqual([laptop.names, phone.names], [["Maya", "Theo", "Zoë"], ["Maya", "Theo", "Zoë"]]);
});

test("the coach's own saving carries on while somebody stuffs their letterbox", async () => {
  const { w, phone, laptop, address } = await posting();
  const letters = w.storage("post", address)!.db.prepare("INSERT INTO letter (slot, body, at) VALUES (?, ?, ?)");
  for (let i = 0; i < 400; i += 1) letters.run(`junk${i}`, "B".repeat(200), NOW);
  phone.set((s) => putPlan(s, priya));
  await phone.e.sync();
  await laptop.e.sync();
  assert.deepEqual([laptop.names, phone.e.status().trouble, laptop.e.status().trouble], [["Maya", "Priya", "Theo"], null, null]);
  assert.equal(letterbox(w, address), 0, "what doesn't open is cleared away");
  for (let i = 0; i < 150; i += 1) await w.fetch(`/api/keep/post/${address}`, { method: "GET", headers: {} }); // too many in a minute
  phone.set((s) => dropPlan(s, priya.id));
  await phone.e.sync();
  await laptop.e.sync();
  assert.deepEqual([laptop.names, laptop.e.status().trouble], [["Maya", "Theo"], null]);
});

test("after shutting the others out, the links the coach has sent still work, and a lost phone can't look", async () => {
  let whole = false; // as far as doing it all in one go
  for (let stop = 1; !whole; stop += 1) {
    const { w, phone, laptop, address, theirs, secret } = await posting();
    await theirs.counts(count(1));
    let left = stop;
    const fetch: typeof w.fetch = async (path, init) => {
      if ((left -= 1) < 0) throw new TypeError("Failed to fetch");
      const got = await w.fetch(path, init);
      if (!left) throw new TypeError("Failed to fetch");
      return got;
    };
    await engine({ disk: phone.disk, fetch, posting: true, now: () => w.clock.now }).shutOut("passkey", secret).catch(() => {});
    whole = left > 0;
    await phone.e.sync();
    if (toText(phone.saved()!.master) === toText(laptop.saved()!.master)) await phone.e.shutOut("passkey", secret); // cut off before it began, so they tap it again
    assert.deepEqual([phone.e.status().trouble, phone.e.status().shutting], [null, false], `cut off after ${stop}`);
    await theirs.counts(count(2));
    await laptop.e.sync();
    assert.equal(laptop.e.status().trouble, "gone");
    assert.equal(letterbox(w, address), 1);
    await phone.e.sync();
    assert.deepEqual([phone.address, countsOf(phone, maya.id), letterbox(w, address)], [address, maya.counts.length + 2, 0], `cut off after ${stop}`);
    const tablet = device(w);
    await tablet.e.join(await tablet.e.look(secret));
    await tablet.e.sync();
    assert.equal(tablet.address, address);
    await theirs.counts(count(3));
    await tablet.e.sync();
    assert.equal(countsOf(tablet, maya.id), maya.counts.length + 3, `cut off after ${stop}`);
    if (whole) assert.ok(stop > 8, `${stop}`);
  }
});

test("when the coach deletes everything, the letterbox goes, and a player's phone is told so", async () => {
  const { w, phone, address, theirs } = await posting();
  await theirs.counts(count(1));
  await phone.e.erase();
  assert.equal(phone.address, null, "no new link sends counts there");
  assert.ok(w.storage("post", address)!.empty);
  await assert.rejects(theirs.counts(count(2)), { why: "gone" });
  assert.ok(w.storage("post", address)!.empty, "and asking doesn't make one");
});

test("signing out leaves the letterbox for the coach's other devices", async () => {
  const { phone, laptop, theirs } = await posting();
  await phone.e.leave(async () => {});
  assert.equal(phone.address, null);
  await theirs.counts(count(1));
  await laptop.e.sync();
  assert.equal(countsOf(laptop, maya.id), maya.counts.length + 1);
});

test("a site without letterboxes, or one where they fail, saves as before", async () => {
  const w = world({ posting: true });
  const real = w.fetch;
  for (const answer of [() => new Response("{}", { status: 404 }), () => new Response("<html>", { status: 200 }), () => new Response("{}", { status: 503 })]) {
    w.fetch = async (path, init) => (path.startsWith("/api/keep/post") ? answer() : real(path, init));
    const { phone, laptop } = await signedIn(w);
    phone.set((s) => putPlan(s, priya));
    await phone.e.sync();
    await laptop.e.sync();
    assert.deepEqual([laptop.names, phone.e.status().trouble, phone.e.status().owed, phone.address], [["Maya", "Priya", "Theo"], null, false, null]);
  }
});

test("a server that hands out another key gets no counts, and one that swaps the coach's is not believed", async () => {
  const { w, phone, address, theirs } = await posting();
  const { newBox } = await import("./letter");
  const { key } = await newBox();
  const real = w.fetch;
  w.fetch = async (path, init) => (path === `/api/keep/post/${address}` ? Response.json({ key }) : real(path, init));
  await assert.rejects(theirs.counts(count(1)), { why: "gone" });
  assert.equal(letterbox(w, address), 0);
  const fresh = world({ posting: true });
  const sound = fresh.fetch;
  fresh.fetch = async (path, init) => (path === "/api/keep/post" ? Response.json({ ...(await (await sound(path, init)).json()), key }) : sound(path, init));
  const other = device(fresh, both);
  await other.e.start("passkey", random(32));
  assert.deepEqual([other.address, other.e.status().trouble, phone.address], [null, null, address]);
});

test("players and coach at once, bad signal everywhere: every count arrives, once, on every device", async () => {
  let seed = 7;
  const r = (n: number) => (seed = (seed * 1103515245 + 12345) % 2147483648) % n;
  for (let round = 0; round < 12; round += 1) {
    const { w, phone, laptop, secret, address } = await posting();
    const tablet = device(w);
    await tablet.e.join(await tablet.e.look(secret));
    const all = [phone, laptop, tablet];
    const phones = [player(w, { ...maya, post: address }), player(w, { ...theo, post: address })];
    let made = 0;
    for (let step = 0; step < 40; step += 1) {
      w.down = r(4) === 0;
      w.deaf = r(6) === 0;
      const what = r(6);
      if (what < 3) await phones[r(2)].counts(count((made += 1))).catch(() => {});
      else if (what === 3) all[r(3)].set((s) => ({ ...s, plans: s.plans.map((p) => (p.id === maya.id ? { ...p, cue: `Cue ${step}` } : p)) }));
      else if (what === 4) all[r(3)].set((s) => putPlan(s, addCount(planOf(s, r(2) ? maya.id : theo.id)!, count((made += 1), 3))));
      if (r(2)) await all[r(3)].e.sync();
      if (r(5) === 0) await Promise.all(all.map((x) => x.e.sync()));
      await w.clock.pass(61_000);
    }
    w.down = w.deaf = false;
    for (const p of phones) await p.counts(); // the page tries again by itself until it has gone
    for (let i = 0; i < 3; i += 1) for (const d of all) await d.e.sync();
    assert.equal(phone.store.plans.reduce((n, p) => n + p.counts.length, 0), maya.counts.length + theo.counts.length + made, `round ${round}`);
    for (const d of all) assert.deepEqual(d.store, phone.store, `round ${round}`);
    assert.equal(letterbox(w, address), 0, `round ${round}`);
  }
});
