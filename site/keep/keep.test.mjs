// node --test site/keep/keep.test.mjs (Node 22.5 or newer, for its SQLite)

import assert from "node:assert/strict";
import { test } from "node:test";
import { DAY, KEPT_DAYS, LIMITS, OLD_DAYS } from "./book.mjs";
import { fakeStore } from "./fake.mjs";
import { NEW } from "./gate.mjs";
import { keep, nameOf, storeOf, who } from "./keep.mjs";

const token = (c) => c.repeat(43);
const picture = (c) => c.repeat(22);
const MINUTE = 60_000;

/** One device: `ask(method, path, body)` answers with the status and what came back. */
function device(store, who, { ip = "1.1.1.1", headers = {} } = {}) {
  return async (method, path, body) => {
    const binary = body instanceof Uint8Array;
    const got = await keep(
      new Request(`https://getregroove.com/api/keep/${path}`, {
        method,
        headers: { "cf-connecting-ip": ip, ...(who ? { authorization: `Bearer ${who}` } : {}), ...headers },
        body: body === undefined ? undefined : binary ? body : JSON.stringify(body),
      }),
      () => store,
    );
    assert.equal(got.headers.get("cache-control"), "no-store");
    const type = got.headers.get("content-type");
    return { status: got.status, ...(type === "application/json" ? await got.json() : { bytes: new Uint8Array(await got.arrayBuffer()) }) };
  };
}
const fresh = async (opts) => {
  const fake = fakeStore();
  const coach = device(fake.store, token("a"), opts);
  assert.deepEqual(await coach("PUT", "book", { was: null, book: "one", pictures: [] }), { status: 200, version: 1, missing: [] });
  return { ...fake, coach };
};

test("a site that isn't set up to keep anything says so", async () => {
  const ask = device(null, token("a"));
  assert.deepEqual(await ask("GET", "book"), { status: 404, error: "off" });
  assert.equal(storeOf({}), null);
});

test("what one device saves, another with the same key reads, and nobody else", async () => {
  const { store, coach } = await fresh();
  assert.deepEqual(await device(store, token("a"))("GET", "book"), { status: 200, version: 1, book: "one", missing: [] });
  assert.deepEqual(await coach("GET", "book?since=1"), { status: 200, version: 1, missing: [] });
  assert.equal((await device(store, token("b"))("GET", "book")).status, 404);
  assert.equal((await device(store, null)("GET", "book")).status, 401);
  assert.equal((await device(store, "short")("GET", "book")).status, 401);
});

test("only our own page can ask", async () => {
  const { store } = await fresh();
  assert.equal((await device(store, token("a"), { headers: { "sec-fetch-site": "cross-site" } })("GET", "book")).status, 403);
  assert.equal((await device(store, token("a"), { headers: { "sec-fetch-site": "same-origin" } })("GET", "book")).status, 200);
});

test("a save made from an older version is refused, and nothing is lost", async () => {
  const { coach } = await fresh();
  assert.equal((await coach("PUT", "book", { was: 1, book: "two", pictures: [] })).version, 2);
  assert.deepEqual(await coach("PUT", "book", { was: 1, book: "late", pictures: [] }), { status: 409, error: "clash", version: 2 });
  assert.deepEqual(await coach("PUT", "book", { was: null, book: "new", pictures: [] }), { status: 409, error: "clash", version: 2 });
  assert.equal((await coach("GET", "book")).book, "two");
});

test("of two saves at the same moment, one wins", async () => {
  const { coach } = await fresh();
  const both = await Promise.all(["x", "y"].map((book) => coach("PUT", "book", { was: 1, book, pictures: [] })));
  assert.deepEqual(both.map((b) => b.status).sort(), [200, 409]);
});

test("a save to a box that was cleared doesn't bring it back", async () => {
  const { coach, storage } = await fresh();
  assert.equal((await coach("DELETE", "book")).status, 200);
  assert.deepEqual(await coach("PUT", "book", { was: 1, book: "two", pictures: [] }), { status: 404, error: "gone" });
  assert.ok(storage("book", await nameOf(token("a"))).empty);
});

test("looking for a box, a day or a door that isn't there writes nothing down", async () => {
  const { store, storage } = fakeStore();
  const ask = device(store, token("z"));
  for (const [method, path, body] of [["GET", "book"], ["GET", "days"], ["DELETE", "days"], ["GET", "days/3"], ["GET", "doors"], ["GET", "door"], ["DELETE", `doors/${"0".repeat(64)}`], ["GET", `pictures/${picture("p")}`], ["PUT", `pictures/${picture("p")}`, new Uint8Array(3)]]) {
    assert.equal((await ask(method, path, body)).status, 404, `${method} ${path}`);
  }
  const name = await nameOf(token("z"));
  assert.ok(storage("book", name).empty);
  assert.ok(storage("door", name).empty);
});

test("pictures: told what's missing, kept once, and read back the same", async () => {
  const { store, coach } = await fresh();
  const [p, q] = [picture("p"), picture("q")];
  assert.deepEqual((await coach("PUT", "book", { was: 1, book: "two", pictures: [p, q] })).missing, [p, q]);
  const bytes = new Uint8Array([0, 1, 2, 255]);
  assert.equal((await coach("PUT", `pictures/${p}`, bytes)).status, 200);
  assert.deepEqual((await coach("GET", "book?since=2")).missing, [q]);
  assert.equal((await coach("PUT", `pictures/${p}`, new Uint8Array([9]))).status, 200); // already there, and not replaced
  assert.deepEqual((await device(store, token("a"))("GET", `pictures/${p}`)).bytes, bytes);
  assert.equal((await device(store, token("b"))("GET", `pictures/${p}`)).status, 404);
  assert.equal((await coach("PUT", `pictures/${q}`, bytes)).status, 200);
  assert.deepEqual((await coach("GET", "book?since=2")).missing, []);
});

test("a picture nothing points to any more goes after two weeks, and not if it comes back", async () => {
  const { coach, clock } = await fresh();
  const [p, q] = [picture("p"), picture("q")];
  await coach("PUT", "book", { was: 1, book: "two", pictures: [p, q] });
  for (const id of [p, q]) await coach("PUT", `pictures/${id}`, new Uint8Array([1]));
  await coach("PUT", "book", { was: 2, book: "three", pictures: [] });
  await clock.pass(2 * DAY);
  assert.deepEqual((await coach("PUT", "book", { was: 3, book: "four", pictures: [q] })).missing, []);
  await clock.pass((OLD_DAYS - 1) * DAY);
  assert.equal((await coach("GET", `pictures/${p}`)).status, 404);
  assert.equal((await coach("GET", `pictures/${q}`)).status, 200);
});

test("each day's last version is kept for two weeks", async () => {
  const { coach, clock } = await fresh();
  await coach("PUT", "book", { was: 1, book: "monday", pictures: [] });
  await clock.pass(DAY);
  await coach("PUT", "book", { was: 2, book: "tuesday-a", pictures: [] });
  await coach("PUT", "book", { was: 3, book: "tuesday-b", pictures: [] });
  await clock.pass(3 * DAY);
  await coach("PUT", "book", { was: 4, book: "friday", pictures: [] });
  const { days } = await coach("GET", "days");
  assert.equal(days.length, 2);
  assert.equal(days[0], Math.floor(clock.now / DAY) - 1); // what there was on Thursday night was Tuesday's
  assert.equal((await coach("GET", `days/${days[0]}`)).book, "tuesday-b");
  assert.equal((await coach("GET", `days/${days[1]}`)).book, "monday");
  await clock.pass(OLD_DAYS * DAY);
  assert.deepEqual((await coach("GET", "days")).days, []); // with nobody saving: the alarm did it
  assert.equal((await coach("GET", "book")).book, "friday");
  await clock.pass(20 * DAY);
  await coach("PUT", "book", { was: 5, book: "after-a-long-break", pictures: [] });
  assert.equal((await coach("GET", `days/${(await coach("GET", "days")).days[0]}`)).book, "friday");
});

test("earlier versions can be cleared at once, with the pictures only they had", async () => {
  const { coach, clock } = await fresh();
  const [p, q] = [picture("p"), picture("q")];
  await coach("PUT", "book", { was: 1, book: "two", pictures: [p, q] });
  for (const id of [p, q]) await coach("PUT", `pictures/${id}`, new Uint8Array([1]));
  await clock.pass(DAY);
  await coach("PUT", "book", { was: 2, book: "three", pictures: [q] });
  assert.equal((await coach("DELETE", "days")).status, 200);
  assert.deepEqual((await coach("GET", "days")).days, []);
  assert.equal((await coach("GET", `pictures/${p}`)).status, 404);
  assert.equal((await coach("GET", `pictures/${q}`)).status, 200);
  assert.equal((await coach("GET", "book")).book, "three");
});

test("a box nobody opens for two years clears itself and its doors; opening it is enough to keep it", async () => {
  const { store, coach, clock, storage } = await fresh();
  const secret = token("s");
  await coach("PUT", `doors/${await nameOf(secret)}`, { body: "locked", kind: "passkey" });
  await clock.pass((KEPT_DAYS - 10) * DAY);
  assert.equal((await coach("GET", "book")).status, 200);
  await clock.pass((KEPT_DAYS - 10) * DAY);
  assert.equal((await coach("GET", "book")).status, 200);
  await clock.pass((KEPT_DAYS + 10) * DAY);
  assert.ok(storage("book", await nameOf(token("a"))).empty);
  assert.equal((await device(store, secret)("GET", "door")).status, 404);
});

test("a way in opens with its own secret, any number of times, until it is closed", async () => {
  const { store, coach } = await fresh();
  const secret = token("s");
  const name = await nameOf(secret);
  assert.equal((await coach("PUT", `doors/${name}`, { body: "locked", kind: "passkey" })).status, 200);
  for (let i = 0; i < 2; i += 1) assert.deepEqual(await device(store, secret)("GET", "door"), { status: 200, body: "locked" });
  assert.deepEqual((await coach("GET", "doors")).doors.map((d) => [d.name, d.kind]), [[name, "passkey"]]);
  assert.equal((await device(store, token("t"))("GET", "door")).status, 404);
  assert.deepEqual(await coach("DELETE", `doors/${name}`), { status: 409, error: "last" }); // or nobody could open the box again
  assert.equal((await coach("PUT", `doors/${await nameOf(token("t"))}`, { body: "locked", kind: "spare" })).status, 200);
  assert.equal((await coach("DELETE", `doors/${name}`)).status, 200);
  assert.equal((await device(store, secret)("GET", "door")).status, 404);
  assert.deepEqual((await coach("GET", "doors")).doors.map((d) => d.kind), ["spare"]);
});

test("a ten-minute link opens once, and not after ten minutes", async () => {
  const { store, coach, clock, storage } = await fresh();
  const [once, late] = [token("s"), token("t")];
  for (const s of [once, late]) assert.equal((await coach("PUT", `doors/${await nameOf(s)}`, { body: "locked", kind: "device", minutes: 10 })).status, 200);
  assert.deepEqual((await coach("GET", "doors")).doors, []); // not a way in that lasts
  assert.equal((await device(store, once)("GET", "door")).status, 200);
  assert.equal((await device(store, once)("GET", "door")).status, 404);
  await clock.pass(11 * MINUTE);
  assert.equal((await device(store, late)("GET", "door")).status, 404);
  assert.ok(storage("door", await nameOf(late)).empty);
});

test("nobody can take over or close somebody else's way in", async () => {
  const { store, coach } = await fresh();
  const other = device(store, token("b"));
  await other("PUT", "book", { was: null, book: "theirs", pictures: [] });
  const secret = token("s");
  const name = await nameOf(secret);
  await coach("PUT", `doors/${name}`, { body: "mine", kind: "spare" });
  assert.equal((await other("PUT", `doors/${name}`, { body: "theirs", kind: "spare" })).status, 409);
  await other("DELETE", `doors/${name}`);
  await other("DELETE", "book");
  assert.equal((await device(store, secret)("GET", "door")).body, "mine");
});

test("clearing the box closes every way in", async () => {
  const { store, coach } = await fresh();
  const secrets = [token("s"), token("t")];
  await coach("PUT", `doors/${await nameOf(secrets[0])}`, { body: "locked", kind: "passkey" });
  await coach("PUT", `doors/${await nameOf(secrets[1])}`, { body: "locked", kind: "device", minutes: 10 });
  await coach("DELETE", "book");
  for (const s of secrets) assert.equal((await device(store, s)("GET", "door")).status, 404);
});

test("what doesn't look right is refused", async () => {
  const { coach } = await fresh();
  const name = "0".repeat(64);
  const bad = [
    ["PUT", "book", { was: 1, book: "not base64!", pictures: [] }],
    ["PUT", "book", { was: 1, book: "", pictures: [] }],
    ["PUT", "book", { was: 0, book: "x", pictures: [] }],
    ["PUT", "book", { was: 1, book: "x", pictures: ["../.."] }],
    ["PUT", "book", { was: 1, book: "x", pictures: Array(LIMITS.named + 1).fill(picture("p")) }],
    ["PUT", `pictures/${picture("p")}`, new Uint8Array(0)],
    ["PUT", `doors/${name}`, { body: "x", kind: "back" }],
    ["PUT", `doors/${name}`, { body: "x", kind: "device" }],
    ["PUT", `doors/${name}`, { body: "x", kind: "spare", minutes: 5 }],
    ["PUT", `doors/${name}`, { body: "x", kind: "device", minutes: 6000 }],
    ["PUT", `doors/${name}`, { body: "x".repeat(201), kind: "spare" }],
  ];
  for (const [method, path, body] of bad) assert.equal((await coach(method, path, body)).status, 400, `${path} ${JSON.stringify(body).slice(0, 60)}`);
  assert.equal((await coach("PUT", "book", { was: 1, book: "x".repeat(LIMITS.book + 1), pictures: [] })).status, 413);
  assert.equal((await coach("PUT", `pictures/${picture("p")}`, new Uint8Array(LIMITS.picture + 1))).status, 413);
  for (const [method, path] of [["GET", "nothing"], ["GET", "book/more"], ["GET", "pictures"], ["GET", "a/b/c"], ["POST", "book", {}], ["PUT", `doors/${name.slice(1)}`, {}]]) assert.equal((await coach(method, path)).status, 404, path);
  assert.equal((await coach("GET", "book")).book, "one");
});

test("a coach's pictures and ways in have a most, and a new box less", async () => {
  const { coach, clock } = await fresh();
  const big = new Uint8Array(LIMITS.picture);
  const id = (i) => String(i).padStart(22, "0");
  const fits = (bytes) => Math.floor(bytes / LIMITS.picture);
  let n = 0;
  const fill = async (upTo) => {
    for (; n < upTo; n += 1) assert.equal((await coach("PUT", `pictures/${id(n)}`, big)).status, 200, `picture ${n}`);
  };
  const all = Array.from({ length: fits(LIMITS.bytes) + 2 }, (_, i) => id(i));
  assert.equal((await coach("PUT", "book", { was: 1, book: "two", pictures: all })).status, 200);
  await fill(fits(LIMITS.firstDay));
  assert.deepEqual(await coach("PUT", `pictures/${id(n)}`, big), { status: 507, error: "soon" });
  await clock.pass(DAY);
  await fill(fits(LIMITS.firstDay + LIMITS.eachDay));
  assert.deepEqual(await coach("PUT", `pictures/${id(n)}`, big), { status: 507, error: "soon" });
  await clock.pass(9 * DAY);
  await fill(fits(LIMITS.bytes));
  assert.deepEqual(await coach("PUT", `pictures/${id(n)}`, big), { status: 507, error: "full" });
  // Removing one makes room at once, though an earlier day would have kept it a while.
  assert.equal((await coach("PUT", "book", { was: 2, book: "three", pictures: all.slice(1) })).status, 200);
  assert.equal((await coach("GET", `pictures/${id(0)}`)).status, 200);
  assert.equal((await coach("PUT", `pictures/${id(n)}`, big)).status, 200);
  assert.equal((await coach("GET", `pictures/${id(0)}`)).status, 404);
  assert.equal((await coach("GET", `pictures/${id(1)}`)).status, 200);
  for (let i = 0; i <= LIMITS.doors; i += 1) assert.equal((await coach("PUT", `doors/${String(i).padStart(64, "0")}`, { body: "x", kind: "spare" })).status, i < LIMITS.doors ? 200 : 409);
});

test("more pictures than are kept never stop the players being saved", async () => {
  const { coach } = await fresh();
  const many = Array.from({ length: LIMITS.named }, (_, i) => String(i).padStart(22, "0"));
  assert.equal((await coach("PUT", "book", { was: 1, book: "x".repeat(LIMITS.book), pictures: many })).status, 200);
});

test("one place can't make boxes without end, and nor can everybody together", async () => {
  const { store, clock, storage } = fakeStore();
  let n = 0;
  const make = async (ip) => (await device(store, String((n += 1)).padStart(43, "0"), { ip })("PUT", "book", { was: null, book: "x", pictures: [] })).status;
  for (let i = 0; i < NEW.perAddress; i += 1) assert.equal(await make("1.1.1.1"), 200);
  assert.equal(await make("1.1.1.1"), 429);
  assert.equal(await make("2.2.2.2"), 200);
  // One home's IPv6 addresses count as one, however they are written.
  for (let i = 0; i < NEW.perAddress; i += 1) assert.equal(await make(i % 2 ? `2001:db8:0:7::${i + 1}` : `2001:DB8::7:${i + 1}:2:3:4`), 200);
  assert.equal(await make("2001:db8:0:7:ffff::9"), 429);
  assert.equal(await make("2001:db8:0:8::1"), 200);
  await clock.pass(2 * 60 * MINUTE);
  assert.equal(await make("1.1.1.1"), 429); // it is written down, so it isn't forgotten when Cloudflare puts the gate to sleep
  for (let i = 2 * NEW.perAddress + 2; i < NEW.perDay; i += 1) assert.equal(await make(`9.9.9.${i}`), 200);
  assert.deepEqual([await make("3.3.3.3"), await make("4.4.4.4")], [429, 429]);
  assert.ok(!JSON.stringify(store.gate() && storage("gate", "all").sql.exec("SELECT * FROM made").toArray()).includes("9.9.9"));
  await clock.pass(DAY + MINUTE);
  assert.ok(storage("gate", "all").empty);
  assert.equal(await make("1.1.1.1"), 200);
});

test("saves to a box that is there aren't counted as new ones", async () => {
  const { store } = await fresh();
  const again = device(store, token("a"));
  for (let i = 0; i < NEW.perAddress + 5; i += 1) assert.equal((await again("PUT", "book", { was: null, book: "x", pictures: [] })).status, 409);
  assert.equal((await device(store, token("b"))("PUT", "book", { was: null, book: "x", pictures: [] })).status, 200);
});

test("a coach with a new key: their passkey opens the new box, and the old one goes with everything that opened it", async () => {
  const { store, coach, storage } = await fresh();
  const [mine, spare, to] = [token("s"), token("t"), token("n")];
  for (const [secret, kind] of [[mine, "passkey"], [spare, "spare"]]) await coach("PUT", `doors/${await nameOf(secret)}`, { body: "old", kind });
  const fresher = device(store, to);
  assert.equal((await coach("POST", "move", { to })).status, 409); // nothing is saved there yet
  await fresher("PUT", "book", { was: null, book: "one", pictures: [] });
  const door = `doors/${await nameOf(mine)}`;
  for (const body of [{}, { token: spare }]) assert.equal((await fresher("PUT", door, { body: "new", kind: "passkey", ...body })).status, 409);
  assert.equal((await device(store, mine)("GET", "door")).body, "old");
  assert.equal((await fresher("PUT", door, { body: "new", kind: "passkey", token: mine })).status, 200);
  const asked = [];
  const move = (moving, body = { to }) => keep(new Request("https://getregroove.com/api/keep/move", { method: "POST", headers: { authorization: `Bearer ${token("a")}` }, body: JSON.stringify(body) }), () => store, { moving });
  for (const body of [{}, { to: "short" }, { to: token("a") }]) assert.equal((await move(undefined, body)).status, 400);
  assert.equal((await move(async (...ids) => (asked.push(ids), { ok: false }))).status, 503);
  assert.equal((await coach("GET", "book")).status, 200);
  assert.equal((await move(async (...ids) => (asked.push(ids), { ok: true }))).status, 200);
  assert.deepEqual(asked[0], asked[1]);
  assert.notEqual(asked[0][0], asked[0][1]);
  assert.ok(storage("book", await nameOf(token("a"))).empty);
  assert.equal((await device(store, mine)("GET", "door")).body, "new");
  assert.equal((await device(store, spare)("GET", "door")).status, 404);
  assert.equal((await move(async () => assert.fail("nothing left to ask about"))).status, 200); // asked again, when the answer was lost
});

test("a page gone wrong is told to wait, for a minute", async () => {
  const { coach, clock } = await fresh();
  for (let i = 2; i < LIMITS.perMinute; i += 1) assert.equal((await coach("GET", "book?since=1")).status, 200);
  assert.deepEqual(await coach("GET", "book?since=1"), { status: 429, error: "busy" });
  await clock.pass(MINUTE);
  assert.equal((await coach("GET", "book?since=1")).status, 200);
});

test("when the store itself fails, the device hears to try later, and nothing about why", async () => {
  const broken = { book: () => ({ ask: async () => { throw new Error("SQLITE_FULL at /secret"); } }) };
  assert.deepEqual(await device(broken, token("a"))("GET", "book"), { status: 503, error: "later" });
  const got = await keep(new Request("https://getregroove.com/api/keep/book"), () => { throw new Error("no such place"); });
  assert.deepEqual([got.status, await got.json()], [503, { error: "later" }]);
});

test("who it is: the same for one coach's devices, different for another, nothing that opens the box, and null for nobody", async () => {
  const { store } = await fresh();
  const kind = (find) => ({ idFromName: (name) => name, get: find });
  const env = { KEEP_ANYWHERE: "yes", KEEP_BOOKS: kind(store.book), KEEP_DOORS: kind(store.door), KEEP_GATE: kind(store.gate) };
  const as = (t, headers = {}) => who(new Request("https://getregroove.com/api/pay/x", { headers: { ...(t ? { authorization: `Bearer ${t}` } : {}), ...headers } }), env);
  const { id } = await as(token("a"));
  assert.match(id, /^[0-9a-f]{32}$/);
  assert.equal((await as(token("a"))).id, id);
  assert.ok(!(await nameOf(token("a"))).startsWith(id));
  assert.equal(await as(token("b")), null); // no such box
  assert.equal(await as(null), null);
  assert.equal(await as(token("a"), { "sec-fetch-site": "cross-site" }), null);
  assert.equal(await who(new Request("https://getregroove.com/", { headers: { authorization: `Bearer ${token("a")}` } }), {}), null);
  await device(store, token("b"))("PUT", "book", { was: null, book: "x", pictures: [] });
  assert.notEqual((await as(token("b"))).id, id);
});

test("deleting everything waits until a payment has been stopped", async () => {
  const { store, coach } = await fresh();
  const { id } = await who(new Request("https://getregroove.com/", { headers: { authorization: `Bearer ${token("a")}` } }), { KEEP_ANYWHERE: "yes", KEEP_BOOKS: { idFromName: (n) => n, get: store.book }, KEEP_DOORS: { idFromName: (n) => n, get: store.door }, KEEP_GATE: { idFromName: (n) => n, get: store.gate } });
  const asked = [];
  const remove = (t, leaving) => keep(new Request("https://getregroove.com/api/keep/book", { method: "DELETE", headers: { authorization: `Bearer ${token(t)}` } }), () => store, { leaving });
  for (const answer of [{ ok: false }, undefined]) assert.equal((await remove("a", async (who) => (asked.push(who), answer))).status, 503);
  assert.equal((await remove("a", async () => { throw new Error("Stripe is down"); })).status, 503);
  assert.equal((await coach("GET", "book")).book, "one");
  assert.deepEqual(asked, [id, id]);
  assert.equal((await remove("b", async () => assert.fail("nobody to ask about"))).status, 200);
  assert.equal((await remove("a", async () => ({ ok: true }))).status, 200);
  assert.equal((await coach("GET", "book")).status, 404);
});
