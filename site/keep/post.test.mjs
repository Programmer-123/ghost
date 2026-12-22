// node --test site/keep/post.test.mjs (Node 22.5 or newer, for its SQLite)

import assert from "node:assert/strict";
import { test } from "node:test";
import { DAY, KEPT_DAYS } from "./book.mjs";
import { fakeStore } from "./fake.mjs";
import { addressOf, keep, nameOf, storeOf } from "./keep.mjs";
import { AWAY_DAYS, POST_LIMITS, WAIT_DAYS } from "./post.mjs";

const token = (c) => c.repeat(43);
const slot = (c) => c.repeat(22);
const KEY = "K".repeat(87);

function device(store, who, headers = {}) {
  return async (method, path, body) => {
    const got = await keep(new Request(`https://getregroove.com/api/keep/${path}`, { method, headers: { "cf-connecting-ip": "1.1.1.1", ...(who ? { authorization: `Bearer ${who}` } : {}), ...headers }, body: body === undefined ? undefined : JSON.stringify(body) }), () => store);
    return { status: got.status, ...(await got.json()) };
  };
}
/** A coach with a letterbox, and a player who has a link of theirs. */
async function made() {
  const fake = fakeStore();
  const coach = device(fake.store, token("a"));
  await coach("PUT", "book", { was: null, book: "one", pictures: [] });
  const { address } = await coach("PUT", "post", { key: KEY, body: "locked" });
  return { ...fake, coach, player: device(fake.store, null), address };
}
const bodies = (got) => got.letters.map((l) => l.body);

test("a letter goes in from anybody's phone, and only the coach can look", async () => {
  const { store, coach, player, address } = await made();
  assert.equal(address, await addressOf(KEY));
  assert.deepEqual(await player("GET", `post/${address}`), { status: 200, key: KEY });
  assert.deepEqual(await player("PUT", `post/${address}/${slot("s")}`, { body: "hello" }), { status: 200, away: false });
  assert.deepEqual(bodies(await coach("GET", `post/${address}/letters`)), ["hello"]);
  assert.equal((await player("GET", `post/${address}/letters`)).status, 401);
  assert.deepEqual(await device(store, token("b"))("GET", `post/${address}/letters`), { status: 404, error: "gone" });
  assert.deepEqual(await device(store, token("b"))("DELETE", `post/${address}/letters`, { letters: [1] }), { status: 404, error: "gone" });
  assert.equal((await player("GET", `post/${address}/${slot("s")}`)).status, 401, "nor can the phone that sent it");
  assert.equal((await device(store, null, { "sec-fetch-site": "cross-site" })("PUT", `post/${address}/${slot("s")}`, { body: "hello" })).status, 403);
});

test("a phone's next letter takes the place of its last, and clearing the last leaves it there", async () => {
  const { coach, player, address } = await made();
  await player("PUT", `post/${address}/${slot("s")}`, { body: "one" });
  await player("PUT", `post/${address}/${slot("t")}`, { body: "other" });
  const seen = await coach("GET", `post/${address}/letters`);
  await player("PUT", `post/${address}/${slot("s")}`, { body: "two" });
  assert.equal((await coach("DELETE", `post/${address}/letters`, { letters: seen.letters.map((l) => l.n) })).status, 200);
  const left = await coach("GET", `post/${address}/letters`);
  assert.deepEqual(bodies(left), ["two"]);
  assert.deepEqual(bodies(await coach("GET", `post/${address}/letters?after=${left.letters[0].n}`)), []);
});

test("there is one letterbox, the first to be made, whichever device asks", async () => {
  const { store, coach, player, address } = await made();
  const again = await device(store, token("a"))("PUT", "post", { key: "L".repeat(87), body: "another" });
  assert.deepEqual(again, { status: 200, address, key: KEY, body: "locked" });
  assert.equal((await player("GET", `post/${await addressOf("L".repeat(87))}`)).status, 404);
  // Listed, and never made: the page closed, or Cloudflare had a bad minute.
  await store.post(address).erase(await nameOf(token("a")));
  assert.equal((await coach("GET", `post/${address}/letters`)).status, 404);
  assert.equal((await coach("PUT", "post", { key: "L".repeat(87), body: "another" })).address, address);
  assert.equal((await player("GET", `post/${address}`)).key, KEY);
});

test("nobody can take over another coach's", async () => {
  const { store, address, coach } = await made();
  const thief = device(store, token("b"));
  assert.equal((await thief("PUT", "post", { key: KEY, body: "mine" })).status, 404, "without a box of their own");
  await thief("PUT", "book", { was: null, book: "one", pictures: [] });
  assert.equal((await thief("PUT", "post", { key: KEY, body: "mine" })).status, 503);
  assert.equal((await thief("GET", `post/${address}/letters`)).status, 404);
  assert.equal((await thief("DELETE", "book")).status, 200);
  assert.equal((await coach("GET", `post/${address}/letters`)).status, 200, "and clearing out their own box leaves it");
});

test("a coach with a new key takes it along, letters and all, and the old key opens nothing", async () => {
  const { store, coach, player, address } = await made();
  await player("PUT", `post/${address}/${slot("s")}`, { body: "hello" });
  const next = device(store, token("b"));
  await next("PUT", "book", { was: null, book: "one", pictures: [] });
  assert.equal((await coach("POST", "move", { to: token("b"), post: "locked-again" })).status, 200);
  assert.deepEqual(bodies(await next("GET", `post/${address}/letters`)), ["hello"]);
  assert.equal((await next("PUT", "post", { key: "L".repeat(87), body: "x" })).body, "locked-again");
  assert.equal((await coach("GET", `post/${address}/letters`)).status, 404);
  assert.equal((await player("PUT", `post/${address}/${slot("s")}`, { body: "again" })).status, 200);
});

test("cut off in the middle of that, it can be done again", async () => {
  const { store, coach, player, address } = await made();
  await player("PUT", `post/${address}/${slot("s")}`, { body: "hello" });
  const next = device(store, token("b"));
  await next("PUT", "book", { was: null, book: "one", pictures: [] });
  const old = store.book(await nameOf(token("a")));
  const erase = old.erase;
  old.erase = async () => {
    throw new Error("Cloudflare had a bad minute");
  };
  assert.equal((await coach("POST", "move", { to: token("b"), post: "locked-again" })).status, 503);
  old.erase = erase;
  assert.equal((await coach("POST", "move", { to: token("b"), post: "locked-again" })).status, 200);
  assert.deepEqual(bodies(await next("GET", `post/${address}/letters`)), ["hello"]);
});

test("it goes with the coach's box, whether they clear it or it's forgotten", async () => {
  const one = await made();
  await one.player("PUT", `post/${one.address}/${slot("s")}`, { body: "hello" });
  await one.coach("DELETE", "book");
  assert.equal((await one.player("PUT", `post/${one.address}/${slot("s")}`, { body: "hello" })).error, "gone");
  assert.ok(one.storage("post", one.address).empty);
  const two = await made();
  await two.clock.pass((KEPT_DAYS + 1) * DAY);
  assert.equal((await two.player("GET", `post/${two.address}`)).status, 404);
  assert.ok(two.storage("post", two.address).empty);
});

test("a letter waits ninety days, and the player hears when the coach hasn't looked for a week", async () => {
  const { coach, player, address, clock } = await made();
  await player("PUT", `post/${address}/${slot("s")}`, { body: "old" });
  await clock.pass(AWAY_DAYS * DAY);
  assert.equal((await player("PUT", `post/${address}/${slot("t")}`, { body: "new" })).away, true);
  await clock.pass((WAIT_DAYS - AWAY_DAYS + 1) * DAY);
  assert.deepEqual(bodies(await coach("GET", `post/${address}/letters`)), ["new"]);
  assert.equal((await player("PUT", `post/${address}/${slot("t")}`, { body: "new" })).away, false);
  await clock.pass(WAIT_DAYS * DAY + 2000);
  assert.deepEqual(bodies(await coach("GET", `post/${address}/letters`)), []);
});

test("somebody stuffing it can't stop the coach saving or looking, or a phone that's in it already", async () => {
  const { store, coach, player, address, clock } = await made();
  await player("PUT", `post/${address}/${slot("s")}`, { body: "real" });
  const post = store.post(address);
  for (let i = 1; i < POST_LIMITS.letters; i += 1) {
    if (i % 100 === 0) clock.now += 60_000;
    assert.notEqual(await post.ask("drop", `junk${i}`, "junk"), "full");
  }
  clock.now += 60_000;
  assert.deepEqual(await player("PUT", `post/${address}/${slot("t")}`, { body: "late" }), { status: 507, error: "full" });
  assert.equal((await player("PUT", `post/${address}/${slot("s")}`, { body: "real-two" })).status, 200);
  for (let i = 0; i < POST_LIMITS.perMinute; i += 1) await player("GET", `post/${address}`);
  assert.deepEqual(await player("GET", `post/${address}`), { status: 429, error: "busy" });
  assert.equal((await coach("PUT", "book", { was: 1, book: "two", pictures: [] })).status, 200);
  const got = [];
  for (let after = 0, more = true; more; ) {
    const page = await coach("GET", `post/${address}/letters?after=${after}`);
    assert.ok(page.letters.length <= POST_LIMITS.look);
    got.push(...page.letters);
    ({ more } = page);
    after = page.letters.at(-1).n;
  }
  assert.equal(got.length, POST_LIMITS.letters);
  assert.equal(got.at(-1).body, "real-two");
});

test("only what looks right gets in", async () => {
  const { coach, player, address } = await made();
  const put = (path, body) => player("PUT", `post/${path}`, body).then((r) => r.status);
  assert.equal(await put(`${address}/${slot("s")}`, { body: "<script>" }), 400);
  assert.equal(await put(`${address}/${slot("s")}`, {}), 400);
  assert.equal(await put(`${address}/${slot("s")}`, { body: "a".repeat(POST_LIMITS.letter + 1) }), 400);
  assert.equal(await put(`${address}/${slot("s")}`, { body: "a".repeat(POST_LIMITS.letter + 200) }), 413);
  assert.equal(await put(`${address}/short`, { body: "a" }), 400);
  assert.equal(await put(`nowhere/${slot("s")}`, { body: "a" }), 404);
  assert.equal(await put(`${slot("x")}/${slot("s")}`, { body: "a" }), 404);
  for (const v of [{}, { key: "short", body: "a" }, { key: KEY }, { key: KEY, body: "a".repeat(601) }]) assert.equal((await coach("PUT", "post", v)).status, 400);
  for (const letters of [undefined, ["1"], [0], Array(41).fill(1)]) assert.equal((await coach("DELETE", `post/${address}/letters`, { letters })).status, 400);
});

test("asking where there is nothing makes nothing, and a site without letterboxes says so", async () => {
  const fake = fakeStore();
  const player = device(fake.store, null);
  assert.equal((await player("GET", `post/${slot("x")}`)).error, "gone");
  assert.equal((await player("PUT", `post/${slot("x")}/${slot("s")}`, { body: "a" })).error, "gone");
  assert.ok(fake.storage("post", slot("x")).empty);
  const without = device({ ...fake.store, post: null }, token("a"));
  assert.deepEqual(await without("GET", `post/${slot("x")}`), { status: 404, error: "off" });
  assert.deepEqual(await without("PUT", "post", { key: KEY, body: "a" }), { status: 404, error: "off" });
  const kind = { jurisdiction: () => ({ idFromName: (n) => n, get: (n) => n }) };
  assert.equal(storeOf({ KEEP_BOOKS: kind, KEEP_DOORS: kind, KEEP_GATE: kind }).post, null);
  assert.equal(storeOf({ KEEP_BOOKS: kind, KEEP_DOORS: kind, KEEP_GATE: kind, KEEP_POSTS: kind }).post("here"), "here");
});
