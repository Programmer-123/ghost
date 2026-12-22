import assert from "node:assert/strict";
import { test } from "node:test";
import { fakeStore } from "../../site/keep/fake.mjs";
import { keep, nameOf } from "../../site/keep/keep.mjs";
import { addCount, addressed, decode, encode, joined, nameless, stamp, type Count, type Plan, type Team } from "../coach/plan";
import { samplePlans } from "../coach/sample";
import type { Fetch } from "./api";
import { newBox, openLetter } from "./letter";
import { isDue, notDue, parsePosted, sendLetter, setDue, setSent, unsent, withoutPosted, writeLetter, type Posted } from "./posting";

const NOW = stamp(1_797_000_000_000);
const HERE = "p".repeat(22);
const maya: Plan = { ...samplePlans(NOW, "Sam")[0], sample: undefined, id: "player01", player: "Maya" };
const link: Plan = { ...maya, post: HERE };
const count = (min: number, hit = 9): Count => ({ at: NOW + min * 60_000, kind: "practice", hit, of: 20 });

test("a coach's link says where the counts go, and an older page can still read it", () => {
  const code = addressed(encode(maya), HERE);
  assert.deepEqual(decode(code), decode(encode(link)));
  assert.equal(decode(code)!.post, HERE);
  const asked = JSON.parse(Buffer.from(code, "base64url").toString()) as unknown[];
  const before = JSON.parse(Buffer.from(encode(maya), "base64url").toString()) as unknown[];
  assert.deepEqual(asked.slice(0, before.length), before, "everything an older page reads is where it was");
  assert.ok(code.length - encode(maya).length <= 48);
  // One with a team, a practice step, a count taken out and the coach's own details holds all five.
  const all: Plan = { ...link, team: { id: "team0001", name: "First team" }, practice: { at: NOW, step: 2 }, out: [{ at: NOW, kind: "practice" }], by: { phone: "447700900123" } };
  assert.deepEqual(decode(encode(all)), decode(encode({ ...all, news: 3 })));
  assert.deepEqual([decode(encode(all))!.post, decode(encode(all))!.practice?.step, decode(encode(all))!.out?.length, decode(encode(all))!.by?.phone], [HERE, 2, 1, "447700900123"]);
});

test("nobody else's address stays in a link, and a made-up player's has none", () => {
  assert.equal(addressed(encode(link), null), encode(maya));
  assert.equal(decode(addressed(encode(link), "q".repeat(22)))!.post, "q".repeat(22));
  assert.equal(addressed(encode({ ...maya, sample: true }), HERE), encode({ ...maya, sample: true }));
  assert.equal(addressed("junk", HERE), "junk");
  assert.equal(decode(encode({ ...maya, post: "short" }))!.post, undefined);
  assert.equal(decode(encode(nameless(maya)))!.post, undefined);
  const team: Team = { ...link, id: "team0001", player: "", counts: [], team: { id: "team0001", name: "First team" } };
  assert.equal(joined(team, "Zoë", "left").post, HERE, "somebody who joins by a team's link has the captain's");
});

test("only what this phone counted since is waiting to go, and only once it's done", () => {
  let posted: Posted = {};
  assert.equal(unsent(link, link, posted).length, 0);
  const one = addCount(link, count(1));
  assert.deepEqual(unsent(one, link, posted), [count(1)]);
  assert.equal(isDue(one, posted), false, "a count from before doesn't go until they say");
  posted = setDue(posted, link.id, one.counts);
  assert.equal(isDue(one, posted), true);
  assert.equal(isDue(link, posted), link.counts.length > 0);
  const two = addCount(one, count(2));
  posted = setSent(setDue(posted, link.id, [count(2)]), one); // counted while the first was on its way
  assert.deepEqual(unsent(two, link, posted), [count(2)]);
  assert.equal(isDue(two, posted), true);
  posted = setSent(posted, two);
  assert.deepEqual([unsent(two, link, posted), isDue(two, posted)], [[], false]);
  const three = addCount(two, count(3));
  posted = notDue(setDue(posted, link.id, three.counts), link.id);
  assert.deepEqual([unsent(three, link, posted), isDue(three, posted)], [[count(3)], false]);
  assert.deepEqual(parsePosted(JSON.stringify(posted)), posted);
  assert.deepEqual(withoutPosted(posted, [link.id]), {});
});

test("an undone count that never went leaves nothing waiting", () => {
  const empty = { ...link, counts: [] };
  const posted = setDue({}, link.id, [count(1)]);
  assert.equal(isDue(empty, posted), false);
});

test("what the phone remembers is read carefully", () => {
  for (const raw of [null, "", "[1]", "3", '{"a":null}', '{"a":{"slot":"x"}}', '{"a":{"slot":3,"sent":[]}}']) assert.deepEqual(parsePosted(raw), {}, String(raw));
  assert.deepEqual(parsePosted(`{"a":{"slot":"${HERE}","sent":[1,"2"],"due":"x"}}`), { a: { slot: HERE, sent: ["2"], due: [] } });
});

test("a letter holds every count and no address, and a server that swaps the key gets nothing", async () => {
  const fake = fakeStore(NOW);
  const fetch: Fetch = (path, init) => keep(new Request(`https://getregroove.com${path}`, { ...init, headers: { ...(init.headers as object), "cf-connecting-ip": "1.1.1.1" } }), () => fake.store);
  const coach = (method: string, path: string, body?: unknown) => fetch(`/api/keep/${path}`, { method, headers: { authorization: `Bearer ${"a".repeat(43)}` }, body: body === undefined ? undefined : JSON.stringify(body) }).then((r) => r.json());
  await coach("PUT", "book", { was: null, book: "one", pictures: [] });
  const box = await newBox();
  const { address } = await coach("PUT", "post", { key: box.key, body: "locked" });
  const p = addCount({ ...maya, post: address }, count(1));
  const posted = setDue({}, p.id, p.counts);
  const letter = await writeLetter(fetch, posted, p);
  assert.deepEqual(await sendLetter(fetch, letter), { away: false });
  const { letters } = await coach("GET", `post/${address}/letters`);
  assert.equal(letters.length, 1);
  const words = await openLetter(box, letters[0].body);
  assert.deepEqual(decode(words), decode(encode({ ...p, post: undefined })));
  assert.ok(!letters[0].body.includes("Maya"));

  await fake.store.post(address).erase(await nameOf("a".repeat(43)));
  await fake.store.post(address).open("someone", (await newBox()).key);
  await assert.rejects(writeLetter(fetch, posted, p), { message: "gone" });
});
