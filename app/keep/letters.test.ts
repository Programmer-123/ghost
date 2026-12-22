import assert from "node:assert/strict";
import { test } from "node:test";
import { EMPTY_STORE, LIMITS, addCount, dropCount, dropPlan, encode, joined, planOf, putPlan, putTeam, stamp, type Count, type Plan, type Store, type Team } from "../coach/plan";
import { samplePlans } from "../coach/sample";
import { TEAM_MOST, takeLetters } from "./letters";

const NOW = stamp(1_797_000_000_000);
const maya: Plan = { ...samplePlans(NOW, "Sam")[0], sample: undefined, id: "player01", player: "Maya", counts: [] };
const team: Team = { ...maya, id: "team0001", player: "", team: { id: "team0001", name: "First team" } };
const count = (min: number, hit = 9): Count => ({ at: NOW + min * 60_000, kind: "practice", hit, of: 20 });
const list = putPlan({ ...EMPTY_STORE, coach: "Sam" }, maya);

test("a player's counts go in, once, and nothing else of theirs does", () => {
  const theirs = addCount(addCount({ ...maya, cue: "Something rude", player: "Not Maya", post: "p".repeat(22), by: { phone: "447700900123" } }, count(1)), count(2));
  const { store, keep } = takeLetters(list, [encode(theirs)]);
  const now = planOf(store, maya.id)!;
  assert.deepEqual(now, { ...maya, counts: [count(1), count(2)], news: 2 });
  assert.deepEqual(keep, [false]);
  assert.equal(takeLetters(store, [encode(theirs)]).store, store, "the same letter again changes nothing at all");
  const more = takeLetters(store, [encode(addCount(theirs, count(3)))]).store;
  assert.equal(planOf(more, maya.id)!.news, 3, "until the coach looks, they add up");
});

test("a count the coach took out stays out, and a player they removed stays away", () => {
  const letter = encode(addCount(maya, count(1)));
  const { store } = takeLetters(list, [letter]);
  const out = putPlan(store, { ...dropCount(planOf(store, maya.id)!, count(1)), news: undefined });
  assert.equal(takeLetters(out, [letter]).store, out);
  const gone = dropPlan(store, maya.id);
  assert.deepEqual(takeLetters(gone, [letter]), { store: gone, keep: [false] });
});

test("somebody this device hasn't heard of waits, for the one that has", () => {
  const letter = encode(addCount({ ...maya, id: "player09" }, count(1)));
  assert.deepEqual(takeLetters(list, [letter]), { store: list, keep: [true] });
});

test("somebody who joined a team is new on its list, with what the team is working on", () => {
  const s: Store = putTeam(list, { ...team, cue: "Finish high" });
  const zoe = addCount({ ...joined({ ...team, cue: "" }, "Zoë", "left"), made: NOW }, { ...count(1), kind: "first" });
  const { store, keep } = takeLetters(s, [encode({ ...zoe, by: { phone: "447700900123" } })]);
  const now = planOf(store, zoe.id)!;
  assert.deepEqual([now.player, now.cue, now.news, now.counts.length], ["Zoë", "Finish high", 1, 1]);
  assert.equal(now.by, undefined, "the coach's own details are kept in one place, and a letter can't bring others");
  assert.deepEqual(keep, [false]);
  assert.equal(takeLetters(s, [encode({ ...zoe, player: "" })]).store, s, "nobody without a name");
  assert.equal(takeLetters(s, [encode({ ...zoe, team: { id: "team0002", name: "Another" } })]).store, s, "nor from a team that isn't theirs");
});

test("a team's link on a noticeboard can't push the coach's own players out", () => {
  let s: Store = putTeam(list, team);
  const flood = Array.from({ length: LIMITS.players + 50 }, (_, i) => encode(addCount({ ...joined(team, `P${i}`, "right"), id: `junk${i}`, made: NOW }, count(1))));
  const got = takeLetters(s, flood);
  s = got.store;
  assert.ok(planOf(s, maya.id));
  assert.equal(s.plans.length, 1 + TEAM_MOST);
  assert.equal(got.keep.filter(Boolean).length, flood.length - TEAM_MOST);
});

test("junk, and a made-up player's count, are nothing", () => {
  assert.deepEqual(takeLetters(list, ["", "junk", encode({ ...addCount(maya, count(1)), sample: true }), encode({ ...addCount(maya, count(1)), remote: true, noVideo: true, solo: true })]), { store: list, keep: [false, false, false, false] });
});

test("a plan as full as it gets settles, whatever order the counts come in", () => {
  const full = Array.from({ length: LIMITS.counts }, (_, i) => count(10 + i)).reduce(addCount, maya);
  const s = putPlan(EMPTY_STORE, full);
  const older = encode(addCount(maya, count(1)));
  assert.equal(takeLetters(s, [older]).store, s);
  const newer = encode(addCount(maya, count(500)));
  const once = takeLetters(s, [newer]).store;
  assert.notEqual(once, s);
  assert.equal(takeLetters(once, [newer, older]).store, once);
});
