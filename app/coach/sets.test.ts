// Counts of more than one set: how they are added up, carried in links, taken out, and spoken of. The sums behind them
// are in settle.test.ts. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/sets.test.ts
// Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fisher } from "../ghost/target/tally";
import { DAY_MS, addCount, adding, between, canTwice, carryOver, decode, dropCount, encode, firstOf, merge, nameless, needsYou, nextRetest, parseRoute, parseStore, readPlan, refresh, retestOf, retestsOf, setsToAdd, sortPlans, stateOf, theirNext, verdict, wantsSecond, type Count, type Kind, type Plan } from "./plan";
import { practiceNow } from "./practice";
import { countMessage } from "./practice-words";
import { clearWords, totalOf } from "./record";
import { askCount } from "./report";
import { PAID_WORDS, VERDICT_WORDS, countName, lineFor, nextWords, nudge, outcome, overWords, plannedFor, resultMessage, settleWords, verdictWords, whenMade } from "./words";

const T0 = 29_000_000 * 60_000;
const day = (n: number) => T0 + n * DAY_MS;
const count = (n: number, kind: Kind, hit: number, over: Partial<Count> = {}): Count => ({ at: day(n), kind, hit, of: kind === "practice" ? 20 : 40, ...over });
const more = (n: number, kind: Kind, hit: number) => count(n, kind, hit, { add: true });
const plan = (counts: Count[] = [], over: Partial<Plan> = {}): Plan => ({
  id: "abcd1234", made: T0, coach: "Sam", player: "Zoë", hand: "right", aim: { on: "words", shot: "serve", target: "Deep half" }, fix: null, cue: "Reach up.", drill: "", gap: 2, other: "", counts, ...over,
});
const sum = (c?: { hit: number; of: number }) => c && [c.hit, c.of];
/** Too close to call, and one more set would probably settle it. */
const close = plan([count(0, "first", 18), count(14, "retest", 27)]);

test("a plan with nothing added says what it always said", () => {
  for (let first = 0; first <= 40; first += 2) {
    for (let again = 0; again <= 40; again++) {
      const p = plan([count(0, "first", first), count(14, "retest", again)]);
      const was = fisher(again, 40, first, 40) >= 0.05 ? "level" : again > first ? "up" : "down";
      assert.equal(outcome(p)?.means, was);
    }
  }
  const p = plan([count(0, "first", 18), count(14, "retest", 27), count(28, "retest", 33)]);
  assert.deepEqual(retestsOf(p).map(sum), [[27, 40], [33, 40]], "a second check isn't a set of the re-test");
  assert.equal(encode(p), encode(decode(encode(p))!));
  assert.doesNotMatch(atob(encode(p)), /"[FR2]"/);
});

test("an added set makes one count of all the balls, judged more strictly", () => {
  const p = addCount(close, more(15, "retest", 25));
  assert.deepEqual([sum(retestOf(p)), retestsOf(p).length], [[52, 80], 1]);
  assert.equal(retestOf(p)?.at, day(14), "it keeps the day it was started");
  assert.ok(fisher(52, 80, 18, 40) < 0.05, "at 5% this would be called");
  assert.equal(outcome(p)?.means, "level");
  assert.equal(outcome(addCount(close, more(15, "retest", 27)))?.means, "up");
  assert.equal(nextRetest(p), day(28), "the second check stays where it was");
  assert.deepEqual([stateOf(p, day(28)), retestsOf(addCount(p, count(28, "retest", 30))).map(sum)], ["retest", [[52, 80], [30, 40]]]);
});

test("a set that can't be added is left out of the result, and says so", () => {
  const settled = plan([count(0, "first", 10), count(14, "retest", 30), more(15, "retest", 5)]);
  assert.deepEqual(sum(retestOf(settled)), [30, 40], "what was settled stays settled");
  assert.equal(countName(settled, settled.counts[2]), "Extra set, left out");
  assert.deepEqual(sum(retestOf(plan([count(0, "first", 18), count(14, "retest", 27), { ...more(15, "retest", 25), of: 30 }]))), [27, 40], "a set that was stopped early");
  assert.deepEqual(sum(retestOf(plan([count(0, "first", 18, { of: 36 }), count(14, "retest", 24), more(15, "retest", 25)]))), [24, 40], "a first count the levels weren't worked out for");
  const four = plan([count(0, "first", 18), count(14, "retest", 24), more(15, "retest", 24), more(16, "retest", 24), more(17, "retest", 24)]);
  assert.deepEqual(sum(retestOf(four)), [72, 120], "two at most");
  const lone = plan([count(0, "first", 18), more(15, "retest", 25)]);
  assert.deepEqual(sum(retestOf(lone)), [25, 40], "with nothing to add to, it is the re-test");
});

test("sets go through a link and back, and an older page leaves them out", () => {
  const p = plan([count(0, "first", 18), more(1, "first", 20), count(3, "practice", 9), count(15, "retest", 24), more(16, "retest", 25)], { twice: true });
  const back = decode(encode(p))!;
  assert.deepEqual(back, p);
  assert.deepEqual([sum(firstOf(back)), sum(retestOf(back))], [[38, 80], [49, 80]]);
  // What a page from before there were sets does: it knows f, p and r, and passes over every other row.
  const rows = JSON.parse(atob(encode(p).replace(/-/g, "+").replace(/_/g, "/")))[12] as unknown[][];
  assert.deepEqual(rows.filter((r) => ["f", "p", "r"].includes(String(r[1]))).map((r) => r[2]), [18, 9, 24], "never read as a second check");
  assert.deepEqual(readPlan(JSON.parse(JSON.stringify(p))), p, "and through a saved copy");
  assert.deepEqual(decode(encode(nameless(p)))!.counts.map((c) => Boolean(c.add)), [false, true, false, false, true], "a result with no name on it adds up the same");
  assert.equal(nameless(p).twice, undefined);
});

test("a made-up mark is dropped", () => {
  const read = (c: object) => readPlan({ ...plan(), counts: [{ ...count(1, "practice", 9), ...c }] })!.counts[0];
  assert.equal(read({ add: true }).add, undefined, "practice has no sets");
  assert.equal(read({ kind: "first", hit: 9, of: 40, add: "yes" }).add, undefined);
  assert.equal(read({ kind: "first", hit: 9, of: 40, other: true, add: true }).add, undefined);
  assert.equal(readPlan({ ...plan(), twice: 1 })!.twice, undefined);
});

test("two phones agree on the sets, whichever way they come together", () => {
  const player = addCount(close, more(15, "retest", 25));
  assert.deepEqual(sum(retestOf(merge(close, player))), [52, 80]);
  assert.deepEqual(sum(retestOf(merge(player, close))), [52, 80]);
  assert.deepEqual(sum(retestOf(refresh(player, close))), [52, 80], "the coach's link was made before the set came in");
  const p = addCount({ ...close, counts: [] }, player.counts[2]);
  assert.deepEqual(sum(retestOf(merge(p, close))), [52, 80], "out of order");
});

test("a set can be taken out, and one left on its own takes the place of the one it was added to", () => {
  const p = addCount(close, more(15, "retest", 25));
  const without = dropCount(p, p.counts[2]);
  assert.deepEqual([sum(retestOf(without)), stateOf(without, day(16))], [[27, 40], "more"]);
  const promoted = dropCount(p, p.counts[1]);
  assert.deepEqual([sum(retestOf(promoted)), promoted.counts[1].add], [[25, 40], undefined]);
  assert.deepEqual(sum(retestOf(refresh(p, promoted))), [25, 40], "on the player's phone too");
  // After a second check, the set that is left mustn't join the count before it.
  const late = plan([count(0, "first", 18), count(14, "retest", 20), count(28, "retest", 27), more(29, "retest", 25)]);
  assert.deepEqual(retestsOf(dropCount(late, late.counts[2])).map(sum), [[20, 40], [25, 40]]);
});

test("a set is offered when it would probably settle it, on another day, and at most twice", () => {
  const at = (p: Plan, n: number) => [stateOf(p, day(n)), adding(p, day(n)), setsToAdd(p, day(n))];
  assert.deepEqual(at(close, 14), ["more", null, 1], "not on the day of the re-test");
  assert.deepEqual(at(close, 15), ["more", "retest", 1]);
  assert.equal(needsYou("more"), false);
  assert.deepEqual(at(close, 28), ["retest", null, 1], "the second check comes first");
  const two = addCount(close, more(15, "retest", 26));
  assert.equal(outcome(two)?.means, "level");
  assert.deepEqual([at(two, 15), at(two, 16)], [["more", null, 1], ["more", "retest", 1]]);
  const three = addCount(two, more(16, "retest", 22));
  assert.deepEqual([at(three, 17), outcome(three)?.means], [["waiting", null, 0], "level"]);
  assert.match(settleWords(three, day(17)), /^Every set in the plan is in/);
  assert.deepEqual(at(plan([count(0, "first", 18), count(14, "retest", 20)]), 15), ["waiting", null, 0], "too alike");
  assert.deepEqual(at(plan([count(0, "first", 10), count(14, "retest", 30)]), 15), ["waiting", null, 0], "settled");
  const last = plan([count(0, "first", 18), count(14, "retest", 20), count(28, "retest", 27)]);
  assert.deepEqual([at(last, 29), at(last, 43)], [["more", "retest", 1], ["done", null, 0]], "not weeks later, when they have had time to change");
  assert.equal(stateOf({ ...close, ended: true }, day(15)), "done");
});

test("somebody waiting for a set isn't done, on either phone", () => {
  const remote = { ...close, remote: true };
  assert.deepEqual([14, 15, 28].map((n) => theirNext(remote, day(n))), ["practice", "retest", "retest"]);
  assert.equal(adding(remote, day(28)), null, "that one is the second check");
  assert.equal(theirNext(close, day(15)), "practice", "the coach is there for it");
  assert.equal(askCount(remote, { at: day(15), note: "", next: "", when: "" })?.button, "Count another 40");
  assert.equal(askCount(remote, { at: day(14), note: "", next: "", when: "" })?.button, "Count 20 balls");
  const list = [plan([count(0, "first", 18)], { id: "going001" }), { ...close, id: "close001" }, plan([], { id: "start001" })];
  assert.deepEqual(sortPlans(list, day(7)).map((p) => p.id), ["close001", "start001", "going001"]);
});

test("two sets before the fix: the second on another day, and only while nothing has started", () => {
  const p = plan([count(0, "first", 18)], { twice: true });
  assert.deepEqual([stateOf(p, day(0)), adding(p, day(0)), adding(p, day(1))], ["second", null, "first"]);
  assert.equal(stateOf(plan([count(0, "first", 18)]), day(1)), "practising", "nobody else hears of it");
  assert.equal(stateOf({ ...p, twice: undefined }, day(1)), "practising");
  const both = addCount(p, more(3, "first", 20));
  assert.deepEqual([sum(firstOf(both)), stateOf(both, day(3)), nextRetest(both)], [[38, 80], "practising", day(17)], "the weeks run from the second set");
  assert.equal(wantsSecond(addCount(p, count(1, "practice", 9))), false, "they've started");
  // On their own, the fix comes after the video, so the second set waits for no coach.
  const remote = { ...p, remote: true, cue: "" };
  assert.deepEqual([stateOf(remote, day(1)), theirNext(remote, day(0)), theirNext(remote, day(1))], ["second", null, "first"]);
  assert.equal(stateOf(addCount(remote, more(1, "first", 20)), day(1)), "fix");
  assert.equal(stateOf({ ...remote, cue: "Reach up." }, day(1)), "practising", "the coach answered after one");
  assert.deepEqual([canTwice(plan()), canTwice({ ...remote }), canTwice({ ...remote, cue: "Reach up." }), canTwice({ ...remote, noVideo: true }), canTwice(plan([], { team: { id: "team0001", name: "Seconds" } }))], [true, true, false, false, false]);
});

test("everything before the re-test starts from both sets", () => {
  const practice = { at: T0, step: null };
  assert.equal(practiceNow(plan([count(0, "first", 13)], { practice }))?.step, 0);
  const now = practiceNow(plan([count(0, "first", 13), more(1, "first", 19)], { practice }));
  assert.deepEqual([now?.step, now?.on], [1, { hit: 32, of: 80 }]);
  const p = plan([count(0, "first", 13), more(1, "first", 19), count(5, "practice", 9), count(15, "retest", 24), count(16, "practice", 9), more(17, "retest", 25)]);
  assert.equal(between(p).length, 2);
});

test("the next fix starts from every set of the last re-test", () => {
  const next = plan(carryOver(addCount(close, more(15, "retest", 25)), close.aim), { id: "next0001", made: day(16) });
  assert.deepEqual([sum(firstOf(next)), retestsOf(next).length], [[52, 80], 0]);
  assert.deepEqual(carryOver(close, close.aim), [{ at: day(14), kind: "first", hit: 27, of: 40 }]);
});

test("what is said is the pooled count, and how it was made", () => {
  const p = addCount(close, more(15, "retest", 27));
  assert.equal(overWords(retestOf(p)!), "over two days");
  assert.equal(overWords(retestOf(close)!), "");
  assert.equal(whenMade({ ...retestOf(p)!, at: Date.UTC(2026, 0, 31, 12), sets: [{ ...p.counts[1], at: Date.UTC(2026, 0, 31, 12) }, { ...p.counts[2], at: Date.UTC(2026, 1, 2, 12) }] }), "31 Jan to 2 Feb");
  assert.deepEqual(p.counts.map((c) => countName(p, c)), ["First count", "Re-test", "Re-test, set 2"]);
  assert.equal(resultMessage(p, "x"), "Zoë's serve: 18 of 40, then 54 of 80 over two days. x");
  assert.equal(countMessage({ ...p, remote: true }, p.counts[2], "x"), "Zoë: 27 of 40 in, serve. That makes 54 of 80 over two days. x");
  const total = totalOf([p, plan([count(0, "first", 20), count(14, "retest", 20)], { id: "level001" })], day(20));
  assert.deepEqual([total.before, total.after, total.clear], [48, 59, 1], "a player with more sets counts for no more than one without");
  assert.equal(clearWords(total), "1 rose by more than luck usually gives, with another set added.");
});

test("an offer says the gap it takes for granted, and that it was planned and is paid for", () => {
  const said = nextWords(close, "level", day(15));
  assert.equal(said, `If they keep hitting the target 9 more times in every 40 than at first, another 40 on a different day would probably settle it. ${PAID_WORDS}`);
  assert.match(settleWords(plan([count(0, "first", 27), count(14, "retest", 18)]), day(15), true), /^If you keep hitting the target 9 fewer times in every 40 than at first/);
  assert.match(settleWords(plan([count(0, "first", 18), more(1, "first", 19), count(15, "retest", 26)]), day(16)), /about 8 more times in every 40/);
  assert.match(settleWords(plan([count(0, "first", 18), count(14, "retest", 26)]), day(15)), /two more sets of 40, on two more days, would probably settle it/);
  // Before the re-test is counted, so nobody finds out after a close one.
  assert.match(plannedFor(plan([count(0, "first", 18)])), /up to two more sets of 40, on other days/);
  assert.equal(plannedFor(plan([count(0, "first", 18, { of: 35 })])), "", "no promise where a set can't be added");
  for (const p of [close, { ...close, remote: true }]) assert.match(nudge(p, day(15), "x"), /too close to call\. As planned, next is another 40 on a different day/);
  for (const n of [14, 15]) assert.doesNotMatch(`${said} ${lineFor(close, day(n))}`, /so close|nearly|almost|just one|try again/i);
});

test("it says so when more balls won't settle it, and what to do next time", () => {
  const at = (first: Count, again: number) => settleWords(plan([first, count(14, "retest", again)]), day(15));
  assert.equal(at(count(0, "first", 18), 24), "More balls now probably won't settle it, because the first count was only 40. Next time, count two sets of 40 before you start, on two days.");
  assert.match(at(count(0, "first", 18), 20), /^More balls now probably won't settle it, because the two are so alike\. Next time/);
  assert.match(at(count(0, "first", 38), 40), /won't settle it/);
  assert.match(at(count(0, "first", 16, { of: 35 }), 24), /^Count all 40 each time/);
  assert.equal(verdict(count(0, "first", 18), count(14, "retest", 10, { of: 20 })), "short");
  assert.equal(settleWords(plan([count(0, "first", 18), count(14, "retest", 24)]), day(15), true), "", "the player isn't told what they can't change");
});

test("a gap that is only short of the higher bar isn't called one that luck often gives", () => {
  const p = addCount(close, more(15, "retest", 25));
  assert.equal(verdictWords(outcome(p)!), "Too close to call. With sets added, it takes a bigger gap than this.");
  assert.equal(verdictWords(outcome(close)!), VERDICT_WORDS.level);
  assert.equal(verdictWords(outcome(addCount(close, more(15, "retest", 27)))!), VERDICT_WORDS.up);
});

test("the address and the kept balls of an added set are its own", () => {
  assert.deepEqual(parseRoute("#/p/abcd1234/count/retest/more"), { to: "count", id: "abcd1234", kind: "retest", other: false, add: true });
  assert.deepEqual(parseRoute("#/p/abcd1234/count/retest"), { to: "count", id: "abcd1234", kind: "retest", other: false });
  const open = { id: "abcd1234", kind: "retest", marks: "ioi" };
  const s = parseStore(JSON.stringify({ coach: "Sam", plans: [close], open: { ...open, add: true }, held: [open] }));
  assert.deepEqual([s.open?.add, s.held?.length], [true, 1]);
});
