// The coach page's plain logic. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/plan.test.ts
// Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { FLOOR, SHOT_IDS, drawnFloor } from "../ghost/target/target";
import { depthWords } from "../ghost/target/words";
import { FIXES, FIX_IDS } from "./fixes";
import {
  coached, sameWords,
  DAY_MS, EMPTY_STORE, LIMITS, QUIET_DAYS, SIZE_IDS, addCount, carryOver, clean, courtSide, decode, dropCount, encode, firstOf, floorFor, gained, merge, nameless, needsYou, nextRetest, otherOf, parseRoute, parseStore, refresh, whole,
  asTeam, applied, dropOpen, dropPlan, dropTeam, filmsToo, hasTwin, isTeam, joined, joinedBefore, keepOpen, keepsFor, marksIn, membersOf, peopleIn, peopleOf, planOf, plansOf, takeIn, tapped, teamFrom, putPlan, putTeam, readPlan, retestOf, teamsOf, sortPlans, stateOf, targetOf, theirNext, verdict, wasRemoved, dropPlayer, onThisPhone, type Count, type Kind, type Plan, type Store, type Team,
} from "./plan";
import { countMessage } from "./practice-words";
import { samplePlans } from "./sample";
import { isLatest, type Still } from "./stills";
import { capital, countWords, lineFor, nextWords, nudge, outcome, planMessage, resultMessage, retestName, shotWords, sportOf, tapeWords, targetWords, teamMessage } from "./words";

const T0 = 29_000_000 * 60_000; // a whole minute, as every kept time is
const day = (n: number) => T0 + n * DAY_MS;
const count = (n: number, kind: Kind, hit: number, of = kind === "practice" ? 20 : 40): Count => ({ at: day(n), kind, hit, of });
const plan = (over: Partial<Plan> = {}): Plan => ({
  id: "abcd1234", made: T0, coach: "Sam", player: "Zoë", hand: "right", aim: { on: "court", stroke: "backhand", shot: "drop", size: "big" },
  fix: "firm_wrist", cue: FIXES.find((f) => f.id === "firm_wrist")!.cue, drill: "My own drill", gap: 2, other: "", counts: [], ...over,
});
const golf = plan({ id: "golf0001", aim: { on: "words", shot: "7-iron", target: "Within 10 yards of the flag" }, fix: null, cue: "Finish tall.", drill: "", hand: "left" });

test("a player moves from the first count to the re-test to the second check", () => {
  const at = (p: Plan, n: number) => stateOf(p, day(n));
  assert.equal(at(plan(), 0), "start");
  const first = plan({ counts: [count(0, "first", 14)] });
  assert.equal(at(first, QUIET_DAYS - 1), "practising");
  assert.equal(at(first, QUIET_DAYS), "quiet");
  assert.equal(at(addCount(first, count(7, "practice", 9)), QUIET_DAYS), "practising");
  assert.equal(nextRetest(first), day(14));
  assert.equal(at(first, 14), "retest");
  assert.equal(retestName(first), "Re-test");
  const second = addCount(first, count(15, "retest", 25));
  assert.equal(nextRetest(second), day(28), "the second check is counted from the first count, not from a late re-test");
  assert.equal(at(second, 20), "waiting");
  assert.equal(at(second, 28), "retest");
  assert.equal(retestName(second), "Second check");
  assert.equal(at(addCount(second, count(29, "retest", 26)), 60), "done");
  assert.equal(at({ ...first, ended: true }, 14), "done");
  assert.equal(nextRetest(plan({ gap: 4, counts: [count(0, "first", 14)] })), day(28));
});

test("days are counted by the calendar, not in blocks of 24 hours", () => {
  const time = (d: number, h: number) => new Date(2026, 11, d, h).getTime();
  const evening = { ...golf, counts: [{ at: time(1, 19), kind: "first" as const, hit: 9, of: 40 }] };
  assert.equal(lineFor(evening, time(2, 8)), "Last count yesterday, re-test in 13 days");
  assert.equal(stateOf(evening, time(14, 23)), "quiet");
  assert.equal(stateOf(evening, time(15, 7)), "retest", "due from the morning of its day, though the first count was at 7 pm");
  assert.equal(lineFor(evening, time(15, 7)), "Re-test is due today");
  assert.equal(lineFor(evening, time(16, 7)), "Re-test was due 15 Dec");
});

test("whoever needs the coach comes first", () => {
  const p = (id: string, ...counts: Count[]) => plan({ id, counts });
  const list = [p("going", count(-2, "first", 10)), p("quiet", count(-9, "first", 10)), p("start"), p("due1", count(-15, "first", 10)), p("later", count(-15, "first", 10), count(-1, "retest", 12))];
  assert.deepEqual(sortPlans(list, day(0)).map((x) => x.id), ["due1", "quiet", "start", "going", "later"]);
});

test("a change is only called one when luck rarely gives it", () => {
  const v = (a: number, b: number) => verdict(count(0, "first", a), count(14, "retest", b));
  assert.equal(v(14, 25), "up"); // Fisher's exact test, two-sided: p = 0.025
  assert.equal(v(18, 20), "level");
  assert.equal(v(25, 14), "down");
  assert.equal(v(14, 14), "level");
});

test("a count stopped early is never called progress", () => {
  const first = count(0, "first", 14);
  assert.equal(verdict(first, { ...first, kind: "retest", hit: 4, of: 4 }), "short");
  assert.equal(verdict(first, { ...first, kind: "retest", hit: 29, of: 29 }), "short");
  assert.equal(verdict(first, { ...first, kind: "retest", hit: 24, of: 30 }), "up");
  assert.equal(verdict({ ...first, hit: 1, of: 5 }, count(14, "retest", 38)), "short");
});

test("a player on their own films and counts first, and the coach answers before they practise", () => {
  const p = { ...golf, remote: true, cue: "", drill: "", counts: [] as Count[] };
  assert.deepEqual([stateOf(p, day(0)), theirNext(p, day(0)), needsYou(stateOf(p, day(0)))], ["start", "first", false]);
  assert.match(nudge(p, day(0), "u"), /^Hi Zoë, film yourself hitting your 7-iron 10 times, then count 40 at the target, and send me both\./);
  const sent = { ...p, counts: [count(0, "first", 9)] };
  assert.deepEqual([stateOf(sent, day(1)), theirNext(sent, day(1)), needsYou(stateOf(sent, day(1)))], ["fix", null, true]);
  assert.equal(lineFor(sent, day(1)), "Their first count came yesterday");
  assert.equal(countMessage(sent, sent.counts[0], "u"), "Zoë: 9 of 40 in, 7-iron. My video is on its way. u");
  const set = { ...sent, cue: "Finish tall." };
  assert.deepEqual([stateOf(set, day(1)), theirNext(set, day(1))], ["practising", "practice"]);
  assert.deepEqual([stateOf(set, day(14)), theirNext(set, day(14))], ["retest", "retest"]);
  assert.match(nudge(set, day(14), "u"), /Film 10 from the same spot first/);
  // On the day of the re-test they count it, answered or not. The coach still owes them the fix.
  assert.deepEqual([stateOf(sent, day(13)), theirNext(sent, day(13))], ["fix", null]);
  assert.deepEqual([stateOf(sent, day(14)), theirNext(sent, day(14)), needsYou(stateOf(sent, day(14)))], ["fix", "retest", true]);
  const again = { ...sent, counts: [...sent.counts, count(14, "retest", 12)] };
  assert.deepEqual([theirNext(again, day(15)), theirNext(again, day(28))], [null, "retest"], "then nothing until the second check");
  // A player whose coach counts with them is only ever asked for practice.
  assert.deepEqual([theirNext(plan(), day(0)), theirNext({ ...golf, counts: [count(0, "first", 9)] }, day(14))], ["practice", "practice"]);
});

test("a plan survives its link, whole", () => {
  const p = plan({ other: "forehand drop", counts: [count(0, "first", 14), { ...count(0, "first", 20), other: true }, count(3, "practice", 0), count(14, "retest", 40), { ...count(14, "retest", 21), other: true }] });
  for (const x of [p, golf, { ...p, sample: true, ended: true }, { ...golf, remote: true, cue: "", drill: "" }, ...samplePlans(day(40))]) {
    assert.deepEqual(decode(encode(x)), x);
    assert.match(encode(x), /^[\w-]+$/);
  }
  assert.deepEqual(otherOf(p) && [otherOf(p)!.before.hit, otherOf(p)!.after.hit], [20, 21]);
  assert.equal(firstOf(p)?.hit, 14, "the shot that isn't coached never stands in for the one that is");
  assert.equal(retestOf(p)?.hit, 40);
  assert.ok(encode(plan({ drill: FIXES.find((f) => f.id === "firm_wrist")!.drill })).length < 160, "a plan from the list makes a short link");
});

test("the name comes off a result, and out of its link", () => {
  const p = plan({ player: "Zebedee", counts: [count(0, "first", 14), count(14, "retest", 25)] });
  const bare = nameless(p);
  assert.equal(decode(encode(bare))!.player, "");
  assert.ok(!Buffer.from(encode(bare), "base64url").toString().includes("Zebedee"));
  assert.ok(!resultMessage(bare, "u").includes("Zebedee"));
  const joinedUp = { ...p, id: "zebid123", team: { id: "team0001", name: "Zebras" }, counts: [...p.counts, { ...count(3, "practice", 9), at: day(3) + 60_000 }, count(3, "practice", 11)] };
  const link = encode(nameless(joinedUp));
  assert.doesNotMatch(Buffer.from(link, "base64url").toString(), /zebid123|team0001|Zebras/);
  const read = decode(link)!;
  assert.equal(read.counts.length, 4, "two on one day are still two");
  const dates = (q: Plan) => q.counts.map((c) => new Date(c.at).toDateString()).sort();
  assert.deepEqual(dates(read), dates(joinedUp));
  assert.ok(read.counts.every((c) => new Date(c.at).getHours() === 12));
});

test("a coach who leaves the name off finds it still off, and no link says so", () => {
  const p = plan({ nameOff: true });
  assert.equal(parseStore(JSON.stringify({ ...EMPTY_STORE, plans: [p] })).plans[0].nameOff, true);
  assert.deepEqual(decode(encode(p)), plan());
});

test("the swing beside a re-test's number is the one filmed with it", () => {
  const after = (of?: number) => ({ of }) as Still;
  const [one, two] = [count(14, "retest", 22), count(28, "retest", 40)];
  assert.deepEqual([isLatest(after(one.at), [one]), isLatest(after(one.at), [one, two]), isLatest(after(two.at), [one, two])], [true, false, true]);
  assert.deepEqual([isLatest(after(), [one]), isLatest(after(), [one, two])], [true, false], "a picture from before this was kept: right while there is only one it could be from");
});

test("a link that was cut, made up or stuffed is refused or cleaned", () => {
  const code = encode(plan({ counts: [count(0, "first", 14)] }));
  const raw = (v: unknown) => Buffer.from(JSON.stringify(v)).toString("base64url");
  for (const bad of ["", "x", code.slice(0, -9), raw([]), raw({}), raw([2, "abcd1234"]), raw([1, "../../x", 29_000_000, 0, "", "", [0, "drop", 1]]), raw([1, "abcd1234", 29_000_000, 0, "", "", [0, "smash", 1]]), raw(null), "A".repeat(20_000)]) assert.equal(decode(bad), null, bad.slice(0, 30));
  const odd = decode(raw([1, "abcd1234", 29_000_000, 0, "S\u202eam\n\u0000", "x".repeat(500), [0, "drop", 7], "nope", "<b>hi</b>", 5, 99, {}, [[0, "f", 41, 40], [0, "f", -1, 40], [0, "f", 5, 900], [0, "z", 5, 40], [0, "f", 5, 40], "x", [1e99, "p", 1, 20]]]))!;
  assert.equal(odd.coach, "S am");
  assert.equal(odd.player.length, LIMITS.name);
  assert.equal(odd.cue, "<b>hi</b>", "kept as plain text: the page never draws it as HTML");
  assert.deepEqual([odd.fix, odd.drill, odd.gap, odd.other, odd.aim.on === "court" && odd.aim.size], [null, "", 2, "", "standard"]);
  assert.deepEqual(odd.counts.map((c) => c.hit), [5]);
});

test("counts from two phones come together once each", () => {
  const coach = plan({ cue: "New words", counts: [count(0, "first", 14)] });
  const player = plan({ cue: "Old words", counts: [count(0, "first", 14), count(3, "practice", 9), count(6, "practice", 12)] });
  const both = merge(coach, player);
  assert.equal(both.cue, "New words");
  assert.deepEqual(both.counts.map((c) => c.hit), [14, 9, 12]);
  assert.equal(gained(coach, both), 2);
  assert.equal(gained(both, merge(both, player)), 0);
});

test("the coach's answer stays when the player comes back by the link from before it", () => {
  const first = plan({ cue: "", fix: null, remote: true, counts: [] });
  const asked = plan({ cue: "", fix: null, remote: true, counts: [count(0, "first", 14)] });
  const answer = { ...asked, cue: "Racket up early.", drill: "Shadow it ten times." };
  const kept = refresh(asked, answer);
  assert.equal(kept.cue, "Racket up early.");
  assert.ok(!sameWords(asked, kept), "so it's kept as soon as it's opened");
  const back = refresh(addCount(kept, count(3, "practice", 9)), first);
  assert.deepEqual([back.cue, back.drill, back.counts.map((c) => c.hit)], ["Racket up early.", "Shadow it ten times.", [14, 9]]);
  assert.ok(sameWords(kept, back), "and there is nothing new to keep");
  assert.equal(refresh(kept, { ...answer, cue: "Turn first." }).cue, "Turn first.", "new words still win");
});

test("a player's own shot stays with the coach who took them on", () => {
  const own = plan({ coach: "", player: "", cue: "", fix: null, remote: true, noVideo: true, solo: true, counts: [count(0, "first", 12)] });
  const taken = { ...coached({ ...own, player: "Ana" }, "Sam"), cue: "Racket up early." };
  const kept = refresh(own, decode(encode(taken))!);
  assert.deepEqual([kept.coach, kept.player, kept.cue, kept.solo], ["Sam", "Ana", "Racket up early.", undefined]);
  const back = refresh(kept, decode(encode({ ...own, cue: "My own words" }))!);
  assert.deepEqual([back.coach, back.player, back.cue, back.solo], ["Sam", "Ana", "Racket up early.", undefined]);
  assert.equal(refresh({ ...own, cue: "My own words" }, { ...taken, cue: "" }).coach, "Sam", "even one who hasn't said what to fix yet");
});

test("a link never changes a count this phone already has, or pushes out the ones that matter", () => {
  const mine = plan({ cue: "Old words", counts: [count(0, "first", 14), count(3, "practice", 9), count(14, "retest", 18)] });
  const link = plan({ cue: "New words", counts: [count(0, "first", 40), count(14, "retest", 40)] });
  assert.deepEqual(merge(mine, link).counts, mine.counts);
  assert.deepEqual(refresh(mine, link), { ...mine, cue: "New words" }, "the coach's latest words, and this phone's counts");
  const stuffed = plan({ counts: Array.from({ length: LIMITS.counts }, (_, i) => count(20 + i, "practice", 1)) });
  const both = merge(mine, stuffed);
  assert.equal(both.counts.length, LIMITS.counts);
  assert.deepEqual([firstOf(both)?.hit, retestOf(both)?.hit], [14, 18]);
  assert.equal(both.counts.at(-1)?.at, day(19 + LIMITS.counts), "the oldest practice is what makes room");
  const tests = plan({ counts: Array.from({ length: LIMITS.counts }, (_, i) => count(20 + i, "retest", 1)) });
  assert.equal(firstOf(merge(mine, tests))?.hit, 14);
});

test("a link from before the fix, such as the one in their calendar, doesn't take the fix away", () => {
  const asked = { ...golf, remote: true, fix: null, cue: "", drill: "", counts: [count(0, "first", 9)] };
  const link = decode(encode(asked))!;
  const kept: Plan = { ...asked, fix: "hold_wrist_cock", cue: "Racket up early.", drill: "Shadow swings.", practice: { at: day(2), step: 1 }, counts: [...asked.counts, count(4, "practice", 9)] };
  const same = (p: Plan) => [p.fix, p.cue, p.drill, p.practice, p.counts.length];
  assert.deepEqual(same(refresh(kept, link)), ["hold_wrist_cock", "Racket up early.", "Shadow swings.", { at: day(2), step: 1 }, 2]);
  assert.equal(theirNext(refresh(kept, link), day(14)), "retest");
  // One fix for a whole team asks nobody for a video, and an older link that did doesn't start asking again.
  assert.equal(filmsToo(refresh({ ...kept, noVideo: true }, link)), false);
  // A link that has a fix is the coach's latest word on it, and the first one to bring any is taken whole.
  assert.equal(refresh(kept, { ...link, cue: "Finish tall." }).cue, "Finish tall.");
  assert.deepEqual(same(refresh(asked, kept)), same(kept));
});

test("a count the coach takes out stays out, on both phones", () => {
  const wrong = count(0, "practice", 3), good = count(2, "first", 14), other = { ...count(2, "first", 20), other: true as const };
  const theirs = [wrong, good, other].reduce(addCount, plan());
  const mine = dropCount(theirs, wrong);
  assert.deepEqual(mine.counts, [good, other]);
  assert.deepEqual(merge(mine, theirs).counts, [good, other], "the player's next link still has it");
  assert.equal(gained(mine, merge(mine, theirs)), 0);
  const sent = decode(encode(mine))!;
  assert.deepEqual(sent, mine, "the link says which");
  assert.deepEqual(refresh(theirs, sent).counts, [good, other], "the player's phone takes it out too");
  assert.deepEqual(refresh(refresh(theirs, sent), decode(encode(theirs))!).counts, [good, other], "and an older link doesn't bring it back");
  assert.deepEqual(merge(theirs, mine).counts, theirs.counts, "a link that comes in never takes one off the coach");
  assert.deepEqual(dropCount(theirs, other).counts, [wrong, good], "only the one that was picked");
  assert.deepEqual(addCount(mine, wrong), theirs, "counted again, it is back");
  assert.equal(nameless(mine).out, undefined);
  const kept = parseStore(JSON.stringify({ coach: "", plans: [{ ...mine, out: [...mine.out!, { at: "x" }, null] }], open: null })).plans[0];
  assert.deepEqual(kept, mine);
  assert.deepEqual(decode(encode({ ...mine, team: { id: "team1", name: "Firsts" } }))!.out, mine.out);
});

test("a link still opens with a chat's full stop on the end, and says so when it can't be read", () => {
  const code = encode(plan());
  for (const h of [`#plan=${code}.`, `#plan=${code})`, `#plan%3D${code}`, `#plan=${code}%20`]) assert.deepEqual(parseRoute(h), { to: "plan", code }, h);
  assert.deepEqual(parseRoute("#team=abc."), { to: "join", code: "abc" });
  assert.deepEqual(parseRoute("#plan="), { to: "plan", code: "" });
  assert.equal(decode(""), null);
});

test("an emoji made of several stays one", () => {
  for (const name of ["👩‍👧 Ana", "England 🏴󠁧󠁢󠁥󠁮󠁧󠁿", "می‌خواهم"]) assert.equal(clean(name, 40), name);
  for (const nothing of ["\u200D", " \u200C \u200D", "\u202E", "\u{E0067}\u{E007F}"]) assert.equal(clean(nothing, 40), "", JSON.stringify(nothing));
  assert.equal(clean("A\u202Eb\u200D", 40), "A b");
});

test("half an emoji in a name can't break the page that shows it", () => {
  const cut = plan({ player: "x".repeat(LIMITS.name - 1) + "\u{1F3BE}", coach: "Sam \ud83c" });
  const read = readPlan(cut)!;
  assert.deepEqual([read.player, read.coach], ["x".repeat(LIMITS.name - 1), "Sam "]);
  assert.doesNotThrow(() => encodeURIComponent(whole(planMessage(cut, "u"))));
  assert.equal(whole("Zoë \u{1F3BE}"), "Zoë \u{1F3BE}");
});

test("the next fix on the same shot starts from the last re-test", () => {
  const p = plan({ counts: [count(0, "first", 14), count(14, "retest", 18)] });
  assert.deepEqual(carryOver(p, { ...p.aim }), [{ ...count(14, "retest", 18), kind: "first" }]);
  assert.deepEqual(carryOver(p, { on: "court", stroke: "backhand", shot: "drop", size: "small" }), [], "a different box is a different count");
  assert.deepEqual(carryOver(plan(), plan().aim), []);
});

test("the address picks the screen", () => {
  const to = (h: string) => parseRoute(h);
  assert.deepEqual(to(""), { to: "home" });
  assert.deepEqual(to("#/players"), { to: "players" });
  assert.deepEqual(to("#/new"), { to: "new" });
  assert.deepEqual(to("#/new/abcd1234"), { to: "new", from: "abcd1234" });
  assert.deepEqual(to("#/p/abcd1234"), { to: "player", id: "abcd1234", news: 0 });
  assert.deepEqual(to("#/p/abcd1234/new/2"), { to: "player", id: "abcd1234", news: 2 });
  assert.deepEqual(to("#/p/abcd1234/new/x"), { to: "player", id: "abcd1234", news: 0 });
  assert.deepEqual(to("#/p/abcd1234/result"), { to: "card", id: "abcd1234" });
  assert.deepEqual(to("#/p/abcd1234/result/after"), { to: "card", id: "abcd1234", pick: "after" });
  assert.deepEqual(to("#/p/abcd1234/result/x"), { to: "card", id: "abcd1234" });
  assert.deepEqual(to("#/p/abcd1234/reply"), { to: "reply", id: "abcd1234" });
  assert.deepEqual(to("#/p/abcd1234/edit"), { to: "new", edit: "abcd1234" });
  assert.deepEqual(to("#/p/abcd1234/count/retest/other"), { to: "count", id: "abcd1234", kind: "retest", other: true });
  assert.deepEqual(to("#/p/abcd1234/count/zz"), { to: "count", id: "abcd1234", kind: "practice", other: false });
  assert.deepEqual(to("#counts=ab-_9"), { to: "counts", code: "ab-_9" });
  assert.deepEqual(to("#nonsense"), { to: "home" });
});

test("the address of a session, and what a broken one falls back to", () => {
  const at = (rest: string) => parseRoute(`#/team/team0001/session${rest}`);
  const session = { to: "session", id: "team0001" };
  assert.deepEqual(at(""), { ...session, on: "courts" });
  assert.deepEqual(at("/at/abcd1234"), { ...session, on: "at", who: "abcd1234" });
  assert.deepEqual(at("/count/abcd1234/retest"), { ...session, on: "count", who: "abcd1234", kind: "retest" });
  assert.deepEqual(at("/code"), { ...session, on: "code" });
  assert.deepEqual(at("/code/abcd1234"), { ...session, on: "code", who: "abcd1234" });
  assert.deepEqual(at("/end"), { ...session, on: "end" });
  assert.equal((at("/count/abcd1234/zz") as { kind?: string }).kind, undefined, "and with no kind, the courts are shown");
  assert.deepEqual(at("/nonsense"), { ...session, on: "courts" });
});

test("the address of a team, a team's link and the video counter", () => {
  assert.deepEqual(parseRoute("#team=abc-_1"), { to: "join", code: "abc-_1" });
  assert.deepEqual(parseRoute("#/team/team0001/new/abcd1234"), { to: "team", id: "team0001", from: "abcd1234" });
  assert.deepEqual(parseRoute("#/new-team"), { to: "new-team" });
  assert.deepEqual(parseRoute("#/new-team/team0001"), { to: "new-team", id: "team0001" });
  assert.deepEqual(parseRoute("#/film"), { to: "film" });
  assert.deepEqual(parseRoute("#/shots"), { to: "shots" });
});

test("the pages for someone new, beside the team screen that has nearly the same address", () => {
  assert.deepEqual(parseRoute("#/about"), { to: "page", page: "front" });
  for (const page of ["coach", "play", "team"] as const) assert.deepEqual(parseRoute(`#/${page}`), { to: "page", page });
  assert.deepEqual(parseRoute("#/team/team0001"), { to: "team", id: "team0001" });
});

test("what this browser keeps is read back, and anything broken is left out", () => {
  const s = { coach: "Sam", plans: [plan(), golf], open: { id: golf.id, kind: "practice" as const, marks: "iio" } };
  assert.deepEqual(parseStore(JSON.stringify(s)), s);
  for (const raw of [null, "", "{", "3", "null"]) assert.deepEqual(parseStore(raw), EMPTY_STORE);
  const mixed = parseStore(JSON.stringify({ coach: 4, plans: [plan(), { id: "bad" }, plan(), null], open: { id: "abcd1234", kind: "practice", marks: "xyz" } }));
  assert.deepEqual([mixed.coach, mixed.plans.length, mixed.open], ["", 1, null]);
  assert.equal(readPlan({ ...plan(), made: "2026" }), null);
});

test("the first real player clears the made-up ones away", () => {
  const s = { ...EMPTY_STORE, plans: samplePlans(day(40)) };
  assert.equal(putPlan(s, { ...s.plans[0], cue: "x" }).plans.length, s.plans.length);
  assert.deepEqual(putPlan(s, golf).plans.map((p) => p.id), [golf.id]);
  assert.equal(planOf(putPlan(putPlan(s, golf), { ...golf, cue: "New" }), golf.id)?.cue, "New");
});

test("the made-up players show one of each thing the page is for", () => {
  const now = day(40);
  const states = samplePlans(now).map((p) => stateOf(p, now));
  assert.deepEqual(states, ["fix", "retest", "quiet", "waiting", "waiting"]);
  assert.deepEqual(samplePlans(now).map((p) => outcome(p)?.means), [undefined, undefined, undefined, "up", "level"]);
  assert.ok(samplePlans(now).every((p) => p.sample));
});

test("a box is where its words say, at every size", () => {
  // World Squash's court: 9.75 m long, the short line's near edge 4.26 m from the back wall, a 1.6 m box, 50 mm lines.
  const line = 9.75 - 4.26 + 1.6 + 0.05;
  assert.ok(Math.abs(FLOOR.box_end_m - line) < 0.001);
  const long = new Set(["straight-drive", "cross-court-drive", "volley-drive", "lob"]);
  for (const shot of SHOT_IDS) {
    for (const size of SIZE_IDS) {
      const aim = { on: "court", stroke: "forehand", shot, size } as const;
      const d = drawnFloor(floorFor(aim));
      const words = `${targetWords({ aim })}. ${tapeWords({ aim })}`;
      const deep = long.has(shot);
      const far = shot === "cross-court-drive" || shot === "boast";
      assert.ok(Math.abs(d.near_m - (deep ? line : 0)) < 0.011, `${shot} ${size} starts at ${d.near_m}`);
      assert.ok(d.far_m < (deep ? 9.75 - 0.4 : 5.44), `${shot} ${size} ends at ${d.far_m}`);
      assert.ok(Math.abs(far ? d.hi_m - 6.4 : d.lo_m) < 0.011, `${shot} ${size} is off its side wall`);
      assert.equal(/deep, behind the service box/.test(words) && /starting at the back line of the service box/.test(words), deep, words);
      assert.equal(/short, at the front wall/.test(words) && /starting at the front wall/.test(words), !deep, words);
      assert.equal(/the far side wall/.test(words), far, words);
      assert.match(words, /A ball on the tape is in\./);
      assert.equal(/One on the painted line is out\./.test(words), deep, words); // only a deep box has a painted edge
      assert.match(depthWords(floorFor(aim)), deep ? /^deep, behind the service box$/ : /^short, near the front wall$/);
      const [wide, back] = (/is ([\d.]+) m wide and ([\d.]+) m long/.exec(words) ?? []).slice(1).map(Number);
      assert.ok(Math.abs(wide - (d.hi_m - d.lo_m)) < 0.051 && Math.abs(back - (d.far_m - d.near_m)) < 0.051, words);
    }
  }
});

test("every box is on the court, and bigger is bigger", () => {
  for (const shot of SHOT_IDS) {
    const [small, standard, big] = SIZE_IDS.map((size) => floorFor({ shot, size }));
    assert.ok(small.half_width_m < standard.half_width_m && standard.half_width_m < big.half_width_m, shot);
    for (const f of [small, standard, big]) assert.ok(f.x_m - f.half_width_m > -0.06 && f.x_m + f.half_width_m < 6.46, `${shot} ${JSON.stringify(f)}`);
    assert.deepEqual(targetOf({ on: "court", stroke: "forehand", shot, size: "standard" }).parts, ["floor"]);
  }
  assert.deepEqual([courtSide("right", "forehand"), courtSide("right", "backhand"), courtSide("left", "forehand"), courtSide("left", "backhand")], ["right", "left", "left", "right"]);
});

test("the words say what the plan says, in any sport", () => {
  assert.equal(shotWords(plan()), "backhand drop");
  assert.match(targetWords(plan()), /short, at the front wall, by the side wall/);
  assert.equal(targetWords(golf), "Within 10 yards of the flag");
  const due = { ...golf, counts: [count(0, "first", 9)] };
  assert.equal(nudge(due, day(14), "u"), "Hi Zoë, your first 7-iron count was 9 of 40. It's time to count again and see if it moved. When are you next free?");
  assert.equal(lineFor(due, day(14)), "Re-test is due today");
  assert.equal(lineFor(due, day(0)), "Last count today, re-test in 14 days");
  assert.match(lineFor(due, day(16)), /^Re-test was due \d+ \w+$/);
  assert.equal(planMessage(golf, "u"), 'Hi Zoë, here\'s your one thing to work on: "Finish tall." Count 20 balls twice a week and send me the number. u');
  assert.equal(countMessage(golf, count(3, "practice", 9), "u"), "Zoë: 9 of 20 in, 7-iron. u");
  assert.equal(resultMessage({ ...due, counts: [...due.counts, count(14, "retest", 21)] }, "u"), "Zoë's 7-iron: 9 of 40, then 21 of 40. u");
  assert.equal(capital(""), "");
});

test("every fix has words that fit the form", () => {
  assert.deepEqual(FIXES.map((f) => f.id), [...FIX_IDS]);
  for (const f of FIXES) assert.ok(f.cue.length <= LIMITS.cue && f.drill.length <= LIMITS.drill, f.id);
});

const team: Team = { ...plan({ id: "team0001", player: "", hand: "right", fix: null, cue: "", drill: "", remote: true }), team: { id: "team0001", name: "Imperial squash" } };

test("a team's link puts each player in under their own name, and their count comes back to the team", () => {
  const opened = decode(encode(team));
  assert.ok(isTeam(opened));
  assert.deepEqual(opened, team);
  const [zoe, sam] = [joined(opened, "Zoë", "left"), joined(opened, "Sam", "right")];
  assert.notEqual(zoe.id, sam.id);
  assert.deepEqual([zoe.player, zoe.hand, zoe.team, zoe.aim, zoe.counts], ["Zoë", "left", team.team, team.aim, []]);
  assert.equal(isTeam(zoe), false);
  const back = decode(encode(addCount(zoe, count(0, "first", 14))))!;
  assert.deepEqual([back.id, back.team, back.counts.length], [zoe.id, team.team, 1]);
  const store = putPlan(putTeam(EMPTY_STORE, team), back);
  assert.deepEqual(membersOf(store, team.id).map((p) => p.player), ["Zoë"]);
  assert.deepEqual(parseStore(JSON.stringify(store)), store);
  const without = dropTeam(store, team.id);
  assert.deepEqual(without, { ...EMPTY_STORE, teams: [], gone: [team.id, zoe.id] }); // written down, so an old link can't bring them back unasked
  assert.deepEqual(parseStore(JSON.stringify(without)).gone, [team.id, zoe.id]);
  assert.deepEqual(parseStore('{"gone":["<b>",7,"abcd1234"]}').gone, ["abcd1234"]);
  assert.deepEqual(dropPlan({ ...store, gone: [zoe.id, "abcd1234"] }, zoe.id).gone, ["abcd1234", zoe.id]);
});

test("the team's link brings a player back to their own plan, until the shot changes", () => {
  const mine = putPlan(putPlan(EMPTY_STORE, { ...joined(team, "Zoë", "left"), made: day(1) }), { ...joined(team, "Sam", "right"), made: day(2) });
  assert.deepEqual(joinedBefore(mine, team).map((p) => p.player), ["Sam", "Zoë"]);
  assert.deepEqual(joinedBefore(mine, { ...team, aim: golf.aim }), []);
  assert.deepEqual(joinedBefore(mine, { ...team, id: "team0002" }), []);
  const next = { ...joined(team, "zoë", "left"), made: day(9), cue: "Finish high." }; // her coach's next fix, on the same shot
  assert.deepEqual(joinedBefore(putPlan(mine, next), team).map((p) => p.id), [next.id, mine.plans.find((p) => p.player === "Sam")!.id]);
});

test("when a team changes shot, a player's last plan ends once they start the new one, and nobody else's does", () => {
  const at = (player: string, t: Team, on: number) => addCount({ ...joined(t, player, "right"), cue: "Finish high.", made: day(on) }, count(on, "first", 14));
  const [zoe, sam] = [at("Zoë", team, 0), at("Sam", team, 0)];
  const store = [zoe, sam].reduce(takeIn, putTeam(EMPTY_STORE, team));
  const alone = { ...at("Zoë", team, 3), aim: golf.aim }; // a second shot her coach gave only her
  assert.ok(takeIn(store, alone).plans.every((p) => !p.ended));
  const moved = { ...team, aim: golf.aim, made: day(5) } as Team;
  const after = takeIn(putTeam(store, moved), at("zoë ", moved, 6));
  assert.deepEqual(after.plans.filter((p) => p.ended).map((p) => p.id), [zoe.id]);
  assert.equal(after.plans.length, 3);
  assert.match(teamMessage(moved, after.plans, day(15), "x"), /the first count is in/); // Sam's re-test is on the old shot, which this link no longer opens
  const late = merge(planOf(after, zoe.id)!, addCount(zoe, count(15, "retest", 30))); // re-tested the old one after all
  assert.equal(retestOf(planOf(takeIn(after, late), zoe.id)!)?.hit, 30);
});

test("a captain's second phone knows the team from its players", () => {
  const store: Store = { ...EMPTY_STORE, plans: [{ ...joined(team, "Zoë", "left"), cue: "Only for Zoë", counts: [count(0, "first", 14)] }] };
  const [made] = teamsOf(store);
  assert.ok(isTeam(made));
  assert.deepEqual([made.id, made.team.name, made.aim, made.cue, made.counts], [team.id, "Imperial squash", team.aim, "", []]);
  assert.equal(teamsOf(putTeam(store, team)).length, 1);
});

test("a link from before teams, and one that lies about its team, still open", () => {
  const old = JSON.parse(Buffer.from(encode(plan()), "base64url").toString()) as unknown[];
  assert.equal(old.length, 13); // what every link sent so far has in it
  const code = (v: unknown) => Buffer.from(JSON.stringify(v)).toString("base64url");
  assert.deepEqual(decode(code(old)), plan());
  for (const bad of [7, "x", [], ["team0001"], ["TEAM", "A"], ["team0001", ""], [{}, {}]]) assert.equal(decode(code([...old, bad]))?.team, undefined);
  assert.equal(isTeam(decode(encode(plan()))), false);
});

test("a fix for the whole team needs no video from each player", () => {
  const whole = { ...team, cue: "Finish high.", noVideo: true };
  const p = joined(decode(encode(whole)) as Team, "Zoë", "left");
  assert.equal(filmsToo(p), false);
  assert.equal(filmsToo(joined(team, "Zoë", "left")), true);
  assert.equal(theirNext(p, day(0)), "first");
  const done = addCount({ ...p, made: T0 }, count(0, "first", 14));
  assert.equal(stateOf(done, day(1)), "practising");
  for (const text of [nudge(p, day(0), "x"), nudge(done, day(14), "x"), countMessage(done, done.counts[0], "x"), lineFor(p, day(0))]) assert.doesNotMatch(text, /film|video/i);
});

test("a team that only counts leaves nobody waiting for a fix or a video", () => {
  const only = { ...team, cue: "", fix: null, drill: "", noVideo: true } as Team;
  const p = { ...joined(decode(encode(only)) as Team, "Zoë", "left"), made: T0 };
  const done = addCount(p, count(0, "first", 14));
  assert.deepEqual([0, 9, 14].map((n) => stateOf(done, day(n))), ["practising", "practising", "retest"], "nobody was asked to practise, so nobody has gone quiet");
  assert.deepEqual([theirNext(p, day(0)), theirNext(done, day(1)), theirNext(done, day(14))], ["first", "practice", "retest"]);
  const texts = [nudge(p, day(0), "x"), nudge(done, day(14), "x"), planMessage(done, "x"), countMessage(done, done.counts[0], "x"), lineFor(p, day(0)), lineFor(done, day(1)), nextWords(done, "level")];
  for (const text of texts) assert.doesNotMatch(text, /film|video|change the fix|work on: /i);
  const twice = addCount(done, count(14, "retest", 24));
  assert.equal(stateOf(twice, day(15)), "waiting");
});

test("what a captain asks for later reaches everyone who has no fix of their own", () => {
  const store = [joined(team, "Zoë", "left"), { ...joined(team, "Sam", "right"), cue: "Only for Sam" }].map((p) => addCount({ ...p, made: T0 }, count(0, "first", 14))).reduce(takeIn, putTeam(EMPTY_STORE, team));
  const states = (s: Store) => s.plans.map((p) => stateOf(p, day(1)));
  assert.deepEqual(states(store), ["fix", "practising"]);
  const fixed = putTeam(store, { ...team, cue: "Finish high.", noVideo: true });
  assert.deepEqual(fixed.plans.map((p) => p.cue), ["Finish high.", "Only for Sam"]);
  assert.deepEqual(states(fixed), ["practising", "practising"]);
  const late = addCount({ ...joined(team, "Dan", "right"), made: T0 }, count(1, "first", 9)); // he joined from the link before the fix
  assert.equal(planOf(takeIn(fixed, late), late.id)?.cue, "Finish high.");
  assert.equal(filmsToo(asTeam(planOf(fixed, fixed.plans[0].id)!, team)), false, "a player who has the fix keeps it");
  assert.equal(filmsToo(asTeam({ ...late, noVideo: true }, team)), true, "and one who was only counting is asked for the video the team now sends");
});

test("a count is only kept by the phone it was sent to", () => {
  const zoe = addCount(joined(team, "Zoë", "left"), count(0, "first", 14));
  assert.equal(keepsFor(EMPTY_STORE, zoe), false);
  assert.equal(keepsFor(putTeam(EMPTY_STORE, team), zoe), true);
  assert.equal(keepsFor(putTeam(EMPTY_STORE, { ...team, id: "team0002", team: { id: "team0002", name: "Another" } }), zoe), false);
  assert.equal(keepsFor(putPlan(EMPTY_STORE, addCount(joined(team, "Sam", "right"), count(0, "first", 20))), zoe), true, "a second phone that has one of the team has the team");
  const alone = plan({ counts: [count(0, "first", 14)] });
  assert.equal(keepsFor(EMPTY_STORE, alone), false);
  assert.equal(keepsFor(putPlan(EMPTY_STORE, plan()), alone), true);
  assert.equal(keepsFor({ ...EMPTY_STORE, coach: " sam" }, alone), true);
  assert.equal(keepsFor({ ...EMPTY_STORE, coach: "Priya" }, alone), false);
  assert.equal(keepsFor(EMPTY_STORE, { ...alone, coach: "" }), false, "no name on either side is not a match");
});

test("a friend who opens a count can count theirs, without the first player's fix", () => {
  const zoe = { ...addCount(joined(team, "Zoë", "left"), count(0, "first", 14)), cue: "Only for Zoë", drill: "Hers" };
  const link = decode(encode(teamFrom(zoe as Plan & { team: Team["team"] })));
  assert.ok(isTeam(link));
  assert.deepEqual([link.id, link.team.name, link.aim, link.cue, link.drill, link.counts], [team.id, team.team.name, team.aim, "", "", []]);
});

test("two players with one name are two people, and one player with two shots is one", () => {
  const at = (player: string, over: Partial<Plan> = {}) => ({ ...joined(team, player, "right"), counts: [count(0, "first", 14)], ...over });
  const [ali, other] = [at("Ali"), at("ali ")];
  assert.equal(peopleIn([ali, other, at("Beth")]), 3);
  assert.deepEqual([ali, other, at("Beth")].map((p) => hasTwin([ali, other], p)), [true, true, false]);
  const next = [at("Ali", { ended: true }), at("Ali")]; // the next fix on the same shot
  assert.equal(peopleIn(next), 1);
  assert.equal(hasTwin(next, next[1]), false);
  assert.equal(peopleIn([at("Ali", { ended: true }), at("Ali", { aim: golf.aim })]), 1);
  assert.equal(peopleIn([at("Ali"), at("Ali", { counts: [] })]), 1, "somebody who hasn't counted isn't in the number");
});

test("a player can take themselves off a phone, and nobody else goes with them", () => {
  const mine = [joined(team, "Beth", "right"), { ...joined(team, "beth ", "right"), aim: golf.aim }, joined(team, "Dan", "left"), plan(), plan({ id: "next0001" }), golf];
  const store: Store = { ...EMPTY_STORE, plans: mine, open: { id: mine[1].id, kind: "first", marks: "ioi" } };
  assert.deepEqual(onThisPhone(store, team).map((p) => p.player.trim().toLowerCase()).sort(), ["beth", "dan"]);
  const without = dropPlayer(store, mine[0]);
  assert.deepEqual(without.plans.map((p) => p.id), mine.slice(2).map((p) => p.id), "both her shots go");
  assert.equal(without.open, null, "and the set she had started");
  assert.deepEqual(dropPlayer(store, plan()).plans.map((p) => p.id), mine.slice(0, 3).map((p) => p.id), "without a team, it's by the coach and the name");
  const nameless = [plan({ player: "" }), plan({ id: "other001", player: "" })];
  assert.deepEqual(dropPlayer({ ...EMPTY_STORE, plans: nameless }, nameless[0]).plans.map((p) => p.id), ["other001"], "with no name, only the plan that was open");
});

test("a set left half done says so on its button", () => {
  const store: Store = { ...EMPTY_STORE, open: { id: "abcd1234", kind: "first", marks: "ioiioi" } };
  assert.equal(countWords("first", tapped(store, "abcd1234", "first")), "Carry on, 6 of 40");
  assert.equal(countWords("practice", tapped(store, "abcd1234", "practice")), "Count 20 balls");
  assert.equal(countWords("first", tapped(store, "efgh5678", "first")), "Count 40 balls");
  assert.equal(tapped({ ...store, open: { ...store.open!, other: true } }, "abcd1234", "first"), 0);
});

test("a player who was removed only comes back when their coach says so", () => {
  const s = putPlan({ ...EMPTY_STORE, coach: "Sam" }, plan({ counts: [count(0, "first", 14)] }));
  const old = plan();
  assert.equal(keepsFor(s, old), true);
  const without = dropPlan(s, old.id);
  assert.deepEqual([keepsFor(without, old), wasRemoved(without, old), wasRemoved(without, golf)], [false, true, false], "though the link names this coach");
  const back = takeIn(without, old);
  assert.deepEqual([planOf(back, old.id)?.id, back.gone, wasRemoved(back, old)], [old.id, undefined, false]);
  const [zoe, bea] = ["Zoë", "Bea"].map((name) => joined(team, name, "left"));
  const none = dropTeam([zoe, bea].reduce(putPlan, putTeam({ ...EMPTY_STORE, coach: team.coach }, team)), team.id);
  assert.deepEqual([wasRemoved(none, zoe), wasRemoved(none, joined(team, "New", "left"))], [true, true], "a removed team stays gone when somebody else in it sends a count");
  assert.deepEqual(putPlan(none, zoe).gone, [bea.id]);
  assert.equal(dropPlan({ ...EMPTY_STORE, plans: samplePlans(day(40)) }, samplePlans(day(40))[0].id).gone, undefined);
});

test("removing a player takes the fixes they finished with them, and never somebody else's", () => {
  const [done, now] = [plan({ id: "sam00001", ended: true }), plan({ id: "sam00002" })];
  const other = plan({ id: "sam00003", aim: golf.aim, ended: true });
  const s = { ...EMPTY_STORE, plans: [done, now, other] };
  assert.deepEqual(plansOf(s, now).map((p) => p.id), ["sam00001", "sam00002"]);
  assert.deepEqual(plansOf({ ...s, plans: [...s.plans, plan({ id: "sam00004" })] }, now).map((p) => p.id), ["sam00002"], "two players with one name: nobody can say whose it was");
  assert.equal(peopleOf(s.plans), 1);
  assert.equal(peopleOf([now, plan({ id: "sam00004" }), golf]), 2);
});

test("the coach's cue ends as a sentence before the next one starts", () => {
  assert.match(planMessage(plan({ cue: "Finish high" }), "x"), /"Finish high"\. Count 20/);
  assert.match(planMessage(plan({ cue: "Finish high." }), "x"), /"Finish high\." Count 20/);
});

test("starting one player's count leaves another's as it was", () => {
  const people = ["Ali", "Bea", "Cal"].map((name) => ({ ...joined(team, name, "right"), made: T0 }));
  const [ali, bea, cal] = people;
  let s: Store = people.reduce(putPlan, putTeam(EMPTY_STORE, team));
  s = keepOpen(s, { id: ali.id, kind: "first", marks: "iio" });
  s = keepOpen(s, { id: bea.id, kind: "first", marks: "o" });
  s = keepOpen(s, { id: ali.id, kind: "practice", marks: "ii" });
  assert.deepEqual([tapped(s, ali.id, "first"), tapped(s, bea.id, "first"), tapped(s, ali.id, "practice"), tapped(s, cal.id, "first")], [3, 1, 2, 0]);
  assert.equal(marksIn(s, { id: ali.id, kind: "first", other: true }), "", "the shot that isn't coached is a set of its own");
  assert.deepEqual(parseStore(JSON.stringify(s)), s, "all of them are still there after a reload");
  const over = keepOpen(s, { id: ali.id, kind: "practice", marks: "" }); // finished, or every ball undone
  assert.deepEqual([tapped(over, ali.id, "practice"), tapped(over, ali.id, "first"), tapped(over, bea.id, "first")], [0, 3, 1]);
  assert.deepEqual([dropOpen(s, ali.id), dropPlan(s, ali.id)].map((x) => [tapped(x, ali.id, "first"), tapped(x, ali.id, "practice"), tapped(x, bea.id, "first")]), [[0, 0, 1], [0, 0, 1]]);
  const none = dropTeam(s, team.id);
  assert.deepEqual([none.open, none.held, none.plans], [null, undefined, []]);
  const lies = parseStore(JSON.stringify({ ...s, held: [{ id: 4, kind: "first", marks: "i" }, { id: "abcd1234", kind: "first", marks: "i".repeat(41) }, "x", null] }));
  assert.equal(lies.held, undefined);
});

test("the message to a team says what it needs next, and never one player's number", () => {
  const url = "https://ghost.example/#team=x";
  assert.match(teamMessage(team, [], day(0), url), /^Imperial squash: how many of 40 .* https:/);
  const people = [10, 20, 30].map((hit, i) => addCount({ ...joined(team, `P${i}`, "right"), made: T0 }, count(0, "first", hit)));
  assert.doesNotMatch(teamMessage(team, people.slice(0, 1), day(1), url), /%/);
  assert.match(teamMessage(team, people, day(1), url), /3 first counts are in, 50% on target/);
  assert.match(teamMessage(team, people.map((p) => ({ ...p, cue: "Finish high." })), day(14), url), /time to count 40 again/);
});

test("the sport is guessed from a shot in the coach's own words", () => {
  const of = (shot: string) => sportOf({ aim: { on: "words", shot, target: "In" } });
  assert.deepEqual(["7-iron", "Pitch from 40 yards", "first serve", "backhand cross-court", "padel lob", "juggling"].map(of), ["golf", "golf", "tennis", "tennis", "other", "other"]);
  assert.equal(sportOf(plan()), "squash");
});

test("a form left open changes only what was changed in it", () => {
  const opened = plan({ player: "Theo", cue: "Watch the ball", drill: "Ten slow ones", gap: 2, remote: true });
  const now: Plan = { ...opened, cue: "Snap the wrist", counts: [{ at: 1_800_000_000_000, kind: "first" as const, hit: 9, of: 40 }], nameOff: true };
  const kept = applied(now, opened, { ...opened, player: "Theodore" });
  assert.deepEqual(kept, { ...now, player: "Theodore" }); // the phone's new cue, and its count, are still there
  const words = applied(now, opened, { ...opened, drill: "Twenty" });
  assert.deepEqual([words.cue, words.drill], ["Watch the ball", "Twenty"]); // a cue and its drill go together
  const off = applied(now, opened, { ...opened, remote: undefined });
  assert.ok(!("remote" in off));
  assert.deepEqual(applied(now, opened, { ...opened }), now);
});
