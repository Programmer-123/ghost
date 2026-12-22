// Who is in a coach's week, why, when, and what each is sent. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/week.test.ts
// Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { FULL, fullPhone } from "@/tests/journeys/full-phone.mjs";
import { DAY_MS, EMPTY_STORE, PLANS_KEY, addCount, parseStore, stamp, type Ask, type Count, type Kind, type Plan, type Store, type Team } from "./plan";
import { messageFor, messaged, newsOf, praiseFor, teamLine, tell, toldWords, untell, waitingOn, weekLine, weekOf, whyLine, whyOf, WHYS, type Why } from "./week";

const ZONES = ["Europe/London", "Pacific/Auckland", "America/Los_Angeles", "Asia/Kolkata"];
/** Runs the same check as if the phone were in each of these places. */
const everywhere = (check: (zone: string) => void) => {
  const was = process.env.TZ;
  try { for (const zone of ZONES) { process.env.TZ = zone; check(zone); } } finally { if (was === undefined) delete process.env.TZ; else process.env.TZ = was; }
};
/** Nine o'clock that morning, wherever the phone is. */
const nine = (y: number, m: number, d: number, h = 9, min = 0) => new Date(y, m - 1, d, h, min).getTime();
const NOW = nine(2026, 12, 21); // a Monday
const URL = "https://example.test/#p=x";

const count = (ago: number, kind: Kind, hit: number, of = kind === "practice" ? 20 : 40): Count => ({ at: stamp(NOW - ago * DAY_MS), kind, hit, of });
const plan = (over: Partial<Plan> = {}): Plan => ({ id: "p1", made: stamp(NOW - 40 * DAY_MS), coach: "Sam", player: "Zoë", hand: "right", aim: { on: "court", stroke: "backhand", shot: "drop", size: "standard" }, fix: null, cue: "Racket up early.", drill: "", gap: 2, other: "", counts: [], ...over });
const store = (...plans: Plan[]): Store => ({ ...EMPTY_STORE, coach: "Sam", plans });
const why = (p: Plan, now = NOW) => whyOf(p, now, store(p));
const told = (p: Plan, about: Ask, at: number) => tell(store(p), p.id, about, at).plans[0];
const full = (now = NOW) => parseStore(JSON.stringify(fullPhone(now)[PLANS_KEY]));

test("25 players across three sports each land where they should, wherever the phone is", () => everywhere((zone) => {
  const now = nine(2026, 12, 21);
  const s = full(now);
  assert.equal(s.plans.length, 25);
  s.plans.forEach((p, i) => assert.equal(whyOf(p, now, s), FULL[i].want, `${zone}: ${p.player || "no name"}`));
  const w = weekOf(s, now);
  assert.equal(w.left.length + w.told.length + w.fine.length, 25, "everybody is in it once");
  assert.deepEqual(w.told.map((r) => r.plan.player), ["Isla", "Nadia"], "messaged two and three days ago");
  assert.deepEqual([w.due, w.quiet, w.counted, w.of], [6, 4, 13, 24]);
  assert.equal(weekLine(w), "6 re-tests due, 4 gone quiet, 13 counted.");
  const order = w.left.map((r) => r.why);
  assert.deepEqual([...new Set(order)], ["fix", "look", "retest", "soon", "result", "quiet", "start", "next"], "each reason's players are together");
  assert.equal(w.left.find((r) => r.why === "retest")!.plan.player, "Omar", "the one who has waited longest is first");
  assert.equal(w.fine[0].plan.player, "Grace", "the best count leads the good news");
}));

test("every line and every message holds up for every player, name or no name", () => {
  const s = full();
  for (const p of s.plans) {
    const w = whyOf(p, NOW, s);
    if (!w) continue;
    const line = whyLine(p, w, NOW);
    assert.ok(line && line.length < 90, `${p.player}: ${line}`);
    const said = messageFor(p, w, NOW, URL);
    assert.equal(said === null, w === "fix" || w === "look");
    for (const text of [line, said ?? "", said && messageFor({ ...p, player: "" }, w, NOW, URL, { book: "https://book.test/sam" })]) {
      assert.doesNotMatch(text || "", /undefined|NaN|null|[[\]]|\s{2,}|\.\.|\s[,.]|—/, text || "");
    }
    if (said && p.player) assert.ok(said.startsWith(`Hi ${p.player}, `), said);
  }
});

test("what each message says", () => {
  const s = full();
  const says = (name: string, own = {}) => { const p = s.plans.find((x) => x.player === name)!; return messageFor(p, whyOf(p, NOW, s)!, NOW, URL, own); };
  assert.equal(says("Lena"), `Hi Lena, how's the wedge from 60 yards going? Next time you're on, count 20 balls and send me the number. ${URL}`);
  assert.equal(says(""), `Hi, how's the backhand slice going? Next time you're on, count 20 balls and send me the number. ${URL}`);
  assert.equal(says("Priya"), "Hi Priya, your first backhand drop count was 11 of 40. It's time to count again and see if it moved. When are you next free?");
  assert.equal(says("Priya", { book: "https://book.test/sam" }), "Hi Priya, your first backhand drop count was 11 of 40. It's time to count again and see if it moved. Book a time here: https://book.test/sam");
  assert.equal(says("李小龍"), `Hi 李小龍, your first backhand down the line count was 15 of 40. It's time to count again and see if it moved. Film 10 from the same spot first, then count 40, and send me both. ${URL}`);
  assert.equal(says("Kit"), "Hi Kit, let's find a time to count your first 40 on your forehand drop. When are you next free?");
  assert.equal(says("Ana"), `Hi Ana, film yourself hitting your forehand cross-court 10 times, then count 40 at the target, and send me both. This shows you how: ${URL}`);
  assert.equal(says("Maya"), "Hi Maya, your forehand straight drive went from 14 of 40 to 25 of 40. Keep it going. When are you next free to start on the next thing?");
  assert.match(says("Josh")!, /^Hi Josh, your first serve re-test is in: 18 of 40 the first time, 20 of 40 this time\. That's too close to call, so keep going with the same cue\. We count again around /);
  assert.equal(says("Ísól"), "Hi Ísól, your driver re-test is in: 27 of 40 the first time, 16 of 40 this time. Let's look at it together. When are you next free?");
  assert.equal(says("Freddie"), "Hi Freddie, that's both checks done on your bunker shot: 10 of 40 at the start, 24 of 40 now. What do you want to work on next? When are you next free?");
});

test("the coach's own wording is used for everyone, and the ask and the link are always there", () => {
  const p = plan({ counts: [count(9, "first", 14)] });
  const own = { says: { quiet: "Alright [name] 👋", retest: "Test day, [name]. [last count] last time", praise: "Get in [name]! [what went well]" } };
  assert.equal(messageFor(p, "quiet", NOW, URL, own), `Alright Zoë 👋 Next time you're on, count 20 balls and send me the number. ${URL}`);
  assert.equal(messageFor(p, "soon", NOW, URL, own), "Test day, Zoë. 14 of 40 last time. When are you next free?");
  assert.equal(praiseFor(p, { at: NOW, best: false, line: "", did: "your count is in, 14 of 40 on your backhand drop" }, own), "Get in Zoë! Your count is in, 14 of 40 on your backhand drop");
  assert.equal(messageFor(plan({ player: "", counts: p.counts }), "quiet", NOW, URL, { says: { quiet: "[name]" } }), `Hi, how's the backhand drop going? Next time you're on, count 20 balls and send me the number. ${URL}`, "a wording that comes to nothing is as good as none");
});

test("praise says only what was counted", () => {
  const did = (...counts: Count[]) => newsOf(plan({ counts }), NOW);
  assert.equal(did(count(9, "first", 14)), null, "nothing in the last week");
  assert.equal(did(count(2, "first", 14)), null, "a first count isn't practice");
  assert.equal(did(count(9, "first", 14), count(1, "practice", 15))?.did, "15 of 20 on your backhand drop is your best yet, 75% in");
  assert.equal(did(count(9, "first", 20), count(1, "practice", 10))?.best, false, "the same share isn't better");
  assert.equal(did(count(9, "first", 20), count(1, "practice", 3, 3))?.best, false, "three balls can come out at anything");
  assert.equal(did(count(9, "first", 20), { ...count(1, "practice", 19), step: 0 })?.best, false, "a bigger target isn't the same count");
  assert.match(did(count(9, "first", 20), count(3, "practice", 9), count(1, "practice", 8))!.did, /^that's 2 counts in the last week, the last one 8 of 20 on your backhand drop/);
});

test("nobody is nudged twice, and they come back if nothing happens", () => {
  const quiet = plan({ gap: 4, counts: [count(9, "first", 14)] });
  assert.equal(why(quiet), "quiet");
  const asked = told(quiet, "quiet", NOW);
  assert.equal(messaged(asked, "quiet", NOW), true);
  assert.equal(weekOf(store(asked), NOW).left.length, 0);
  assert.equal(weekOf(store(asked), NOW).told.length, 1);
  assert.deepEqual([waitingOn(store(quiet), NOW).length, waitingOn(store(asked), NOW).length], [1, 0]);
  assert.equal(messaged(asked, "quiet", NOW + 6 * DAY_MS), true);
  assert.equal(messaged(asked, "quiet", NOW + 7 * DAY_MS), false, "a week later, with nothing back, they're on the list again");
  assert.deepEqual(untell(store(asked), quiet.id), store({ ...quiet, told: undefined }));
  assert.equal(whyOf(addCount(asked, { at: stamp(NOW + DAY_MS), kind: "practice", hit: 9, of: 20 }), NOW + DAY_MS, store()), null, "a count puts them back on track");
});

test("a message holds for what's less pressing, and never for what's more", () => {
  const p = plan({ counts: [count(14, "first", 14)] });
  const at = (about: Ask, w: Why, ago = 1) => messaged(told(p, about, NOW - ago * DAY_MS), w, NOW);
  assert.equal(at("quiet", "retest"), false, "asked how it's going on Friday, and the re-test is due today");
  assert.equal(at("retest", "quiet"), true, "asked to re-test, so they aren't also told it's gone quiet");
  assert.equal(at("praise", "quiet"), false);
  assert.equal(at("praise", "retest"), false);
  assert.equal(at("start", "next"), true);
  assert.equal(messaged(told(plan({ counts: [count(14, "first", 14), count(0, "practice", 9)] }), "retest", NOW - DAY_MS), "quiet", NOW), false, "they answered it");
  for (const w of WHYS) assert.equal(messaged(p, w, NOW), false, "nobody has been messaged");
  for (const w of ["fix", "look"] as const) assert.equal(at("quiet", w), false, "what's the coach's to do isn't done by a message");
});

test("how a re-test went is told once, by a message or by a lesson written up since", () => {
  const p = plan({ counts: [count(15, "first", 14), count(2, "retest", 25)] });
  assert.equal(why(p), "result");
  assert.equal(messaged(told(p, "result", NOW - DAY_MS), "result", NOW), true);
  assert.equal(messaged(told(p, "result", NOW - 5 * DAY_MS), "result", NOW), false, "that was about an earlier one");
  assert.equal(why({ ...p, lessons: [{ at: NOW - DAY_MS, note: "", next: "", when: "" }] }), null);
  assert.equal(why({ ...p, lessons: [{ at: NOW - 9 * DAY_MS, note: "", next: "", when: "" }] }), "result");
  assert.equal(why(p, NOW + 7 * DAY_MS), "soon", "after a week it's old news, and the second check is days away");
});

test("a finished fix asks what's next, unless something is set", () => {
  const done = plan({ gap: 1, counts: [count(30, "first", 14), count(20, "retest", 25), count(10, "retest", 26)] });
  assert.equal(why(done), "next");
  assert.equal(whyOf(done, NOW, store(done, plan({ id: "p2", made: stamp(NOW - DAY_MS), player: "Zoë" }))), null, "they've something new to work on");
  assert.equal(why({ ...done, ended: true }), null);
  assert.equal(why(done, NOW + 30 * DAY_MS), null, "too long ago to be this week's");
  assert.equal(weekOf(store({ ...done, ended: true }), NOW).fine.length, 0);
});

test("the day changes at midnight on the phone, in every place and through a clock change", () => everywhere((zone) => {
  // A first count on a Monday evening, and a re-test due two Mondays on.
  for (const [y, m, d] of [[2026, 12, 7], [2026, 3, 23], [2026, 10, 19], [2026, 9, 21], [2026, 3, 2], [2026, 10, 26]] as const) {
    const first: Count = { at: nine(y, m, d, 21, 50), kind: "first", hit: 14, of: 40 };
    const p = plan({ made: first.at - DAY_MS, remote: true, counts: [first, { at: nine(y, m, d + 10, 8), kind: "practice", hit: 9, of: 20 }] });
    const at = (days: number, h: number, min = 0) => whyOf(p, nine(y, m, d + days, h, min), store(p));
    assert.equal(at(13, 23, 59), null, `${zone} ${m}/${d}: the night before`);
    assert.equal(at(14, 0, 1), "retest", `${zone} ${m}/${d}: just after midnight`);
    assert.equal(whyLine(p, "retest", nine(y, m, d + 14, 0, 1)), "Re-test is due today");
    // Quiet is eight midnights since the last count, not eight lots of 24 hours.
    const q = plan({ made: first.at - DAY_MS, gap: 4, remote: true, counts: [first] });
    assert.equal(whyOf(q, nine(y, m, d + 7, 23, 59), store(q)), null, `${zone} ${m}/${d}: seven days`);
    assert.equal(whyOf(q, nine(y, m, d + 8, 0, 1), store(q)), "quiet", `${zone} ${m}/${d}: eight days`);
    assert.equal(whyLine(q, "quiet", nine(y, m, d + 9, 9)), "No count for 9 days");
    // "Messaged today" is yesterday's the moment the day changes.
    const t = { at: nine(y, m, d, 23, 55), about: "quiet" as const };
    assert.deepEqual([toldWords(t, nine(y, m, d, 23, 59)), toldWords(t, nine(y, m, d + 1, 0, 1)), toldWords(t, nine(y, m, d + 6, 9))], ["Messaged today", "Messaged yesterday", "Messaged 6 days ago"]);
    assert.equal(messaged({ ...q, told: t }, "quiet", nine(y, m, d + 6, 23, 59)), true);
    assert.equal(messaged({ ...q, told: t }, "quiet", nine(y, m, d + 7, 0, 1)), false, `${zone} ${m}/${d}: the same time next Monday morning they're back`);
  }
}));

test("the page says when a re-test is coming, by its day", () => {
  const p = (ago: number) => plan({ counts: [count(ago, "first", 14)] });
  assert.equal(whyLine(p(13), "soon", NOW), "Re-test due tomorrow. No count for 13 days");
  assert.equal(whyLine(addCount(p(11), count(1, "practice", 9)), "soon", NOW), "Re-test due on Thursday");
  assert.equal(why(p(7)), null, "seven days off is next week's");
  assert.equal(why({ ...p(9), remote: true }), "quiet", "a remote player's re-test needs no booking");
});

test("a team with two or more to ask is one line and one message", () => {
  const name = { id: "team1", name: "Seconds" };
  const them = [plan({ id: "a", player: "Beth", team: name, remote: true, counts: [count(15, "first", 14)] }), plan({ id: "b", player: "Dan", team: name, remote: true, counts: [count(14, "first", 20)] }), plan({ id: "c", player: "Eve", team: name, remote: true })];
  const team: Team = { ...plan({ id: "team1", player: "", remote: true }), team: name };
  const s: Store = { ...store(...them), teams: [team] };
  const w = weekOf(s, NOW);
  assert.equal(w.left.length, 1);
  assert.deepEqual([w.left[0].team?.due, w.left[0].team?.start, w.left[0].why], [2, 1, "retest"]);
  assert.equal(teamLine(w.left[0].team!), "2 re-tests due, 1 with no first count");
  assert.equal(w.due, 2);
  assert.equal(waitingOn(s, NOW).length, 2);
  const asked = tell(s, team.id, "retest", NOW);
  assert.equal(waitingOn(asked, NOW).length, 0, "one message in the team's chat asked them all");
  assert.equal(weekOf(asked, NOW).told.length, 1);
  assert.equal(weekOf({ ...s, plans: [them[0]] }, NOW).left[0].team, undefined, "one on their own is messaged on their own");
});

test("nobody at all, one player, and what an odd phone holds", () => {
  const none = weekOf(EMPTY_STORE, NOW);
  assert.deepEqual([none.left, none.told, none.fine, none.of], [[], [], [], 0]);
  assert.equal(weekLine(none), "Nothing has come in yet.");
  assert.equal(weekOf(store(plan({ made: stamp(NOW) })), NOW).fine.length, 1);
  // A phone whose clock went back: a count from "tomorrow" is neither quiet nor a crash.
  const ahead = plan({ counts: [count(-1, "first", 14)], told: { at: NOW + 3 * DAY_MS, about: "quiet" } });
  assert.equal(why(ahead), null);
  assert.equal(weekOf(store(ahead), NOW).fine.length, 1);
});
