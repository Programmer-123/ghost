// One player twice on a captain's list. Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { readLocal, together } from "../keep/book";
import { EMPTY_BOOK, areApart, keepApart, nowOf, parseBook, putSession, type Book } from "./book";
import { DAY_MS, EMPTY_STORE, LIMITS, addCount, decode, dropCount, dropPlan, encode, firstOf, joined, keepOpen, keepsFor, parseStore, peopleIn, planOf, putPlan, tapped, putTeam, retestsOf, setsOf, unsigned, type Count, type Kind, type Plan, type Store, type Team } from "./plan";
import { redeal, turnUp } from "./session";
import { arrive, gather, halfDone, here, joinTwins, questions, split, takenOff, twins, twoWords } from "./twins";

const T0 = 29_000_000 * 60_000;
const day = (n: number, minute = 0) => T0 + n * DAY_MS + minute * 60_000;
const count = (n: number, kind: Kind, hit: number, minute = 0): Count => ({ at: day(n, minute), kind, hit, of: kind === "practice" ? 20 : 40 });
const team: Team = { id: "team0001", team: { id: "team0001", name: "Imperial squash" }, made: T0, coach: "Alex", player: "", hand: "right", aim: { on: "court", stroke: "forehand", shot: "drop", size: "standard" }, fix: null, cue: "Finish high.", drill: "", gap: 2, other: "", counts: [], remote: true, noVideo: true };
const sam = (id: string, made: number, ...counts: Count[]): Plan => ({ ...joined(team, "Sam", "right"), id, made: day(made), counts });
const base = putTeam(EMPTY_STORE, team);
const link = (p: Plan) => decode(encode(p))!;
const kinds = (p: Plan) => p.counts.map((c) => [Math.round((c.at - T0) / DAY_MS), c.kind, c.hit]);

type Both = { store: Store; book: Book };
const open = (b: Both, p: Plan): Both => arrive(b.store, b.book, link(p));
const start = (...plans: Plan[]): Both => ({ store: plans.reduce(putPlan, base), book: EMPTY_BOOK });
const yes = (b: Both) => {
  const [x, y] = questions(b.store, b.book, team.id)[0];
  return joinTwins(b.store, b.book, [x.id, y.id])!;
};
/** As the browser has it once it's been saved and read again. */
const saved = (b: Both): Both => ({ store: parseStore(JSON.stringify(b.store)), book: parseBook(JSON.stringify(b.book)) });
/** The same players, in whatever order. */
const everyone = (b: Both) => [...saved(b).store.plans].sort((x, y) => x.id.localeCompare(y.id));
const onCourt = (...lanes: string[][]): Book => putSession(EMPTY_BOOK, { team: team.id, at: day(0), lanes, later: [] });
const lanesOf = (b: Both) => b.book.sessions[0].lanes;

test("a name the captain typed gives up its place to that player's own count, and nobody is asked", () => {
  const seat = putSession(EMPTY_BOOK, { team: team.id, at: day(0), lanes: [["typed001", "beth0001"], ["cody0001"]], later: ["typed001"] });
  const b = arrive(putPlan(base, sam("typed001", 0)), seat, link({ ...sam("phone001", 0, count(0, "first", 14)), player: " sam", hand: "left" }));
  assert.deepEqual(b.store.plans.map((p) => p.id), ["phone001"]);
  assert.deepEqual([b.news, b.gone, b.plan.hand], [1, ["typed001"], "left"]);
  assert.deepEqual(questions(b.store, b.book, team.id), []);
  assert.deepEqual(b.book.sessions[0].lanes, [["phone001", "beth0001"], ["cody0001"]], "and keeps the place on court");
  assert.deepEqual(b.book.sessions[0].later, ["phone001"]);
});

test("a name the captain is tapping balls for keeps its place, and the captain is asked", () => {
  const phone = sam("phone001", 1, count(1, "first", 30));
  const jo = { ...sam("jo000001", 0), player: "Jo" };
  const typed = { ...sam("typed001", 0), hand: "left" as const };
  const seat = onCourt(["typed001", "jo000001"]);
  const tapping = keepOpen(putPlan(putPlan(base, typed), jo), { id: "typed001", kind: "first", marks: "iiiiiiiiioooooo" });
  const putDown = keepOpen(tapping, { id: "jo000001", kind: "first", marks: "i" }); // and one put down for somebody else's
  for (const store of [tapping, putDown]) {
    const b = arrive(store, seat, link(phone));
    assert.deepEqual([b.gone, b.store.plans.length], [[], 3]);
    assert.equal(tapped(b.store, "typed001", "first"), 15);
    assert.deepEqual(questions(b.store, b.book, team.id).map((q) => q.map((p) => p.id)), [["typed001", "phone001"]]);
    assert.equal(halfDone(b.store, "typed001"), "iiiiiiiiioooooo", "which is what the question says about it");
    // One person: the balls go with them, and so does the place on court. The player's own hand is kept.
    const one = yes(b);
    assert.deepEqual([planOf(one.store, "typed001"), tapped(one.store, "phone001", "first"), lanesOf(one)], [undefined, 15, [["phone001", "jo000001"]]]);
    assert.equal(planOf(one.store, "phone001")!.hand, "right");
    // Two people: both stay, and the first carries on where they were.
    const no = { ...b, book: keepApart(b.book, "typed001", "phone001") };
    assert.deepEqual(questions(no.store, no.book, team.id), []);
    const again = open(no, phone);
    assert.deepEqual([again.store.plans.length, tapped(again.store, "typed001", "first"), lanesOf(again)], [3, 15, [["typed001", "jo000001"]]]);
  }
  assert.equal(tapped(putDown, "jo000001", "first"), 1);
  // Whichever was made last, it's the one with a count that is kept: that one is on a phone.
  const late = joinTwins(putPlan(keepOpen(putPlan(base, sam("typed001", 5)), { id: "typed001", kind: "first", marks: "io" }), phone), EMPTY_BOOK, ["typed001", "phone001"])!;
  assert.deepEqual([late.plan.id, tapped(late.store, "phone001", "first")], ["phone001", 2]);
});

test("a link with no count in it takes nobody's place, and a different person never does", () => {
  const typed = sam("typed001", 0);
  assert.equal(open(start(typed), sam("phone001", 0)).store.plans.length, 2);
  const others: Partial<Plan>[] = [{ player: "Samuel" }, { team: { id: "team0002", name: "Other" } }, { aim: { ...team.aim, stroke: "backhand" } as Plan["aim"] }];
  for (const over of others) assert.equal(open(start(typed), { ...sam("phone001", 0, count(0, "first", 14)), ...over }).store.plans.length, 2, JSON.stringify(over));
  assert.equal(twins(typed, { ...sam("phone001", 0), ended: true }), false, "a player's last fix and their next aren't two people");
});

test("two with counts are two people until the captain says, and the question is asked once", () => {
  const b = open(start(sam("list0001", 0, count(0, "first", 14))), sam("phone001", 14, count(14, "first", 25)));
  assert.equal(b.store.plans.length, 2);
  assert.equal(peopleIn(b.store.plans), 2);
  assert.deepEqual(questions(b.store, b.book, team.id).map((q) => q.map((p) => p.id)), [["list0001", "phone001"]]);
  const no = keepApart(b.book, "phone001", "list0001");
  assert.deepEqual(questions(b.store, no, team.id), []);
  assert.deepEqual(questions(b.store, parseBook(JSON.stringify(no)), team.id), [], "remembered after a reload");
  const again = open({ store: b.store, book: no }, sam("phone001", 14, count(14, "first", 25), count(17, "practice", 9)));
  assert.deepEqual(questions(again.store, again.book, team.id), [], "and when more counts come");
  assert.equal(peopleIn(yes(b).store.plans), 1);
});

test("a second first count is the re-test once that was due, and practice before then", () => {
  const joinedOn = (n: number) => kinds(yes(open(start(sam("list0001", 0, count(0, "first", 14))), sam("phone001", n, count(n, "first", 25)))).store.plans[0]);
  assert.deepEqual(joinedOn(13), [[0, "first", 14], [13, "practice", 25]]);
  assert.deepEqual(joinedOn(14), [[0, "first", 14], [14, "retest", 25]]);
  assert.deepEqual(joinedOn(40), [[0, "first", 14], [40, "retest", 25]]);
  // Due from the morning of its day, though the first count was in the evening.
  const evening = gather(sam("list0001", 0, count(0, "first", 14, 60)), [count(14, "first", 25)]);
  assert.equal(evening.counts[1].kind, "retest");
  // With the re-test already in, the next one due is the second check.
  const tested = sam("list0001", 0, count(0, "first", 14), count(14, "retest", 20));
  assert.deepEqual(gather(tested, [count(16, "first", 25)]).counts.map((c) => c.kind), ["first", "retest", "practice"]);
  assert.deepEqual(gather(tested, [count(28, "first", 25)]).counts.map((c) => c.kind), ["first", "retest", "retest"]);
});

test("whichever link comes first, and however often it's opened, every count is there once", () => {
  const one = sam("list0001", 0, count(0, "first", 14), count(3, "practice", 8));
  const two = sam("phone001", 14, count(14, "first", 25), count(17, "practice", 11));
  const want = [[0, "first", 14], [3, "practice", 8], [14, "retest", 25], [17, "practice", 11]];
  const orders: Plan[][] = [[one, two], [two, one], [one, two, one, two], [two, one, one, two]];
  for (const order of orders) {
    let b: Both = { store: base, book: EMPTY_BOOK };
    for (const p of order) b = open(b, p);
    b = yes(b);
    assert.deepEqual(kinds(b.store.plans[0]), want);
    for (const p of order) b = open(b, p); // every one of them opened again after the answer
    assert.equal(b.store.plans.length, 1);
    assert.deepEqual(kinds(b.store.plans[0]), want);
    assert.deepEqual(questions(b.store, b.book, team.id), []);
    // The phone that is still counting sends its next one under the name it always had.
    b = open(b, { ...two, counts: [...two.counts, count(20, "practice", 12)] });
    assert.deepEqual(kinds(b.store.plans[0]), [...want, [20, "practice", 12]]);
    assert.equal(b.store.plans[0].id, "phone001", "the newest plan is the one that's kept");
    assert.equal(nowOf(b.book, "list0001"), "phone001");
  }
});

test("a count typed in for a dead phone, then sent by it, is one count", () => {
  const typed = sam("list0001", 0, count(0, "first", 23, 9));
  const b = yes(open(start(typed), sam("phone001", 0, count(0, "first", 23, 5))));
  assert.deepEqual(kinds(b.store.plans[0]), [[0, "first", 23]]);
  // The same on the day of the re-test, for a player whose plan the captain already has.
  const known = sam("phone001", 0, count(0, "first", 14), count(14, "retest", 23, 9));
  const back = open(start(known), sam("phone001", 0, count(0, "first", 14), count(14, "retest", 23, 5)));
  assert.equal(retestsOf(back.store.plans[0]).length, 1);
  assert.equal(arrive(start(known).store, EMPTY_BOOK, link(sam("phone001", 0, count(0, "first", 14), count(14, "retest", 23, 5)))).news, 0);
  // Read out wrong, they're two numbers: both are kept, and the second isn't taken for the check weeks later.
  const wrong = open(start(known), sam("phone001", 0, count(0, "first", 14), count(14, "retest", 24, 5)));
  assert.deepEqual(kinds(wrong.store.plans[0]), [[0, "first", 14], [14, "retest", 24], [14, "practice", 23]]);
  // Two practice sets with one score are two sets.
  assert.equal(gather(sam("phone001", 0, count(3, "practice", 9)), [count(3, "practice", 9, 20)]).counts.length, 2);
});

test("two counts made in one minute are two, unless they're the same score", () => {
  const b = saved(yes(open(start(sam("list0001", 0, count(0, "first", 12))), sam("phone001", 0, count(0, "first", 30)))));
  assert.deepEqual(b.store.plans[0].counts.map((c) => c.hit).sort(), [12, 30]);
  // Two of one kind can't share a minute once they're saved, and the link that brought them can be opened again.
  const mine = sam("list0001", 0, count(0, "first", 14), count(3, "practice", 8));
  for (const c of [count(3, "practice", 11), { ...count(3, "practice", 8), of: 10 }]) {
    const sent = sam("phone001", 1, c);
    let two = saved(yes(open(start(mine), sent)));
    for (const p of [sent, mine, sent]) two = saved(open(two, p));
    assert.deepEqual(two.store.plans[0].counts.map((x) => `${x.hit}/${x.of}`).sort(), ["14/40", "8/20", `${c.hit}/${c.of}`].sort());
  }
  // The shot that isn't coached, too.
  const other = (hit: number): Count => ({ ...count(0, "first", hit), other: true });
  const both = saved({ store: putPlan(base, gather(sam("list0001", 0, count(0, "first", 14), other(5)), [count(0, "first", 14), other(9)])), book: EMPTY_BOOK });
  assert.deepEqual(both.store.plans[0].counts.map((c) => c.hit).sort(), [14, 5, 9]);
  // One minute, one score: one count, opened as often as anyone likes.
  const once = sam("phone001", 0, count(0, "first", 14), count(3, "practice", 8));
  assert.equal(open(open(start(once), once), once).store.plans[0].counts.length, 2);
});

test("a name that gave up its place can be put back, on its court, and isn't asked about again", () => {
  const typed = { ...sam("typed001", 0), hand: "left" as const };
  const phone = sam("phone001", 0, count(0, "first", 30));
  const before = saved({ store: putPlan(putPlan(base, typed), { ...sam("jo000001", 0), player: "Jo" }), book: { ...onCourt(["jo000001"], ["cody0001", "typed001"]), setups: [{ team: team.id, courts: 2, off: ["typed001"], names: [], left: [] }] } });
  const came = arrive(before.store, before.book, link(phone));
  assert.deepEqual([came.gone, lanesOf(came)], [["typed001"], [["jo000001"], ["cody0001", "phone001"]]]);
  const b = split(came.store, came.book, came.steps)!;
  assert.deepEqual(everyone(b), everyone({ ...before, store: putPlan(before.store, phone) }));
  assert.deepEqual(lanesOf(b).map((l) => l.filter((id) => id !== "phone001")), lanesOf(before));
  assert.deepEqual(lanesOf(b).flat().filter((id) => id === "phone001").length, 1, "whoever has counted tonight has a place too");
  assert.deepEqual(b.book.setups, before.book.setups);
  assert.equal(nowOf(b.book, "typed001"), "typed001");
  const again = open(b, phone);
  assert.deepEqual([again.store.plans.length, questions(again.store, again.book, team.id)], [3, []]);
  assert.equal(split(b.store, b.book, came.steps), null, "and only once");
});

test("two that were joined can be taken apart, with their counts, courts and half-done sets as they were", () => {
  const old = { ...sam("list0001", 0, count(0, "first", 14), count(3, "practice", 8)), hand: "left" as const, cue: "Only for Sam" };
  const now = { ...sam("phone001", 14, count(14, "first", 25)), cue: "" };
  const beth = { ...sam("beth0001", 0), player: "Beth" };
  const sets = [{ id: "list0001", kind: "practice" as const, marks: "iioo" }, { id: "beth0001", kind: "first" as const, marks: "o" }, { id: "phone001", kind: "practice" as const, marks: "i" }];
  const store = sets.reduceRight(keepOpen, [old, now, beth].reduce(putPlan, putTeam(EMPTY_STORE, { ...team, cue: "", noVideo: undefined })));
  const seat = onCourt(["list0001", "beth0001"], ["phone001"]);
  const changed = { ...seat, sessions: [{ ...seat.sessions[0], moved: [["drop0001", "list0001"], ["drop0002", "beth0001"]] as [string, string][] }] }; // the shot had changed
  const other = keepApart({ ...changed, same: [["prev0001", "list0001"]] }, "list0001", "samz0001");
  const before = saved({ store, book: other });
  const one = joinTwins(before.store, before.book, ["list0001", "phone001"])!;
  assert.deepEqual([one.plan.hand, one.plan.cue, one.plan.counts.length, tapped(one.store, "phone001", "practice")], ["left", "Only for Sam", 3, 4]);
  const b = saved(split(saved(one).store, saved(one).book, [one.step])!);
  assert.deepEqual(everyone(b), everyone(before));
  assert.deepEqual(setsOf(b.store).map((o) => JSON.stringify(o)).sort(), sets.map((o) => JSON.stringify(o)).sort());
  assert.deepEqual(b.book, { ...before.book, apart: [...before.book.apart, ["phone001", "list0001"]] });
});

test("what came in after they were joined is still there when they're taken apart", () => {
  const [one, two] = [sam("list0001", 0, count(0, "first", 14)), sam("phone001", 0, count(0, "first", 14, 5))]; // one count, by the look of them
  const beth = { ...sam("beth0001", 0), player: "Beth" };
  const before = saved({ store: [one, two, beth].reduce(putPlan, base), book: onCourt(["list0001", "beth0001"], ["phone001"]) });
  const joinedUp = joinTwins(before.store, before.book, ["list0001", "phone001"])!;
  assert.equal(joinedUp.plan.counts.length, 1);
  const keep = joinedUp.plan.id;
  const steps = [joinedUp.step];
  // Beth's count, another for the Sam that was kept, a new player who turns up, and one court fewer.
  let b = open(joinedUp, { ...beth, counts: [count(0, "first", 33)] });
  b = { ...b, store: putPlan(b.store, addCount(planOf(b.store, keep)!, count(0, "practice", 9, 50))) };
  b = open(b, { ...sam("dee00001", 0, count(0, "first", 3)), player: "Dee" });
  b = { ...b, book: putSession(b.book, redeal(b.store, turnUp(b.store, b.book.sessions[0], "dee00001"), 1)) };
  const after = split(saved(b).store, saved(b).book, steps)!;
  const hits = (id: string) => planOf(after.store, id)!.counts.map((c) => c.hit);
  const went = keep === "list0001" ? "phone001" : "list0001";
  assert.deepEqual([hits(keep), hits(went), hits("beth0001"), hits("dee00001")], [[14, 9], [14], [33], [3]]);
  assert.deepEqual([...lanesOf(after)[0]].sort(), ["beth0001", "dee00001", "list0001", "phone001"]);
  assert.ok(areApart(after.book, "list0001", "phone001"));
  assert.deepEqual(questions(after.store, after.book, team.id), []);
});

test("once what was joined has been changed, there's nothing to undo", () => {
  const typed = keepOpen(putPlan(base, sam("typed001", 0)), { id: "typed001", kind: "first", marks: "iio" });
  const came = open({ store: typed, book: EMPTY_BOOK }, sam("phone001", 0, count(0, "first", 30)));
  const one = joinTwins(came.store, came.book, ["typed001", "phone001"])!;
  const undo = (s: Store) => split(s, one.book, [one.step]);
  const plan = planOf(one.store, "phone001")!;
  assert.ok(undo(one.store));
  assert.ok(undo(keepOpen(one.store, { id: "phone001", kind: "practice", marks: "i" })), "a new set of theirs is theirs");
  assert.equal(undo(keepOpen(one.store, { id: "phone001", kind: "first", marks: "iioo" })), null, "a ball more on the one that came along");
  assert.equal(undo(putPlan(one.store, dropCount(plan, plan.counts[0]))), null, "a count taken out");
  assert.equal(undo(putPlan(one.store, { ...plan, cue: "Finish tall." })), null, "a new fix");
  assert.equal(undo(dropPlan(one.store, "phone001")), null, "the player removed");
});

test("three of one name are asked about in pairs, and an answer is never asked for twice", () => {
  let b = start(sam("sama0001", 0, count(0, "first", 10)), sam("samb0001", 1, count(1, "first", 20)), sam("samc0001", 15, count(15, "first", 30)));
  assert.equal(questions(b.store, b.book, team.id).length, 3);
  b = { ...b, book: keepApart(b.book, "sama0001", "samb0001") };
  b = joinTwins(b.store, b.book, ["sama0001", "samc0001"])!;
  assert.deepEqual(kinds(planOf(b.store, "samc0001")!), [[0, "first", 10], [15, "retest", 30]]);
  assert.deepEqual(questions(b.store, b.book, team.id), [], "the one who isn't Sam A isn't the Sam he turned out to be either");
});

test("a count taken out before two were joined stays out, and never takes a good one with it", () => {
  const phone = sam("phone001", 0, count(1, "practice", 3), count(3, "practice", 11));
  const typed = sam("typed001", 1, count(0, "first", 14));
  const has = (b: Both) => kinds(b.store.plans[0]);
  const one = yes(start(dropCount(phone, phone.counts[0]), typed));
  assert.deepEqual(has(one), [[0, "first", 14], [3, "practice", 11]]);
  assert.deepEqual(has(open(saved(one), phone)), has(one), "even when the player's phone sends it again");
  const both = yes(start(dropCount(phone, phone.counts[0]), { ...typed, counts: [...typed.counts, count(1, "practice", 12)] }));
  assert.deepEqual(has(saved(both)), [[0, "first", 14], [1, "practice", 12], [3, "practice", 11]], "one of the other's from the same minute");
});

test("a player's own hand is kept over the one a captain gave a typed name", () => {
  const b = arrive(putPlan(base, { ...sam("typed001", 0), hand: "left" }), EMPTY_BOOK, sam("phone001", 0, count(0, "first", 14)));
  assert.deepEqual([b.gone, b.plan.hand, b.store.plans.length], [["typed001"], "right", 1]);
});

test("what a captain said to one of them alone, and a left hand, stay with the player", () => {
  const b = yes(open(start({ ...sam("list0001", 0, count(0, "first", 14)), hand: "left", cue: "Only for Sam", drill: "His" }), { ...sam("phone001", 14, count(14, "first", 25)), cue: "" }));
  assert.deepEqual([b.store.plans[0].hand, b.store.plans[0].cue], ["left", "Finish high."], "the team's fix is already on it");
  const video = { ...team, cue: "", noVideo: undefined } as Team;
  const own = { ...b, store: putTeam(EMPTY_STORE, video), book: EMPTY_BOOK };
  const both = yes(open(open(own, { ...sam("list0001", 0, count(0, "first", 14)), cue: "Only for Sam" }), { ...sam("phone001", 14, count(14, "first", 25)), cue: "", noVideo: undefined }));
  assert.equal(both.store.plans[0].cue, "Only for Sam");
});

test("the lessons written for either of them, and a name kept off the result, stay with the one that's left", () => {
  const lesson = (n: number, note: string) => ({ at: day(n), note, next: "", when: "" });
  const old: Plan = { ...sam("list0001", 0, count(0, "first", 14)), lessons: [lesson(0, "Racket up"), lesson(14, "Older words")], nameOff: true };
  const before = start(old, { ...sam("phone001", 14, count(14, "first", 25)), lessons: [{ ...lesson(14, "Knees bent"), at: day(14, 5) }] });
  const b = yes(before);
  assert.deepEqual(b.store.plans.map((p) => [p.lessons?.map((l) => l.note), p.nameOff]), [[["Racket up", "Knees bent"], true]], "one for each day, the last thing written");
  assert.deepEqual(everyone(split(b.store, b.book, [b.step])!), everyone(before));
});

test("a coach's details in a player's link, or a name the coach used to go by, change nothing here", () => {
  const typed = sam("typed001", 0);
  const by = { phone: "447700900123", book: "https://example.com/book" };
  const store: Store = { ...putPlan(base, typed), coach: "Alex Carter", was: ["Alex"], by };
  const b = arrive(store, EMPTY_BOOK, link({ ...sam("phone001", 0, count(0, "first", 14)), by }));
  assert.deepEqual([b.gone, b.plan.coach, b.store.plans.map((p) => p.coach)], [["typed001"], "Alex Carter", ["Alex Carter"]]);
  const kept = { ...saved({ ...b, store: unsigned(b.store) }) };
  assert.deepEqual(split(kept.store, kept.book, b.steps)?.store.plans.map((p) => p.id).sort(), ["phone001", "typed001"], "it can still be undone");
});

test("a plan never outgrows its limit, and the first count is the last to go", () => {
  const many = Array.from({ length: LIMITS.counts + 5 }, (_, i) => count(1 + i, "practice", 5));
  const p = gather(sam("list0001", 0, count(0, "first", 14)), many);
  assert.equal(p.counts.length, LIMITS.counts);
  assert.equal(firstOf(p)?.hit, 14);
});

test("a player who was removed comes back under their own plan", () => {
  const b = yes(open(start(sam("list0001", 0, count(0, "first", 14))), sam("phone001", 14, count(14, "first", 25))));
  const gone = { ...b, store: { ...b.store, plans: [] } };
  const back = open(gone, sam("list0001", 0, count(0, "first", 14)));
  assert.deepEqual(back.store.plans.map((p) => p.id), ["list0001"]);
  assert.equal(open(back, sam("list0001", 0, count(0, "first", 14), count(2, "practice", 7))).store.plans[0].counts.length, 2);
});

test("the question fits the name", () => {
  assert.deepEqual(["Sam", "Zoë", "James", "Max", "Josh", "Sam K", "Sam2"].map(twoWords), ["Two Sams.", "Two Zoës.", "Two called James.", "Two called Max.", "Two called Josh.", "Two called Sam K.", "Two called Sam2."]);
});

test("joining two isn't removing somebody, and removing the one they became takes both links with it", () => {
  const old = sam("list0001", 0, count(0, "first", 14));
  const b = yes(open(start(old), sam("phone001", 14, count(14, "first", 25))));
  const later = { ...old, counts: [...old.counts, count(20, "practice", 9)] };
  assert.equal(takenOff(b.store, b.book, later), false);
  assert.equal(keepsFor(b.store, here(b.store, b.book, later)), true, "the phone with the old plan on it can still send a count");
  assert.equal(arrive(b.store, b.book, later).plan.counts.length, 3);
  const none = dropPlan(b.store, "phone001");
  assert.deepEqual([takenOff(none, b.book, later), takenOff(none, b.book, sam("phone001", 14))], [true, true]);
});

test("two who were joined are one on the coach's other devices as well", () => {
  const b = yes(open(start(sam("list0001", 0, count(0, "first", 14))), sam("phone001", 14, count(14, "first", 25))));
  const was = start(sam("list0001", 0, count(0, "first", 14)), sam("phone001", 14, count(14, "first", 25))).store;
  const kept = (s: Store) => ({ ...readLocal(JSON.stringify(s))!, pics: {} });
  const both = together(kept(was), kept(b.store), kept(was));
  assert.deepEqual([both.plans.map((p) => [p.id, (p.counts as Count[]).length]), both.gone], [[["phone001", 2]], ["list0001"]]);
  // Undone, both are there again, and nothing says that either was removed.
  const undone = split(b.store, b.book, [b.step])!;
  const again = together(both, kept(undone.store), both);
  assert.deepEqual([again.plans.map((p) => p.id).sort(), again.gone], [["list0001", "phone001"], []]);
});
