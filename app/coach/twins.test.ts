// One player twice on a captain's list. Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { EMPTY_BOOK, keepApart, nowOf, parseBook, putSession, type Book } from "./book";
import { DAY_MS, EMPTY_STORE, LIMITS, decode, dropPlan, encode, firstOf, joined, keepsFor, parseStore, peopleIn, planOf, putPlan, tapped, putTeam, retestsOf, type Count, type Kind, type Plan, type Store, type Team } from "./plan";
import { arrive, gather, joinTwins, questions, takenOff, twins, twoWords } from "./twins";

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
const yes = (b: Both): Both => {
  const [x, y] = questions(b.store, b.book, team.id)[0];
  return joinTwins(b.store, b.book, [x.id, y.id])!;
};
/** As the browser has it once it's been saved and read again. */
const saved = (b: Both): Both => ({ store: parseStore(JSON.stringify(b.store)), book: parseBook(JSON.stringify(b.book)) });

test("a name the captain typed gives up its place to that player's own count, and nobody is asked", () => {
  const seat = putSession(EMPTY_BOOK, { team: team.id, at: day(0), lanes: [["typed001", "beth0001"], ["cody0001"]], later: ["typed001"] });
  const b = arrive(putPlan(base, sam("typed001", 0)), seat, link({ ...sam("phone001", 0, count(0, "first", 14)), player: " sam", hand: "left" }));
  assert.deepEqual(b.store.plans.map((p) => p.id), ["phone001"]);
  assert.deepEqual([b.news, b.gone, b.plan.hand], [1, ["typed001"], "left"]);
  assert.deepEqual(questions(b.store, b.book, team.id), []);
  assert.deepEqual(b.book.sessions[0].lanes, [["phone001", "beth0001"], ["cody0001"]], "and keeps the place on court");
  assert.deepEqual(b.book.sessions[0].later, ["phone001"]);
  // The balls the captain was tapping for the name go with it.
  const tapping = { ...putPlan(base, sam("typed001", 0)), open: { id: "typed001", kind: "first" as const, marks: "iio" } };
  assert.equal(arrive(tapping, EMPTY_BOOK, link(sam("phone001", 0, count(0, "first", 14)))).store.open?.id, "phone001");
  const held = { ...tapping, open: { id: "jo000001", kind: "first" as const, marks: "i" }, held: [{ id: "typed001", kind: "practice" as const, marks: "oo" }] };
  const { store } = arrive(held, EMPTY_BOOK, link(sam("phone001", 0, count(0, "first", 14))));
  assert.deepEqual([tapped(store, "phone001", "practice"), tapped(store, "typed001", "practice"), tapped(store, "jo000001", "first")], [2, 0, 1], "and one put down for somebody else's");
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

test("three of one name are asked about in pairs, and an answer is never asked for twice", () => {
  let b = start(sam("sama0001", 0, count(0, "first", 10)), sam("samb0001", 1, count(1, "first", 20)), sam("samc0001", 15, count(15, "first", 30)));
  assert.equal(questions(b.store, b.book, team.id).length, 3);
  b = { ...b, book: keepApart(b.book, "sama0001", "samb0001") };
  b = joinTwins(b.store, b.book, ["sama0001", "samc0001"])!;
  assert.deepEqual(kinds(planOf(b.store, "samc0001")!), [[0, "first", 10], [15, "retest", 30]]);
  assert.deepEqual(questions(b.store, b.book, team.id), [], "the one who isn't Sam A isn't the Sam he turned out to be either");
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

test("joining two isn't removing one, and removing the one they became takes both links with it", () => {
  const old = sam("list0001", 0, count(0, "first", 14));
  const b = yes(open(start(old), sam("phone001", 14, count(14, "first", 25))));
  const later = { ...old, counts: [...old.counts, count(20, "practice", 9)] };
  assert.equal(b.store.gone, undefined);
  assert.equal(takenOff(b.store, b.book, later), false);
  assert.equal(keepsFor(b.store, later), true, "the phone with the old plan on it can still send a count");
  assert.equal(arrive(b.store, b.book, later).plan.counts.length, 3);
  const none = dropPlan(b.store, "phone001");
  assert.deepEqual([takenOff(none, b.book, later), takenOff(none, b.book, sam("phone001", 14))], [true, true]);
});
