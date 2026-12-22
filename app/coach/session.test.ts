// A team counting together. Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { EMPTY_BOOK, LONG_MS, became, forgetTeam, nowOf, parseBook, putSession, putSetup, typed, type Book, type Session } from "./book";
import { DAY_MS, EMPTY_STORE, LIMITS, addCount, clock, firstOf, joined, planOf, putPlan, putTeam, stamp, takeIn, theirNext, type Count, type Kind, type Plan, type Store, type Team } from "./plan";
import { addNames, ballsIn, begin, countIn, courtsOf, deal, dueDay, firstNames, goLater, isLive, kindNow, leave, movedOf, namesIn, nextUp, peopleOf, pickUp, placeWords, putDown, redeal, sessionMessage, setupOf, tallyOf, tickedOf, turnUp, typedCount, type Court } from "./session";

const NOW = clock();
const team: Team = { id: "team0001", team: { id: "team0001", name: "Imperial squash" }, made: NOW, coach: "Alex", player: "", hand: "right", aim: { on: "court", stroke: "forehand", shot: "straight-drive", size: "standard" }, fix: null, cue: "", drill: "", gap: 2, other: "", counts: [], remote: true, noVideo: true };
const base = putTeam(EMPTY_STORE, team);
const NAMES = ["Ana", "Ben", "Cy", "Dee", "Eli", "Flo", "Gus"];
const run = (n: number, courts: number, t = team) => begin(putTeam(EMPTY_STORE, t), t, { team: t.id, courts, off: [], names: NAMES.slice(0, n) })!;
const named = (s: Store, name: string) => s.plans.find((p) => p.player === name)!;
const put = (s: Store, name: string, hit: number, kind: Kind = "first", at = NOW, of = kind === "practice" ? 20 : 40) => takeIn(s, addCount(named(s, name), { at, kind, hit, of }));
const show = (c: Court) => c.turns.map((t) => `${t.hits.player}/${t.taps?.player ?? "alone"}`);

test("names come out of whatever was typed or pasted", () => {
  assert.deepEqual(namesIn("Sam, Priya,, Jo ,\n\n sam\nTom"), ["Sam", "Priya", "Jo", "Tom"]);
  assert.deepEqual(namesIn("1. Sam\n2) Priya\n- Jo\n• Tom\n10: Zoë"), ["Sam", "Priya", "Jo", "Tom", "Zoë"]);
  assert.deepEqual(namesIn("[22/12/2026, 18:01:12] Sam Kerr: I'm in, see you there\n[18:02, 22/12/2026] ~ Priya: same"), ["Sam Kerr", "Priya"]);
  assert.deepEqual(namesIn("Jean-Luc; O'Neill\tMary Ann\r\nJosé"), ["Jean-Luc", "O'Neill", "Mary Ann", "José"]);
  assert.deepEqual(namesIn(" ,, \n - \n 👍 \n ... "), []);
  assert.deepEqual(namesIn("x".repeat(60)), ["x".repeat(LIMITS.name)]);
  assert.equal(namesIn(`${"x".repeat(LIMITS.name - 1)}🎾`)[0], "x".repeat(LIMITS.name - 1), "an emoji isn't cut in half");
  assert.deepEqual(namesIn("S\u202eam\u0000"), ["S am"]);
});

test("everyone in the team can be ticked, whichever shot they were on, and a name typed twice is one person", () => {
  const old = { ...joined({ ...team, aim: { on: "court", stroke: "backhand", shot: "drop", size: "standard" } }, "Ben", "left"), counts: [{ at: NOW - 20 * DAY_MS, kind: "first" as const, hit: 9, of: 40 }] };
  const s = [joined(team, "Ana", "right"), old, { ...joined(team, "Ana", "right"), ended: true }].reduce(putPlan, base);
  assert.deepEqual(peopleOf(s, team, ["Cy"]).map((p) => [p.name, Boolean(p.plan), Boolean(p.last)]), [["Ana", true, false], ["Ben", false, true], ["Cy", false, false]]);
  const first = { ...setupOf(EMPTY_BOOK, s, team), off: [named(s, "Ana").id, old.id] };
  const { setup, added, had } = addNames(s, team, first, "ana, Cy, Dee, cy");
  assert.deepEqual([added, had, setup.names], [["Cy", "Dee"], ["Ana"], ["Cy", "Dee"]]);
  assert.deepEqual(tickedOf(s, team, setup).map((p) => p.name), ["Ana", "Cy", "Dee"]);
  assert.deepEqual(tickedOf(s, team, { ...setup, off: [...setup.off, typed("Cy")] }).map((p) => p.name), ["Ana", "Dee"]);
  const all = begin(s, team, { ...setup, off: [] })!;
  const ben = all.store.plans.filter((p) => p.player === "Ben");
  assert.equal(ben.length, 2, "a new plan for the new shot, and the old one kept");
  assert.equal(ben[1].hand, "left");
  assert.equal(all.store.plans.filter((p) => p.player === "Ana" && !p.ended).length, 1);
  assert.equal(begin(base, team, { team: team.id, courts: 3, off: [], names: [] }), null);
});

test("they're dealt out evenly, and everyone hits once and taps once", () => {
  assert.deepEqual(deal([1, 2, 3, 4, 5, 6, 7], 3), [[1, 4, 7], [2, 5], [3, 6]]);
  for (let n = 1; n <= 7; n += 1) {
    for (let courts = 1; courts <= 6; courts += 1) {
      let { store, session } = run(n, courts);
      const sizes = courtsOf(store, session).map((c) => c.all.length);
      assert.ok(Math.max(...sizes) - Math.min(...sizes) <= 1, `${n} on ${courts}: ${sizes}`);
      const [hit, tapped] = [[] as string[], [] as string[]];
      for (let guard = 0; guard < 20; guard += 1) {
        const turn = courtsOf(store, session).findLast((c) => c.turns.length)?.turns[0]; // any court may go first
        if (!turn) break;
        if (guard === 2 && turn.taps) session = goLater(session, turn.hits.id); // and somebody may ask to wait
        const now = courtsOf(store, session).findLast((c) => c.turns.length)!.turns[0];
        hit.push(now.hits.player);
        if (now.taps) tapped.push(now.taps.player);
        assert.notEqual(now.hits.id, now.taps?.id);
        store = put(store, now.hits.player, 10);
      }
      assert.deepEqual(hit.sort(), NAMES.slice(0, n));
      assert.deepEqual(tapped.sort(), courtsOf(store, session).filter((c) => c.all.length > 1).flatMap((c) => c.all.map((p) => p.player)).sort());
    }
  }
});

test("a court moves on by itself when that player's count is in, and the others don't", () => {
  const { store, session } = run(7, 3);
  assert.deepEqual(courtsOf(store, session).map(show), [["Ana/Dee", "Dee/Gus", "Gus/Ana"], ["Ben/Eli", "Eli/Ben"], ["Cy/Flo", "Flo/Cy"]]);
  const next = courtsOf(put(store, "Ana", 14), session);
  assert.deepEqual(next.map(show), [["Dee/Gus", "Gus/Ana"], ["Ben/Eli", "Eli/Ben"], ["Cy/Flo", "Flo/Cy"]]);
  assert.deepEqual(next[0].done.map((d) => [d.plan.player, d.count.hit]), [["Ana", 14]]);
  // Out of turn, from their own phone: nobody is asked to hit or tap twice.
  assert.deepEqual(show(courtsOf(put(store, "Dee", 14), session)[0]), ["Ana/Dee", "Gus/Ana"]);
  assert.deepEqual(show(courtsOf(store, goLater(session, named(store, "Ana").id))[0]), ["Dee/Gus", "Gus/Ana", "Ana/Dee"]);
});

test("one phone passed round gets to everyone", () => {
  let { store, session } = run(7, 3);
  let at = named(store, "Ana").id;
  const order = ["Ana"];
  for (let i = 0; i < 10; i += 1) {
    store = put(store, planOf(store, at)!.player, 10);
    const next = nextUp(courtsOf(store, session), at);
    if (!next) break;
    order.push(next.turn.hits.player);
    at = next.turn.hits.id;
  }
  assert.deepEqual(order, ["Ana", "Dee", "Gus", "Ben", "Eli", "Cy", "Flo"]);
  session = leave(session, named(store, "Gus").id);
  assert.deepEqual([tallyOf(store, session).here, tallyOf(store, session).left.length], [6, 0]);
});

test("somebody turns up late, somebody goes, and a court is lost", () => {
  const { store, session } = run(6, 3);
  const late = putPlan(put(store, "Ben", 10), joined(team, "Gus", "right"));
  const id = named(late, "Gus").id;
  const more = turnUp(late, session, id);
  assert.deepEqual(show(courtsOf(late, more)[1]), ["Eli/Gus", "Gus/Ben"], "onto the court with the fewest to go");
  assert.equal(turnUp(late, more, id), more);
  const two = redeal(late, more, 2);
  assert.deepEqual(courtsOf(late, two).map((c) => c.turns[0].hits.player), ["Ana", "Eli"], "whoever is hitting stays on");
  assert.equal(tallyOf(late, two).here, 7);
  assert.equal(tallyOf(late, two).done.length, 1);
  assert.equal(courtsOf(late, redeal(late, two, 6)).flatMap((c) => c.all).length, 7);
});

test("what they count comes from the rules everyone goes by, so a second session is a re-test", () => {
  const first = run(2, 1);
  const kinds = (s: Store, now: number) => s.plans.map((p) => kindNow(p, now));
  assert.deepEqual(kinds(first.store, NOW), ["first", "first"]);
  const once = put(put(first.store, "Ana", 14), "Ben", 20);
  assert.deepEqual(kinds(once, NOW + 7 * DAY_MS), ["practice", "practice"]);
  assert.deepEqual(kinds(once, NOW + 14 * DAY_MS), ["retest", "retest"]);
  for (const over of [{ cue: "Finish high." }, { cue: "" }, { cue: "", noVideo: undefined }]) {
    for (const n of [0, 7, 14, 28]) {
      const p = { ...named(once, "Ana"), ...over };
      const said = theirNext(p, NOW + n * DAY_MS);
      if (said) assert.equal(kindNow(p, NOW + n * DAY_MS), said);
      else assert.equal(kindNow(p, NOW + n * DAY_MS), n < 14 ? "practice" : "retest", "a player waiting for their fix is still on court today");
    }
  }
});

test("a session has the counts from its own day, and no others", () => {
  const { store, session } = run(2, 1);
  const ana = named(store, "Ana");
  const at = (ms: number, kind: Kind, hit = 5): Count => ({ at: stamp(session.at + ms), kind, hit, of: 40 });
  assert.equal(countIn(addCount(ana, at(-DAY_MS, "first")), session), undefined);
  assert.equal(countIn(addCount(ana, at(LONG_MS + 60_000, "practice")), session), undefined);
  assert.equal(countIn(addCount(addCount(ana, at(0, "first", 9)), at(120_000, "practice", 3)), session)?.hit, 9, "one each, and the first count over a practice after it");
  const noon = { ...session, at: new Date(2026, 11, 8, 12).getTime() };
  const early = (kind: Kind): Plan => addCount(ana, { at: new Date(2026, 11, 8, 11, 30).getTime(), kind, hit: 7, of: 40 });
  assert.equal(countIn(early("first"), noon)?.hit, 7, "counted while the captain was still typing names");
  assert.equal(countIn(early("practice"), noon), undefined);
  assert.deepEqual([isLive(session, NOW), isLive(session, NOW + LONG_MS + 60_000), isLive(undefined, NOW)], [true, false, false]);
});

test("a set put down for somebody else's is picked up where it stopped", () => {
  const { store } = run(2, 1);
  const [ana, ben] = [named(store, "Ana").id, named(store, "Ben").id];
  const half = { ...store, open: { id: ana, kind: "first" as const, marks: "iooi" } };
  const one = pickUp(half, EMPTY_BOOK, ben);
  assert.deepEqual([one.store.open, one.book.parked.length, ballsIn(one.store, one.book, ana, "first")], [null, 1, 4]);
  const two = pickUp({ ...one.store, open: { id: ben, kind: "first", marks: "i" } }, one.book, ana);
  assert.deepEqual([two.store.open?.marks, two.book.parked.map((o) => o.id)], ["iooi", [ben]]);
  assert.equal(ballsIn(two.store, two.book, ana, "retest"), 0);
  const done = putDown(two.store, two.book, ana);
  assert.deepEqual([done.store.open, done.book.parked.length], [null, 1]);
  assert.equal(putDown(done.store, done.book, ben).book.parked.length, 0);
});

test("two numbers typed in are checked", () => {
  assert.deepEqual(typedCount("23", " 40 "), { hit: 23, of: 40 });
  assert.deepEqual(typedCount("0", "1"), { hit: 0, of: 1 });
  for (const [hit, of, field] of [["", "40", "hit"], ["2.5", "40", "hit"], ["-1", "40", "hit"], ["41", "40", "hit"], ["3", "2", "hit"], ["3", "", "of"], ["3", "0", "of"], ["3", "41", "of"], ["1e1", "40", "hit"], ["3", "٤٠", "of"]]) {
    const r = typedCount(hit, of);
    assert.ok("wrong" in r && r.field === field, `${hit} of ${of}`);
  }
});

test("the message has the team's number and nobody's own", () => {
  const { store, session } = run(4, 2);
  const url = "https://x.example/#team=a";
  const say = (s: Store, naming = false) => sessionMessage(team, session, tallyOf(s, session), movedOf(s, team, NOW), NOW, url, naming);
  const two = put(put(store, "Ana", 14), "Ben", 21);
  assert.equal(say(two), `Imperial squash: 2 of 4 counted today. 2 still to count. Haven't done yours? ${url}`, "under three, the total would say whose it is");
  const three = put(two, "Cy", 31);
  assert.equal(say(three), `Imperial squash: 3 of 4 counted today. 66 of 120 in, 55%. 1 still to count. Haven't done yours? ${url}`);
  assert.equal(say(three, true), `Imperial squash: 3 of 4 counted today. 66 of 120 in, 55%. Still to count: Dee. Haven't done yours? ${url}`);
  assert.equal(say(put(three, "Dee", 14), true), `Imperial squash: all 4 counted today. 80 of 160 in, 50%. Haven't done yours? ${url}`);
  for (const name of ["Ana", "Ben", "Cy"]) assert.ok(!say(three, true).includes(name));
  const later = sessionMessage(team, session, tallyOf(three, session), movedOf(three, team, NOW), NOW + 3 * DAY_MS, url, false);
  assert.match(later, /counted on \d+ \w+\./);
});

test("from three re-tests it says how the team moved, and never why", () => {
  const then = NOW - 14 * DAY_MS;
  const old = NAMES.slice(0, 4).reduce((s, name, i) => putPlan(s, { ...joined(team, name, "right"), made: then, counts: [{ at: then, kind: "first", hit: 10 + i, of: 40 }] }), base);
  const { store, session } = begin(old, team, { team: team.id, courts: 2, off: [], names: [] })!;
  assert.ok(store.plans.every((p) => kindNow(p, NOW) === "retest"));
  const say = (s: Store) => sessionMessage(team, session, tallyOf(s, session), movedOf(s, team, NOW), NOW, "u", false);
  const two = put(put(store, "Ana", 20, "retest"), "Ben", 20, "retest");
  assert.doesNotMatch(say(two), /%|more often/);
  const three = put(two, "Cy", 8, "retest");
  assert.equal(say(three), "Imperial squash: 3 of 4 counted today. 48 of 120 in, 40%. 2 of 3 hit the target more often. 28% in at the first count, 40% at the re-test. 1 still to count. Haven't done yours? u");
  assert.doesNotMatch(say(three), /because|thanks to|fix|worked|improve/i);
  assert.equal(firstOf(named(three, "Ana"))?.hit, 10);
});

test("the day to come back is the last of theirs, and only one still to come", () => {
  const { store } = run(3, 1);
  assert.equal(dueDay(store.plans, NOW), null);
  const s = put(put(store, "Ana", 10), "Ben", 10, "first", NOW - 3 * DAY_MS);
  assert.equal(dueDay(s.plans, NOW), NOW + 14 * DAY_MS);
  assert.equal(dueDay(s.plans, NOW + 14 * DAY_MS), null);
});

test("first names, unless two share one", () => {
  const p = (player: string) => joined(team, player, "right");
  assert.equal(firstNames([p("Sam Kerr"), p("Priya Shah"), p("Sam Jones")]), "Sam Kerr, Priya and Sam Jones");
  assert.equal(firstNames([p("Jo")]), "Jo");
});

test("a place to hit from has the sport's own name", () => {
  const of = (shot: string) => placeWords({ aim: { on: "words", shot, target: "In" } }).one;
  assert.deepEqual([placeWords(team).many, of("7-iron"), of("first serve"), of("badminton low serve")], ["courts", "bay", "court", "station"]);
});

test("what the book keeps is read back, and anything broken is left out", () => {
  const b: Book = { ...putSetup(putSession(EMPTY_BOOK, run(3, 2).session), { team: "team0001", courts: 3, off: ["abcd1234", "+sam"], names: ["Sam"] }), parked: [{ id: "abcd1234", kind: "first", marks: "iio" }], same: [["gone0001", "now00001"]], apart: [["sama0001", "samb0001"]] };
  assert.deepEqual(parseBook(JSON.stringify(b)), b);
  for (const raw of [null, "", "{", "3", "null", "[]"]) assert.deepEqual(parseBook(raw), EMPTY_BOOK);
  const bad = parseBook(JSON.stringify({
    setups: [{ team: "../x" }, { team: "team0001", courts: 99, off: [4, "<b>", "abcd1234"], names: ["", 3, "S\u202eam", "x".repeat(99)] }, 7],
    sessions: [{ team: "team0001", at: "x", lanes: [] }, { team: "team0002", at: 1e12, lanes: [["abcd1234", "abcd1234", 4], ["abcd1234", "efgh5678"], "x"], later: ["nobody01", "efgh5678"] }],
    parked: [{ id: "abcd1234", kind: "first", marks: "xyz" }, { id: "abcd1234", kind: "zz", marks: "i" }],
    same: [["abcd1234"], ["abcd1234", "abcd1234"], "x"], apart: "x",
  }));
  assert.deepEqual(bad.setups, [{ team: "team0001", courts: 6, off: ["abcd1234"], names: ["S am", "x".repeat(LIMITS.name)] }]);
  assert.deepEqual(bad.sessions.map((s) => [s.lanes, s.later]), [[[["abcd1234"], ["efgh5678"], []], ["efgh5678"]]]);
  assert.deepEqual([bad.parked, bad.same, bad.apart], [[], [], []]);
  assert.deepEqual(forgetTeam(b, "team0001").sessions, []);
});

test("a plan that became another is that one everywhere, however many times", () => {
  const session: Session = { team: "team0001", at: NOW, lanes: [["aaaa0001", "bbbb0001"], ["cccc0001"]], later: ["aaaa0001"] };
  let b = became(putSession({ ...EMPTY_BOOK, apart: [["aaaa0001", "dddd0001"]], parked: [{ id: "aaaa0001", kind: "first", marks: "ii" }] }, session), "aaaa0001", "eeee0001");
  assert.deepEqual([b.sessions[0].lanes[0], b.sessions[0].later, b.apart, b.parked[0].id], [["eeee0001", "bbbb0001"], ["eeee0001"], [["eeee0001", "dddd0001"]], "eeee0001"]);
  b = became(b, "eeee0001", "cccc0001");
  assert.deepEqual(b.sessions[0].lanes, [["bbbb0001"], ["cccc0001"]], "somebody already on a court isn't on two");
  assert.deepEqual([nowOf(b, "aaaa0001"), nowOf(b, "eeee0001"), nowOf(b, "zzzz0001")], ["cccc0001", "cccc0001", "zzzz0001"]);
});
