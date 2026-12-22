// A team counting together. Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { EMPTY_BOOK, LONG_MS, became, forgetTeam, nowOf, parseBook, putSession, putSetup, typed, type Book, type Session } from "./book";
import { DAY_MS, EMPTY_STORE, LIMITS, addCount, clock, decode, dropCount, encode, firstOf, joined, keepOpen, planOf, putPlan, putTeam, refresh, stamp, stateOf, takeIn, tapped, theirNext, type Count, type Kind, type Plan, type Store, type Team } from "./plan";
import { EARLY_DAYS, addNames, beforeOf, begin, bringIn, canCarryOn, carryOn, countIn, courtsOf, deal, dueDay, firstNames, goLater, isHere, isLive, kindNow, kindsIn, leave, movedOf, namesIn, nextUp, onShot, peopleOf, placeWords, redeal, seat, sessionMessage, setupOf, soon, soonWords, tallyOf, tickedOf, turnUp, typedCount, typedIn, whatNow, type Court } from "./session";
import { arrive } from "./twins";
import { day } from "./words";

const NOW = clock();
const team: Team = { id: "team0001", team: { id: "team0001", name: "Imperial squash" }, made: NOW, coach: "Alex", player: "", hand: "right", aim: { on: "court", stroke: "forehand", shot: "straight-drive", size: "standard" }, fix: null, cue: "", drill: "", gap: 2, other: "", counts: [], remote: true, noVideo: true };
const base = putTeam(EMPTY_STORE, team);
const NAMES = ["Ana", "Ben", "Cy", "Dee", "Eli", "Flo", "Gus"];
const run = (n: number, courts: number, t = team) => begin(putTeam(EMPTY_STORE, t), t, { team: t.id, courts, off: [], names: NAMES.slice(0, n), left: [] })!;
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
  assert.equal(begin(base, team, { team: team.id, courts: 3, off: [], names: [], left: [] }), null);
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

test("a new name has the hand the captain gave it, and somebody known keeps their own", () => {
  const old = { ...joined({ ...team, aim: { on: "court", stroke: "backhand", shot: "drop", size: "standard" } }, "Ben", "left"), counts: [] };
  const { store, session } = begin(putPlan(base, old), team, { team: team.id, courts: 1, off: [], names: ["Ana", "Cy"], left: ["Cy", "Ben"] })!;
  const hands = (st: Store) => courtsOf(st, session)[0].all.map((p) => [p.player, p.hand]);
  assert.deepEqual(hands(store), [["Ben", "left"], ["Ana", "right"], ["Cy", "left"]]);
  const more = bringIn(store, team, session, { text: "Dee, ana", hand: "left" });
  assert.deepEqual(more.who.map((p) => [p.player, p.hand]), [["Dee", "left"]], "and somebody here already isn't added again");
  assert.equal(isHere(more.session, more.who[0].id), true);
  const known = putPlan(more.store, joined(team, "Eli", "right"));
  assert.deepEqual(bringIn(known, team, more.session, { key: named(known, "Eli").id }).session.lanes[0].length, 5);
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
  assert.equal(say(put(three, "Dee", 14), true), `Imperial squash: all 4 counted today. 80 of 160 in, 50%. Weren't there? Count yours: ${url}`);
  for (const name of ["Ana", "Ben", "Cy"]) assert.ok(!say(three, true).includes(name));
  const later = sessionMessage(team, session, tallyOf(three, session), movedOf(three, team, NOW), NOW + 3 * DAY_MS, url, false);
  assert.match(later, /counted on \d+ \w+\./);
});

test("from three re-tests it says how the team moved, and never why", () => {
  const then = NOW - 14 * DAY_MS;
  const old = NAMES.slice(0, 4).reduce((s, name, i) => putPlan(s, { ...joined(team, name, "right"), made: then, counts: [{ at: then, kind: "first", hit: 10 + i, of: 40 }] }), base);
  const { store, session } = begin(old, team, { team: team.id, courts: 2, off: [], names: [], left: [] })!;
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
  const b: Book = { ...putSetup(putSession(EMPTY_BOOK, run(3, 2).session), { team: "team0001", courts: 3, off: ["abcd1234", "+sam"], names: ["Sam", "Jo"], left: ["Jo"] }), same: [["gone0001", "now00001"]], apart: [["sama0001", "samb0001"]] };
  assert.deepEqual(parseBook(JSON.stringify(b)), b);
  for (const raw of [null, "", "{", "3", "null", "[]"]) assert.deepEqual(parseBook(raw), EMPTY_BOOK);
  const bad = parseBook(JSON.stringify({
    setups: [{ team: "../x" }, { team: "team0001", courts: 99, off: [4, "<b>", "abcd1234"], names: ["", 3, "S\u202eam", "x".repeat(99)], left: ["nobody", "S am", 4] }, 7],
    sessions: [{ team: "team0001", at: "x", lanes: [] }, { team: "team0002", at: 1e12, lanes: [["abcd1234", "abcd1234", 4], ["abcd1234", "efgh5678"], "x"], later: ["nobody01", "efgh5678"] }],
    same: [["abcd1234"], ["abcd1234", "abcd1234"], "x"], apart: "x",
  }));
  assert.deepEqual(bad.setups, [{ team: "team0001", courts: 6, off: ["abcd1234"], names: ["S am", "x".repeat(LIMITS.name)], left: ["S am"] }]);
  assert.deepEqual(bad.sessions.map((s) => [s.lanes, s.later]), [[[["abcd1234"], ["efgh5678"], []], ["efgh5678"]]]);
  assert.deepEqual([bad.same, bad.apart], [[], []]);
  assert.deepEqual(forgetTeam(b, "team0001").sessions, []);
});

test("a plan that became another is that one everywhere, however many times", () => {
  const session: Session = { team: "team0001", at: NOW, lanes: [["aaaa0001", "bbbb0001"], ["cccc0001"]], later: ["aaaa0001"] };
  let b = became(putSession({ ...EMPTY_BOOK, apart: [["aaaa0001", "dddd0001"]] }, session), "aaaa0001", "eeee0001");
  assert.deepEqual([b.sessions[0].lanes[0], b.sessions[0].later, b.apart], [["eeee0001", "bbbb0001"], ["eeee0001"], [["eeee0001", "dddd0001"]]]);
  b = became(b, "eeee0001", "cccc0001");
  assert.deepEqual(b.sessions[0].lanes, [["bbbb0001"], ["cccc0001"]], "somebody already on a court isn't on two");
  assert.deepEqual([nowOf(b, "aaaa0001"), nowOf(b, "eeee0001"), nowOf(b, "zzzz0001")], ["cccc0001", "cccc0001", "zzzz0001"]);
});

test("pasted names split on and, and on &, but never inside a name", () => {
  assert.deepEqual(namesIn("Beth, Cam and Dee"), ["Beth", "Cam", "Dee"]);
  assert.deepEqual(namesIn("Beth, Cam, and Dee"), ["Beth", "Cam", "Dee"]);
  assert.deepEqual(namesIn("Sandy AND Andy & Ferdinand&Mandy"), ["Sandy", "Andy", "Ferdinand", "Mandy"]);
  assert.deepEqual(namesIn("Anders and Rolande\nand Brandon and"), ["Anders", "Rolande", "Brandon"]);
  assert.deepEqual(namesIn("And\u00e9; Randa"), ["Andé", "Randa"]);
  assert.deepEqual(namesIn("[18:02, 22/12/2026] Sam & Jo: both of us"), ["Sam & Jo"], "a chat's sender is one phone");
});

test("what is typed in the box is there after a reload, and gone once it's added", () => {
  const text = "Beth, Cam and\nDee ";
  const kept = parseBook(JSON.stringify(putSetup(EMPTY_BOOK, { ...setupOf(EMPTY_BOOK, base, team), text })));
  const setup = setupOf(kept, base, team);
  assert.equal(setup.text, text, "every space and line of it, so typing carries on where it was");
  const { setup: next } = addNames(base, team, setup, setup.text!);
  assert.deepEqual([next.names, next.text], [["Beth", "Cam", "Dee"], undefined]);
  assert.equal(parseBook(JSON.stringify(putSetup(EMPTY_BOOK, { ...setup, text: 4 as unknown as string }))).setups[0].text, undefined);
  assert.ok(parseBook(JSON.stringify(putSetup(EMPTY_BOOK, { ...setup, text: "x".repeat(99_999) }))).setups[0].text!.length < 10_000);
});

test("a session put away by mistake can be gone back to, with everything in it", () => {
  const { store, session } = run(3, 1);
  const s = put(put(store, "Ana", 14), "Ben", 9);
  const over = parseBook(JSON.stringify(putSession(EMPTY_BOOK, { ...session, over: true }))).sessions[0];
  assert.equal(isLive(over, NOW), false);
  assert.equal(canCarryOn(s, over, NOW), true);
  const back = carryOn(s, team, over);
  assert.equal(isLive(back.session, NOW), true);
  assert.deepEqual(tallyOf(back.store, back.session).done.map((d) => d.count.hit), [14, 9]);
  assert.equal(canCarryOn(put(s, "Cy", 9), over, NOW), false, "everyone had counted, so there's nothing to go back for");
  assert.equal(canCarryOn(s, session, NOW), false, "it's still on");
  assert.equal(canCarryOn(s, over, NOW + LONG_MS), false, "another day");
  // Practice they had done is still theirs, which it wasn't in a new session.
  const first = [...store.plans].reduce((x, p) => putPlan(x, addCount(p, { at: NOW - 6 * DAY_MS, kind: "first", hit: 9, of: 40 })), store);
  const did = put(first, "Ana", 11, "practice");
  assert.equal(tallyOf(did, carryOn(did, team, over).session).done.length, 1);
});

test("a count taken out stays out, whatever the player's phone sends, and they count again as a first count", () => {
  const { store: st, session } = run(2, 1);
  const theirs = addCount(named(st, "Ana"), { at: NOW, kind: "first", hit: 39, of: 40 }); // on Ana's phone
  let { store } = arrive(st, EMPTY_BOOK, theirs);
  assert.equal(countIn(named(store, "Ana"), session)?.hit, 39);
  store = putPlan(store, dropCount(named(store, "Ana"), theirs.counts[0]));
  // Ana's phone still has it, so it offers practice, and sends both.
  const both = addCount(theirs, { at: NOW + 60_000, kind: "practice", hit: 12, of: 20 });
  const again = arrive(store, EMPTY_BOOK, both);
  const ana = named(again.store, "Ana");
  assert.deepEqual(ana.counts.map((c) => c.kind), ["practice"], "the count that was taken out is still out");
  assert.equal(countIn(ana, session), undefined, "practice doesn't stand in for the first count they still owe");
  assert.equal(kindNow(ana, NOW), "first");
  const done = takeIn(again.store, addCount(ana, { at: NOW + 120_000, kind: "first", hit: 17, of: 40 }));
  assert.equal(countIn(named(done, "Ana"), session)?.hit, 17);
  assert.equal(countIn(named(arrive(done, EMPTY_BOOK, both).store, "Ana"), session)?.hit, 17, "nor does it come back after that");
  // The code for Ana's own phone takes it off there too, and it asks for a first count.
  const got = decode(encode(named(store, "Ana")))!;
  const hers = refresh(theirs, got);
  assert.deepEqual([hers.counts.length, stateOf(hers, NOW)], [0, "start"]);
});

test("a practice count typed in and then sent as well is one count", () => {
  const { store, session } = run(1, 1);
  const first = put(store, "Ana", 9, "first", NOW - 6 * DAY_MS);
  const theirs = addCount(named(first, "Ana"), { at: NOW, kind: "practice", hit: 11, of: 20 });
  const typedHere = put(first, "Ana", 11, "practice", NOW + 2 * 60_000);
  const { store: s, news } = arrive(typedHere, EMPTY_BOOK, theirs);
  assert.deepEqual([named(s, "Ana").counts.length, news], [2, 0]);
  assert.equal(countIn(named(s, "Ana"), session)?.hit, 11);
  const more = (c: Partial<Count>) => named(arrive(typedHere, EMPTY_BOOK, addCount(theirs, { at: NOW - 60_000, kind: "practice", hit: 11, of: 20, ...c })).store, "Ana").counts.length;
  assert.equal(more({}), 3, "two sets on their own phone, one of them typed in here: two");
  assert.equal(more({ hit: 12 }), 3, "another score is another set");
});

const drop: Team = { ...team, aim: { on: "court", stroke: "backhand", shot: "drop", size: "standard" } };

test("a count is part of the session only when it's on the shot the team counts now", () => {
  const { store, session } = run(2, 1);
  const zed = joined(team, "Zed", "right"); // on the first link, before the shot changed
  const count = (p: Plan): Plan => addCount(p, { at: NOW, kind: "first", hit: 36, of: 40 });
  const st = putPlan(store, count(zed));
  assert.ok(isHere(seat(st, team, session, count(zed), NOW)!, zed.id), "somebody late on tonight's shot is in");
  const changed = onShot(putTeam(st, drop), drop, session);
  assert.equal(seat(changed.store, drop, changed.session, count(zed), NOW), null, "the shot before isn't");
  const ana = named(store, "Ana");
  assert.equal(seat(changed.store, drop, changed.session, count(ana), NOW), null, "and nobody is on court twice");
  assert.equal(seat(st, team, session, { ...count(zed), ended: true }, NOW), null, "nor is a plan that has ended");
  assert.equal(seat(st, team, session, zed, NOW), null, "nor one with nothing in it from today");
  assert.equal(seat(st, team, { ...session, over: true }, count(zed), NOW), null);
  assert.equal(seat(st, undefined, session, count(zed), NOW), null);
});

test("when the shot changes, everyone on court counts the new one, and what they did before stays on the old one", () => {
  const { store, session } = run(4, 2);
  let s = put(store, "Ana", 14);
  s = keepOpen(s, { id: named(s, "Ben").id, kind: "first", marks: "iioio" }); // half way through a set
  s = putTeam(s, drop);
  const { store: st, session: now } = onShot(s, drop, goLater(session, named(s, "Dee").id));
  const lanes = courtsOf(st, now);
  assert.deepEqual(lanes.map((c) => c.all.map((p) => p.player)), [["Ana", "Cy"], ["Ben", "Dee"]], "on the courts they were on");
  assert.ok(lanes.every((c) => c.all.every((p) => p.aim.on === "court" && p.aim.shot === "drop" && p.counts.length === 0)));
  assert.deepEqual(lanes.map(show), [["Ana/Cy", "Cy/Ana"], ["Ben/Dee", "Dee/Ben"]]);
  assert.deepEqual([tallyOf(st, now).done.length, tallyOf(st, now).hit], [0, 0], "nothing on the old shot is in the new total");
  assert.equal(now.later.length, 1);
  const before = beforeOf(st, drop, now);
  assert.deepEqual(before.done.map((d) => [d.plan.player, d.plan.aim.on === "court" && d.plan.aim.shot, d.count.hit]), [["Ana", "straight-drive", 14]]);
  assert.deepEqual(before.open.map((o) => [o.plan.player, o.kind, o.n]), [["Ben", "first", 5]]);
  assert.equal(tapped(st, before.open[0].plan.id, "first"), 5);
  // Cy and Dee had done nothing yet, so nothing is left behind on the wrong shot.
  assert.deepEqual(NAMES.slice(0, 4).map((n) => st.plans.filter((p) => p.player === n).length), [2, 2, 1, 1]);
  // It's all there after a reload.
  assert.deepEqual(parseBook(JSON.stringify(putSession(EMPTY_BOOK, now))).sessions[0], now);

  // Ben finishes that set: his, on the shot it was made at, and still not in the total.
  const ben = before.open[0].plan;
  const done = takeIn(keepOpen(st, { id: ben.id, kind: "first", marks: "" }), addCount(ben, { at: NOW + 1, kind: "first", hit: 30, of: 40 }));
  assert.equal(tallyOf(done, now).done.length, 0);
  assert.deepEqual([beforeOf(done, drop, now).done.length, beforeOf(done, drop, now).open.length], [2, 0]);

  // Changed back: the counts that were made come with it, and nobody has a third plan.
  const back = onShot(putTeam(st, team), team, now);
  assert.deepEqual(tallyOf(back.store, back.session).done.map((d) => [d.plan.player, d.count.hit]), [["Ana", 14]]);
  assert.equal(tapped(back.store, courtsOf(back.store, back.session)[1].turns[0].hits.id, "first"), 5, "and Ben can carry on");
  assert.ok(NAMES.slice(0, 4).every((n) => back.store.plans.filter((p) => p.player === n).length <= 2));
  assert.deepEqual(beforeOf(back.store, team, back.session), { done: [], open: [] });
});

test("a change of shot leaves a finished session as it was, and doesn't mix up two of one name", () => {
  const { store, session } = run(2, 1);
  const all = putTeam(put(put(store, "Ana", 14), "Ben", 9), drop);
  const { store: st, session: now } = onShot(all, drop, session);
  assert.deepEqual([st, now], [all, { ...session, over: true }]);
  assert.equal(tallyOf(st, now).hit, 23);
  assert.deepEqual(onShot(store, team, session), { store, session }, "only the words changed, or the feed");

  const [one, two] = [joined(team, "Sam", "right"), joined(team, "Sam", "left")];
  const sams = [addCount(one, { at: NOW, kind: "first", hit: 5, of: 40 }), addCount(two, { at: NOW, kind: "first", hit: 6, of: 40 }), joined(team, "Cy", "right")].reduce(putPlan, base);
  const live: Session = { team: team.id, at: NOW, lanes: [sams.plans.map((p) => p.id)], later: [] };
  const next = onShot(putTeam(sams, drop), drop, live);
  assert.deepEqual(courtsOf(next.store, next.session)[0].all.map((p) => [p.player, p.hand]), sams.plans.map((p) => [p.player, p.hand]));
});

test("a re-test due in a few days is counted today only when the captain says so", () => {
  const deb = addCount(joined(team, "Deb", "right"), { at: NOW - 12 * DAY_MS, kind: "first", hit: 12, of: 40 }); // due after 14
  const due = day(NOW + 2 * DAY_MS);
  assert.deepEqual([soon(deb, NOW), kindNow(deb, NOW), kindNow(deb, NOW, true)], [true, "practice", "retest"]);
  assert.equal(whatNow(deb, "practice"), `Practice, 20 balls. Re-test due ${due}.`, "told before they hit, not after");
  assert.equal(whatNow(deb, "retest"), "Re-test, 40 balls.");
  assert.equal(whatNow(joined(team, "Eli", "right"), "first"), "First count, 40 balls.");
  assert.equal(soonWords([deb]), `Deb's re-test is due on ${due}.`);
  assert.equal(soonWords([deb, { ...deb, id: "other001" }]), `2 re-tests are due on ${due}.`);

  // Nobody else changes: not one who counted last week, one whose re-test is weeks away, or a first count.
  const at = (days: number) => ({ ...deb, counts: [{ ...deb.counts[0], at: NOW - days * DAY_MS }] });
  assert.deepEqual([14 - EARLY_DAYS - 1, 14 - EARLY_DAYS, 13, 14].map((d) => [soon(at(d), NOW), kindNow(at(d), NOW, true)]), [[false, "practice"], [true, "retest"], [true, "retest"], [false, "retest"]]);
  assert.equal(kindNow(at(2), NOW, true), "practice");
  assert.equal(kindNow(joined(team, "Eli", "right"), NOW, true), "first");
  assert.equal(soon({ ...deb, gap: 1, counts: [{ ...deb.counts[0], at: NOW - 3 * DAY_MS }] } as Plan, NOW), false, "never days after the count it's set beside");

  // What the captain said is kept with the session, and is about this shot only.
  const st = putPlan(base, deb);
  const made = begin(st, team, setupOf(EMPTY_BOOK, st, team), true)!;
  const kept = parseBook(JSON.stringify(putSession(EMPTY_BOOK, made.session))).sessions[0];
  assert.equal(kept.early, true);
  assert.equal(begin(st, team, setupOf(EMPTY_BOOK, st, team))!.session.early, undefined, "never by itself");
  assert.equal(onShot(putTeam(st, drop), drop, kept).session.early, undefined);
  const after = takeIn(made.store, addCount(planOf(made.store, deb.id)!, typedIn(deb, "retest", 20, 40)));
  assert.equal(tallyOf(after, kept).again, true);
  assert.equal(kindsIn(tallyOf(after, kept).done), "Re-test.");
  assert.equal(soon(planOf(after, deb.id)!, NOW), false, "and the next one is weeks away");
});

test("a total says which kinds of count are in it", () => {
  const d = (kind: Kind) => ({ plan: joined(team, "Ana", "right"), count: { at: NOW, kind, hit: 1, of: 2 } });
  assert.equal(kindsIn([d("retest"), d("retest")]), "Re-tests.");
  assert.equal(kindsIn([d("first")]), "First count.");
  assert.equal(kindsIn([d("practice"), d("retest"), d("retest")]), "2 re-tests and 1 practice count.");
  assert.equal(kindsIn([d("practice"), d("retest"), d("first")]), "1 first count, 1 re-test and 1 practice count.");
});

test("a typed practice count keeps the step it was made on", () => {
  const first: Count = { at: NOW - 6 * DAY_MS, kind: "first", hit: 4, of: 40 };
  const ana: Plan = { ...joined(team, "Ana", "right"), cue: "Racket up early.", practice: { at: NOW - 9 * DAY_MS, step: null }, counts: [first] };
  assert.equal(typedIn(ana, "practice", 9, 20).step, 0);
  assert.equal(whatNow(ana, "practice"), `Practice, 20 balls. A bigger box. Re-test due ${day(first.at + 14 * DAY_MS)}.`);
  assert.ok(!("step" in typedIn({ ...ana, practice: undefined }, "practice", 9, 20)));
  assert.ok(!("step" in typedIn(ana, "retest", 9, 40)));
});
