// Tapping a match in. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/game/match-tap.test.ts

import assert from "node:assert/strict";
import test from "node:test";
import { MOST_POINTS, addPoint, newMatch, scoreOf, setsLine, type Format, type Match, type Side } from "./match";
import { askOf, back, canGoBack, doubleFault, endPoint, moreFor, otherServes, parseStep, putRight, sayMore, serveIn, takeOut, unseen, type Tapping } from "./match-tap";

const NOW = 1_797_970_000_000;
const start = (format: Format = { games: 6 }, first: Side = "us"): Tapping => ({ m: newMatch({ player: "Alex", against: "Jo", first, format }, NOW), step: null });
const run = (t: Tapping, who: string): Tapping => ({ m: [...who].reduce((m: Match, c) => addPoint(m, { won: c === "u", end: "unseen" }), t.m), step: null });
const inPlay = (t: Tapping, second = false) => serveIn(t, second, NOW);

test("a point is asked for in up to three taps, and only the ones that say something get the third", () => {
  let t = start();
  assert.equal(askOf(t), "serve");
  t = inPlay(t);
  assert.deepEqual([askOf(t), t.m.points.length], ["end", 0]);
  t = endPoint(t, false, "miss", NOW + 7_400);
  assert.deepEqual([askOf(t), t.m.points], ["miss", [{ by: "us", won: false, end: "miss", secs: 7 }]], "counted before anybody is asked for more");
  t = sayMore(t, { stroke: "backhand", where: "long" });
  assert.deepEqual([askOf(t), t.m.points[0].stroke, t.m.points[0].where], ["serve", "backhand", "long"]);
  t = endPoint(inPlay(t), true, "miss", NOW + 1);
  assert.equal(askOf(t), "serve", "how the other one missed isn't asked");
  assert.equal(askOf(doubleFault(t)), "serve");
  assert.deepEqual([moreFor({ won: true, end: "winner" }), moreFor({ won: false, end: "winner" }), moreFor({ won: false, end: "serve" }), moreFor({ won: true, end: "serve" }), moreFor({ won: false, end: "double" }), moreFor({ won: false, end: "unseen" })], ["winner", "why", "return", null, null, null]);
});

test("a second serve is kept, and a time that includes a phone call isn't", () => {
  const t = endPoint(inPlay(start(), true), true, "serve", NOW + 1000 * 60 * 20);
  assert.deepEqual(t.m.points, [{ by: "us", won: true, end: "serve", second: true }]);
  assert.equal(endPoint(inPlay(start()), true, "serve", NOW + 60_000).m.points[0].secs, 31);
  assert.equal(endPoint(inPlay(start()), true, "serve", NOW - 5_000).m.points[0].secs, 1, "a clock put back is no reason to fail");
});

test("undo takes back one tap at a time, all the way to the start", () => {
  let t = start();
  const seen: [string, number][] = [];
  const did = (next: Tapping) => {
    t = next;
    seen.push([askOf(t), t.m.points.length]);
  };
  did(t);
  did(inPlay(t, true));
  did(endPoint(t, false, "miss", NOW + 5_000));
  did(sayMore(t, { stroke: "forehand", where: "net" }));
  did(doubleFault(t));
  did(inPlay(t));
  did(endPoint(t, true, "miss", NOW + 3_000));
  did(inPlay(t));
  did(endPoint(t, false, "winner", NOW + 3_000));
  did(sayMore(t)); // Skip
  for (let i = seen.length - 2; i >= 0; i -= 1) {
    assert.equal(canGoBack(t), true);
    t = back(t);
    assert.deepEqual([askOf(t), t.m.points.length], seen[i], `back to tap ${i}`);
  }
  assert.deepEqual([canGoBack(t), back(t).m.points], [false, []]);
});

test("an ending put right straight away keeps the serve it came from and how long it took", () => {
  let t = endPoint(inPlay(start(), true), false, "miss", NOW + 9_000);
  t = back(t);
  assert.deepEqual([askOf(t), t.m.points.length], ["end", 0]);
  t = endPoint(t, true, "winner", NOW + 60_000);
  assert.deepEqual(t.m.points, [{ by: "us", won: true, end: "winner", second: true, secs: 9 }]);
  t = back(sayMore(t, { stroke: "net" }));
  assert.deepEqual([askOf(t), t.m.points[0].stroke], ["winner", undefined]);
});

test("the other one serving: said once it holds, said twice it was never said, and undo takes it back", () => {
  const t = run(start(), "ut");
  const them = otherServes(t);
  assert.deepEqual([scoreOf(them.m).server, them.m.turn], ["them", "them"]);
  assert.equal(otherServes(them).m.turn, undefined);
  assert.equal(scoreOf(back(them).m).server, "us");
  assert.equal(back(them).m.points.length, 2);
  const first = otherServes(start());
  assert.deepEqual([first.m.first, first.m.turn, canGoBack(first)], ["them", undefined, false]);
  // In the middle of a point it changes who is asked about, and the point goes on.
  const mid = otherServes(inPlay(t));
  assert.deepEqual([askOf(mid), scoreOf(mid.m).server], ["end", "them"]);
  // The point after it was served by them, and taking that point back doesn't forget it.
  const after = endPoint(mid, false, "miss", NOW + 2_000);
  assert.equal(after.m.points.at(-1)!.by, "them");
  assert.deepEqual([askOf(back(after)), scoreOf(back(after).m).server], ["end", "them"]);
});

test("in a tie-break the wrong server is put right for the rest of it", () => {
  const six = run(start({ games: 4 }), "uuuutttt".repeat(4));
  assert.equal(scoreOf(six.m).breaker, 7);
  const t = otherServes(run(six, "u"));
  const served: Side[] = [];
  let m = t.m;
  for (let i = 0; i < 4; i += 1) {
    served.push(scoreOf(m).server);
    m = addPoint(m, { won: true, end: "unseen" });
  }
  assert.deepEqual(served, ["us", "us", "them", "them"]);
});

test("a point nobody saw is only who won it, with or without the serve", () => {
  const t = unseen(inPlay(start(), true), true);
  assert.deepEqual([t.m.points, askOf(t)], [[{ by: "us", won: true, end: "unseen", second: true }], "serve"]);
  assert.deepEqual(unseen(endPoint(inPlay(start()), false, "miss", NOW + 1), false).m.points.length, 2, "while the last one could still say more");
  assert.deepEqual([back(t).m.points.length, askOf(back(t))], [0, "serve"]);
});

test("the last point of a match is asked about, then there is nothing left to tap but it can be taken back", () => {
  const nearly = run(start({ games: 4 }), "uuuu".repeat(7) + "uuu");
  let t = endPoint(inPlay(nearly), true, "winner", NOW + 2_000);
  assert.deepEqual([scoreOf(t.m).over, askOf(t)], ["us", "winner"]);
  t = sayMore(t, { stroke: "forehand" });
  assert.equal(askOf(t), "over");
  assert.deepEqual([askOf(back(back(t))), scoreOf(back(back(t)).m).over], ["end", null]);
  assert.equal(askOf(run(start({ games: 0 }), "u".repeat(MOST_POINTS))), "over", "a match can only hold so many");
});

test("an earlier point put right or taken out changes the score after it, and nothing else about it", () => {
  const t = run(start(), "uuut");
  const m = putRight(t.m, 1, { by: "us", won: false, end: "miss", stroke: "forehand", where: "wide" });
  assert.deepEqual([scoreOf(m).points, m.points[1], m.points[2]], [[2, 2], { by: "us", won: false, end: "miss", stroke: "forehand", where: "wide" }, t.m.points[2]]);
  const timed = endPoint(inPlay(start()), false, "miss", NOW + 12_000).m;
  assert.equal(putRight(timed, 0, { by: "us", won: true, end: "serve" }).points[0].secs, 12);
  assert.deepEqual(scoreOf(takeOut(t.m, 3)).points, [3, 0]);
  assert.equal(setsLine(putRight(run(start(), "uuuu").m, 3, { by: "us", won: false, end: "double" })), "");
  // Half way through a point when an earlier one is taken out: it starts again from the serve.
  assert.equal(askOf({ m: takeOut(t.m, 0), step: inPlay(t).step }), "serve");
  assert.equal(askOf({ m: putRight(t.m, 0, { by: "us", won: false, end: "double" }), step: inPlay(t).step }), "end");
});

test("the step is only this match's, and odd storage is no step at all", () => {
  const t = inPlay(start(), true), step = t.step!;
  assert.deepEqual(parseStep(JSON.stringify(step)), step);
  assert.deepEqual(parseStep(JSON.stringify({ id: "abcd", n: 3, on: "more", junk: 1 })), { id: "abcd", n: 3, on: "more" });
  assert.equal(askOf({ m: { ...t.m, id: "another1" }, step }), "serve");
  assert.equal(askOf({ m: t.m, step: { id: t.m.id, n: 0, on: "more" } }), "serve");
  for (const raw of [null, "", "null", "{}", "[]", '{"id":"abcd"}', '{"id":"abcd","n":-1,"on":"end"}', '{"id":"abcd","n":1,"on":"spoon"}']) assert.equal(parseStep(raw), null);
});
