// What a match tapped in by hand says. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/game/match-words.test.ts

import assert from "node:assert/strict";
import test from "node:test";
import { EMPTY_STORE, type Plan, type Store } from "../coach/plan";
import { addPoint, newMatch, scoreOf, tidy, type Format, type Match, type Point, type Side } from "./match";
import { answers, askToTap, call, coaches, endings, finalScore, finalWords, formatWords, gamesTold, goesIn, isTheirs, matchName, matchSent, namesIn, news, pointWords, question, scoreLine, standsAt } from "./match-words";

const NOW = 1_797_970_000_000;
const start = (format: Format = { games: 6 }, first: Side = "us", player = "Alex", against = "Jo"): Match => newMatch({ player, against, first, format }, NOW);
const run = (m: Match, who: string) => [...who].reduce((n, c) => addPoint(n, { won: c === "u", end: "unseen" }), m);
const [alex, nobody] = [{ us: "Alex", them: "Jo" }, namesIn({ player: "", against: "" })];

test("every ending as a sentence, with only what was tapped", () => {
  const say = (p: Point, names = alex) => pointWords(tidy(p), names);
  assert.deepEqual(
    [
      say({ by: "us", won: false, end: "double" }),
      say({ by: "them", won: true, end: "double" }),
      say({ by: "us", won: true, end: "serve" }),
      say({ by: "them", won: false, end: "serve" }),
      say({ by: "them", won: false, end: "serve", stroke: "backhand" }),
      say({ by: "us", won: true, end: "winner" }),
      say({ by: "us", won: true, end: "winner", stroke: "forehand" }),
      say({ by: "us", won: true, end: "winner", stroke: "net" }),
      say({ by: "us", won: false, end: "winner" }),
      say({ by: "us", won: false, end: "winner", why: "position" }),
      say({ by: "us", won: false, end: "winner", why: "short" }),
      say({ by: "us", won: false, end: "winner", why: "good" }),
      say({ by: "us", won: true, end: "miss" }),
      say({ by: "us", won: false, end: "miss" }),
      say({ by: "us", won: false, end: "miss", stroke: "backhand", where: "long" }),
      say({ by: "us", won: false, end: "miss", stroke: "net", where: "net" }),
      say({ by: "us", won: false, end: "miss", stroke: "forehand" }),
      say({ by: "us", won: true, end: "unseen" }),
    ],
    [
      "Alex double faulted.", "Jo double faulted.", "Alex's serve won it.", "Jo's serve won it.", "Alex missed a backhand return.",
      "Alex hit a winner.", "Alex hit a forehand winner.", "Alex hit a winner with a volley or smash.",
      "Jo hit a winner.", "Jo hit a winner. Alex was out of position.", "Jo hit a winner. Alex left it short.", "Jo hit a winner. Just a good shot.",
      "Jo missed.", "Alex missed.", "Alex missed a backhand, long.", "Alex missed a volley or smash, into the net.", "Alex missed a forehand.", "Alex won it. Nobody saw how.",
    ],
  );
  assert.equal(say({ by: "them", won: false, end: "serve" }, nobody), "The other player's serve won it.");
  assert.equal(say({ by: "us", won: false, end: "winner", why: "position" }, nobody), "The other player hit a winner. The player was out of position.");
});

test("the ways a point can end keep their place: won on the left, lost on the right, the same kind on each row", () => {
  const kinds = (by: Side) => endings(alex, by).map((row) => row.map((e) => (e ? `${e.who} ${e.did}` : "")));
  assert.deepEqual(kinds("us"), [["Alex's serve won it", ""], ["Alex hit a winner", "Jo hit a winner"], ["Jo missed", "Alex missed"]]);
  assert.deepEqual(kinds("them"), [["", "Alex missed the return"], ["Alex hit a winner", "Jo hit a winner"], ["Jo missed", "Alex missed"]]);
  for (const by of ["us", "them"] as const) for (const [won, lost] of endings(alex, by)) assert.deepEqual([won?.won ?? true, lost?.won ?? false], [true, false]);
  assert.deepEqual([question("serve", nobody, "them"), question("serve", alex, "us")], ["The other player serves", "Alex serves"]);
  assert.deepEqual(answers("return", alex).map((a) => a.says), ["Forehand", "Backhand", "It was an ace"]);
  assert.deepEqual(answers("why", alex).map((a) => a.says), ["Alex was out of position", "Alex left it short", "Just a good shot"]);
});

test("the score is called the server's first, and says whose when it's only numbers", () => {
  const at = (m: Match) => call(scoreOf(m), m.format, alex);
  assert.deepEqual(["", "u", "uut", "uutt", "uuuttt", "uuutttu", "uuutttt"].map((w) => at(run(start(), w))), ["0-0", "15-0", "30-15", "30-all", "Deuce", "Advantage Alex", "Advantage Jo"]);
  assert.equal(at(run(start({ games: 6 }, "them"), "uut")), "15-30");
  const breaker = run(start({ games: 4 }), "uuuutttt".repeat(4));
  assert.deepEqual([at(breaker), at(run(breaker, "utt")), at(run(breaker, "ut"))], ["0-0", "2-1 to Jo", "1-all"]);
  assert.equal(at(run(start({ games: 0 }), "uuuut")), "4-1 to Alex");
  assert.equal(scoreLine(run(start(), "uut")), "30-15, Alex serving.");
  assert.equal(scoreLine(run(start({ games: 6 }, "them"), "uuuuu")), "1-0. 15-0, Alex serving.");
  assert.equal(scoreLine(run(start({ games: 4 }), "t".repeat(32))), "0-4 0-4. Jo won the match.");
});

test("the side of the court the server should be on, which shows up a missed point", () => {
  const at = (m: Match) => standsAt(scoreOf(m), m.format);
  assert.deepEqual([at(start()), at(run(start(), "u")), at(run(start(), "ut"))], ["from the right", "from the left", "from the right"]);
  assert.equal(at(start({ games: 0 })), "");
});

test("a word about the score only when there is one", () => {
  const at = (who: string, f: Format = { games: 4 }) => news(run(start(f), who));
  assert.deepEqual([at(""), at("u"), at("uuuu"), at("uuuut"), at("ttt"), at("tttt")], ["", "", "Game to Alex", "", "Break point", "Game to Jo"]);
  assert.equal(at("uuuu".repeat(4)), "Set to Alex");
  assert.equal(at("uuuutttt".repeat(4)), "Game to Jo. Tie-break to 7");
  assert.equal(at("u".repeat(16) + "t".repeat(16), { games: 4, decider: true }), "Set to Jo. Tie-break to 10");
  assert.equal(at("u".repeat(32)), "Alex won the match");
  assert.equal(at("uuuu", { games: 0 }), "");
});

test("every point under its game, with who won it", () => {
  const m = run(addPoint(start(), { won: false, end: "miss", stroke: "backhand", where: "long", second: true }), "uuuutt");
  const told = gamesTold(m);
  assert.deepEqual(told.map((g) => [g.title, g.to, g.points.length]), [["Set 1, 0-0. Alex serving", "Alex", 5], ["Set 1, 1-0. Jo serving", undefined, 2]]);
  assert.deepEqual(told[0].points[0], { i: 0, call: "0-0", words: "Alex missed a backhand, long.", second: true });
  assert.deepEqual(told[1].points.map((p) => [p.i, p.call]), [[5, "0-0"], [6, "15-0"]]);
  assert.deepEqual(gamesTold(run(start({ games: 0 }), "utut")).map((g) => [g.title, g.to, g.points.length]), [["Points", undefined, 4]]);
  const breaker = gamesTold(run(start({ games: 4, decider: true }), "uuuutttt".repeat(4) + "u".repeat(7) + "t".repeat(16) + "uu"));
  assert.deepEqual(breaker.filter((g) => /ie-break/.test(g.title)).map((g) => [g.title, g.to]), [["Set 1, tie-break", "Alex"], ["Tie-break to 10", undefined]]);
  assert.equal(gamesTold(run(start({ games: 4 }), "u".repeat(33))).at(-1)!.title, "After the match");
  assert.deepEqual(gamesTold(start()), []);
});

test("the result, for a match won, lost, stopped and only points", () => {
  const won = run(start({ games: 4 }), "u".repeat(32)), lost = run(start({ games: 4 }), "t".repeat(32));
  assert.deepEqual([finalScore(won), finalWords(won), finalWords(lost)], ["4-0 4-0", "Alex won, in 32 points.", "Jo won, in 32 points."]);
  assert.deepEqual([finalScore({ ...run(start(), "uuuuu"), done: true }), finalWords({ ...run(start(), "uuuuu"), done: true }), finalWords(run(start(), "u"))], ["1-0", "Stopped there, after 5 points.", "So far, after 1 point."]);
  assert.equal(finalScore(run(start(), "ut")), "15-15");
  const points = run(start({ games: 0 }), "uuutt");
  assert.deepEqual([finalScore(points), finalWords(points)], ["3-2", "Alex won 3 of 5 points."]);
});

test("messages name who they can, and end with the link", () => {
  const url = "https://x.y/match/#match=abc.def";
  const m = start();
  assert.equal(askToTap(m, url), `Will you tap Alex's match against Jo in for me while you watch? It's up to three taps a point, and the page keeps the score. No app, no login. ${url}`);
  assert.match(askToTap(start({ games: 6 }, "us", "", ""), url), /^Will you tap the match in for me/);
  assert.equal(matchSent(run(start({ games: 4 }), "t".repeat(32)), url), `Alex v Jo, 22 Dec. Jo won 4-0 4-0. See where the points went: ${url}`);
  assert.equal(matchSent(run(start({ games: 0 }, "us", "李娜", ""), "uut"), url), `李娜's match, 22 Dec. 李娜 won 2 of 3 points. See where the points went: ${url}`);
  assert.equal(matchSent(run(start(), "u"), url), `Alex v Jo, 22 Dec. See where the points went: ${url}`);
  assert.match(matchSent({ ...run(start(), "uuuu"), done: true }, url), /\. Stopped at 1-0\. /);
  assert.deepEqual([matchName(m), matchName({ player: "", against: "Jo" }), matchName({ player: "", against: "" })], ["Alex v Jo", "The match against Jo", "The match"]);
  assert.equal(formatWords({ games: 4, noAd: true, decider: true }), "Short sets, to 4, sudden death at deuce, a tie-break to 10 for a third set");
  assert.equal(formatWords({ games: 0, noAd: true }), "Just points");
});

test("a match goes in by itself on the phone it was asked from, or beside its own player, and never beside another coach's", () => {
  const plan = { id: "p1", player: "Alex", coach: "Sam", counts: [] } as unknown as Plan;
  const sam: Store = { ...EMPTY_STORE, coach: "Sam Carter", was: ["Sam"], plans: [plan] };
  const m = start(), sent = { ...m, coach: "sam" };
  assert.deepEqual([isTheirs(sam, sent), isTheirs(sam, m), isTheirs(EMPTY_STORE, sent), isTheirs({ ...EMPTY_STORE, plans: [plan] }, sent)], [true, false, false, true]);
  assert.deepEqual([goesIn(sam, undefined, sent), goesIn(sam, undefined, m), goesIn(sam, undefined, { ...m, coach: "Priya" }), goesIn(EMPTY_STORE, undefined, sent), goesIn(EMPTY_STORE, m, sent)], [true, true, false, false, true]);
  assert.equal(goesIn({ ...sam, plans: [{ ...plan, sample: true }] }, undefined, m), false);
  assert.equal(goesIn(sam, undefined, { ...m, player: "Kit" }), false);
  assert.deepEqual([coaches(EMPTY_STORE), coaches(sam)], [false, true]);
});
