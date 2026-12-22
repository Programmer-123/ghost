import assert from "node:assert/strict";
import test from "node:test";
import { MATCHES_KEY, MOST_POINTS, addPoint, called, decodeMatch, detail, dropMatch, encodeMatch, newMatch, other, parseMatches, play, putMatch, readMatch, scoreOf, setsLine, swapServer, tidy, undo, type Format, type Match, type Point, type Side } from "./match";

const NOW = 1_797_970_000_000;
const start = (format: Format = { games: 6 }, first: Side = "us") => newMatch({ player: "Alex", against: "Jo", first, format }, NOW);
/** Points won by the letter's side: "u" the player, "t" the other one. */
const run = (m: Match, who: string) => [...who].reduce((n, c) => addPoint(n, { won: c === "u", end: "unseen" }), m);
/** Whole games, four points each, whoever is serving. */
const games = (m: Match, who: string) => [...who].reduce((n, c) => run(n, c.repeat(4)), m);

test("a game is called as it's played, with deuce and advantage", () => {
  const m = start();
  const at = (who: string) => called(scoreOf(run(m, who)), m.format).join("-");
  assert.deepEqual(["", "u", "ut", "uut", "uuu", "uuut"].map(at), ["0-0", "15-0", "15-15", "30-15", "40-0", "40-15"]);
  assert.deepEqual(["uuuttt", "uuutttu", "uuuttttu", "uuutttttt".slice(0, 7)].map(at), ["40-40", "Ad-40", "40-40", "40-Ad"]);
  assert.deepEqual(scoreOf(run(m, "uuutttuu")).games, [1, 0]);
  const short = start({ games: 6, noAd: true });
  assert.deepEqual(scoreOf(run(short, "uuutttt")).games, [0, 1], "at deuce the next point wins it");
});

test("the server changes each game, and the side of the court each point", () => {
  let m = start();
  const seen: string[] = [];
  for (let i = 0; i < 9; i += 1) {
    const s = scoreOf(m);
    seen.push(`${s.server}/${s.court}`);
    m = run(m, "u");
  }
  assert.deepEqual(seen, ["us/deuce", "us/ad", "us/deuce", "us/ad", "them/deuce", "them/ad", "them/deuce", "them/ad", "us/deuce"]);
});

test("a tie-break at six all: one serve, then two each, and the other one opens the next set", () => {
  const six = games(start(), "utututututut");
  assert.deepEqual([scoreOf(six).games, scoreOf(six).breaker, scoreOf(six).server], [[6, 6], 7, "us"]);
  let m = six;
  const served: Side[] = [];
  for (let i = 0; i < 6; i += 1) {
    served.push(scoreOf(m).server);
    m = run(m, i % 2 ? "t" : "u");
  }
  assert.deepEqual(served, ["us", "them", "them", "us", "us", "them"]);
  assert.deepEqual(called(scoreOf(m), m.format), ["3", "3"]);
  m = run(m, "uuuu");
  assert.deepEqual([scoreOf(m).sets, scoreOf(m).games, scoreOf(m).breaker, scoreOf(m).server], [[[7, 6]], [0, 0], 0, "them"]);
  assert.equal(setsLine(m), "7-6");
  assert.equal(scoreOf(run(six, "uuuuuuttttttt".slice(0, 12))).breaker, 7, "six all in the tie-break is not over");
});

test("two sets win it, and a tie-break to 10 can stand in for the third", () => {
  const straight = games(start(), "uuuuuuuuuuuu");
  assert.deepEqual([scoreOf(straight).over, setsLine(straight)], ["us", "6-0 6-0"]);
  const split = games(start({ games: 4, decider: true }), "uuuutttt");
  assert.deepEqual([scoreOf(split).breaker, scoreOf(split).over], [10, null]);
  const won = run(split, "tttttttttt");
  assert.deepEqual([scoreOf(won).over, setsLine(won)], ["them", "4-0 0-4 0-10"]);
  const third = games(start({ games: 4 }), "uuuutttt");
  assert.equal(scoreOf(third).breaker, 0);
  const after = run(won, "u");
  assert.deepEqual([after.points.length, scoreOf(after).over, setsLine(after)], [8 * 4 + 10 + 1, "them", "4-0 0-4 0-10"], "a point tapped after the end is kept and changes no score");
});

test("just points has no games, and the server stays until it's changed", () => {
  const m = run(start({ games: 0 }), "uuuuuut");
  assert.deepEqual([called(scoreOf(m), m.format), scoreOf(m).server, setsLine(m), scoreOf(m).breakPoint], [["6", "1"], "us", "", false]);
  assert.equal(scoreOf(run(swapServer(m), "u")).server, "them");
});

test("break points", () => {
  const at = (who: string) => scoreOf(run(start(), who)).breakPoint;
  assert.deepEqual(["", "ttt", "tttuuu", "tttuuut", "uuu"].map(at), [false, true, false, true, false]);
});

test("the wrong server is put right from here on, and what was tapped before stays", () => {
  const m = swapServer(start());
  assert.equal(scoreOf(m).server, "them");
  const mid = swapServer(run(start(), "ut"));
  assert.equal(scoreOf(mid).server, "them");
  const on = run(mid, "uuu");
  assert.deepEqual([on.points.map((p) => p.by), scoreOf(on).games, scoreOf(on).server, on.turn], [["us", "us", "them", "them", "them"], [1, 0], "us", undefined]);
  assert.equal(scoreOf(swapServer(swapServer(mid))).server, "them");
});

test("undo takes back the last point, across a game and out of a finished match", () => {
  const m = run(start(), "uuuu");
  assert.deepEqual([scoreOf(m).games, scoreOf(undo(m)).points], [[1, 0], [3, 0]]);
  const done: Match = { ...games(start(), "uuuuuuuuuuuu"), done: true };
  assert.deepEqual([undo(done).done, scoreOf(undo(done)).over], [undefined, null]);
  assert.deepEqual(undo(start()).points, []);
});

test("a point keeps only what its ending can have, and a double fault loses it for the server", () => {
  const all = { stroke: "backhand", where: "long", why: "short", secs: 90.4 } as const;
  assert.deepEqual(tidy({ by: "us", won: true, end: "double", ...all }), { by: "us", won: false, end: "double", second: true });
  assert.deepEqual(tidy({ by: "them", won: false, end: "double" }).won, true);
  assert.deepEqual(tidy({ by: "them", won: true, end: "serve", ...all }), { by: "them", won: false, end: "serve", stroke: "backhand", secs: 31 });
  assert.deepEqual(tidy({ by: "us", won: false, end: "serve", ...all }), { by: "us", won: true, end: "serve", secs: 31 });
  assert.deepEqual(tidy({ by: "us", won: false, end: "miss", ...all }), { by: "us", won: false, end: "miss", stroke: "backhand", where: "long", secs: 31 });
  assert.deepEqual(tidy({ by: "us", won: true, end: "miss", ...all }), { by: "us", won: true, end: "miss", secs: 31 });
  assert.deepEqual(tidy({ by: "us", won: false, end: "winner", ...all }), { by: "us", won: false, end: "winner", why: "short", secs: 31 });
  assert.deepEqual(tidy({ by: "us", won: true, end: "winner", ...all }), { by: "us", won: true, end: "winner", stroke: "backhand", secs: 31 });
  const m = detail(addPoint(start(), { won: false, end: "miss" }), { stroke: "forehand", where: "net" });
  assert.deepEqual(m.points, [{ by: "us", won: false, end: "miss", stroke: "forehand", where: "net" }]);
});

test("a match goes in a link and comes back the same, and 200 points stay short", () => {
  const ways: Omit<Point, "by">[] = [
    { won: false, end: "miss", stroke: "backhand", where: "net", secs: 7 }, { won: true, end: "winner", stroke: "net", second: true, secs: 31 }, { won: false, end: "winner", why: "position" },
    { won: false, end: "double" }, { won: false, end: "serve", stroke: "forehand" }, { won: true, end: "unseen" }, { won: true, end: "miss", secs: 1 },
  ];
  let m: Match = { ...start({ games: 4, noAd: true, decider: true }, "them"), player: "Zoë-Marie", against: "李娜", coach: "Coach Sam" };
  for (let i = 0; i < 200; i += 1) m = addPoint(m, ways[i % ways.length]);
  m = { ...m, done: true };
  const code = encodeMatch(m);
  assert.deepEqual(decodeMatch(code), m);
  assert.ok(code.length < 800, `${code.length}`);
  assert.match(code, /^[\w-]+\.[\w-]*$/);
  assert.deepEqual(play(decodeMatch(code)!).score, play(m).score);
});

test("a broken link or an odd file is never a broken page", () => {
  for (const bad of ["", ".", "abc", `${encodeMatch(start())}!`, "eyJ9.AAA"]) assert.doesNotThrow(() => decodeMatch(bad));
  assert.equal(decodeMatch("abc.AAA"), null);
  assert.equal(readMatch({ ...start(), id: "<b>" }), null);
  assert.equal(readMatch({ ...start(), format: { games: 9 } }), null);
  const odd = readMatch({ ...start(), player: "A\u202eB", points: [null, 7, { by: "us" }, { by: "us", end: "miss", stroke: "spoon", secs: Infinity }, ...Array.from({ length: MOST_POINTS + 9 }, () => ({ by: "them", end: "unseen", won: true }))] });
  assert.deepEqual([odd!.player, odd!.points[0], odd!.points.length <= MOST_POINTS], ["A B", { by: "us", won: false, end: "miss" }, true]);
  for (const raw of [null, "", "{}", "[]", "null", '{"list":7,"gone":[1]}']) assert.deepEqual(parseMatches(raw), { list: [] });
});

test("kept newest first, once each; a shorter copy from a link never replaces a longer one, and one taken off is remembered", () => {
  const [a, b] = [{ ...start(), id: "aaaa1111" }, { ...start(), id: "bbbb2222", at: start().at + 60_000 }];
  let all = putMatch(putMatch({ list: [] }, a), b);
  assert.deepEqual(all.list.map((m) => m.id), ["bbbb2222", "aaaa1111"]);
  all = putMatch(all, run(a, "uut"));
  assert.equal(putMatch(all, run(a, "u"), true).list[1].points.length, 3);
  assert.equal(putMatch(all, run(a, "uutt"), true).list[1].points.length, 4);
  all = dropMatch(all, a.id);
  assert.deepEqual([all.list.length, all.gone, parseMatches(JSON.stringify(all))], [1, [a.id], all]);
  assert.equal(putMatch(all, a).gone, undefined);
  assert.ok(MATCHES_KEY.startsWith("ghost."));
  assert.equal(other(other("us")), "us");
});
