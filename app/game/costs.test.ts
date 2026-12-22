import assert from "node:assert/strict";
import test from "node:test";
import { EMPTY_STORE, type Plan } from "../coach/plan";
import { breakPoints, evens, firstServes, gameOf, lead, mostly, partFor, planFor, since, spend, splits } from "./costs";
import { addPoint, newMatch, type Match, type Point } from "./match";

const NOW = 1_797_970_000_000, DAY = 86_400_000;
type Tap = Omit<Point, "by">;
const missed = (stroke: Point["stroke"], where?: Point["where"]): Tap => ({ won: false, end: "miss", stroke, where });
const WON: Tap = { won: true, end: "miss" };
const match = (taps: readonly Tap[], at = NOW, games: 6 | 0 = 0): Match => taps.reduce(addPoint, newMatch({ player: "Alex", against: "", first: "us", format: { games } }, at));
const times = <T,>(n: number, t: T): T[] => Array.from({ length: n }, () => t);

test("every lost point goes on one part, or is said to go on none", () => {
  const m = match([{ won: false, end: "double" }, missed("backhand", "net"), missed("backhand", "long"), missed("forehand"), missed("net"), missed(undefined), { won: false, end: "winner", why: "position" }, { won: false, end: "winner", why: "short" }, { won: false, end: "winner", why: "good" }, { won: false, end: "winner" }, { won: false, end: "unseen" }, WON, { won: true, end: "serve" }]);
  const s = spend([m]);
  assert.deepEqual([s.matches, s.played, s.won, s.lost, s.good, s.untold], [1, 13, 2, 11, 1, 3]);
  assert.deepEqual(s.parts.map((c) => [c.part, c.lost]), [["backhand", 2], ["serve", 1], ["forehand", 1], ["net", 1], ["movement", 1], ["depth", 1]]);
  assert.equal(s.parts.reduce((n, c) => n + c.lost, 0) + s.good + s.untold, s.lost);
  assert.deepEqual(s.parts[0].where, { net: 1, long: 1, wide: 0 });
  assert.deepEqual([spend([]).parts, spend([match([])]).matches, lead(spend([]))], [[], 0, null]);
});

test("a lost return is a forehand, a backhand or an ace", () => {
  const them = { ...newMatch({ player: "Alex", against: "", first: "them", format: { games: 0 } }, NOW) };
  const m = [{ won: false, end: "serve", stroke: "backhand" }, { won: false, end: "serve", stroke: "backhand" }, { won: false, end: "serve" }].reduce((n, t) => addPoint(n, t as Tap), them as Match);
  assert.deepEqual(spend([m]).parts.map((c) => [c.part, c.lost, c.sides]), [["return", 3, { forehand: 0, backhand: 2, ace: 1 }]]);
});

test("the part that costs most is only called clear when it beats the next by more than luck", () => {
  const with_ = (bh: number, fh: number, rest = 0) => lead(spend([match([...times(bh, missed("backhand")), ...times(fh, missed("forehand")), ...times(rest, { won: false, end: "double" } as Tap)])]))!;
  assert.deepEqual([with_(8, 2).is, with_(8, 4, 1).is, with_(16, 5).is, with_(14, 7).is, with_(9, 9).is], ["early", "close", "clear", "close", "level"]);
  assert.equal(with_(12, 0).is, "clear");
  assert.ok(Math.abs(evens(16, 5) - 0.0266) < 0.0005 && evens(3, 3) === 1 && Math.abs(evens(6, 0) - 0.03125) < 1e-9);
});

test("called clear by luck: with parts that cost the same, under 1 match in 20", () => {
  let seed = 7;
  const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
  let wrong = 0;
  for (let i = 0; i < 2000; i += 1) {
    const strokes = ["forehand", "backhand"] as const; // two equal parts is the worst case: with more, a clear winner is rarer
    if (lead(spend([match(times(40, 0).map(() => missed(strokes[Math.floor(rand() * 2)])))]))!.is === "clear") wrong += 1;
  }
  assert.ok(wrong / 2000 < 0.05, `${wrong}`);
});

test("where most of the misses went, when most of them did", () => {
  const c = (net: number, long: number, wide: number) => mostly({ part: "backhand", lost: 20, where: { net, long, wide }, sides: { forehand: 0, backhand: 0, ace: 0 } });
  assert.deepEqual([c(9, 3, 2), c(3, 0, 0), c(4, 4, 3), c(0, 5, 5)], [{ where: "net", n: 9, of: 14 }, null, null, { where: "long", n: 5, of: 10 }]);
});

test("short points against long ones, and what luck alone gives isn't called", () => {
  const taps = [...times(24, { ...WON, secs: 3 }), ...times(6, { ...missed("forehand"), secs: 3 }), ...times(8, { ...WON, secs: 12 }), ...times(22, { ...missed("backhand"), secs: 12 })];
  const length = splits([match(taps)]).find((s) => s.id === "length")!;
  assert.deepEqual([length.a, length.b, length.real], [{ won: 24, of: 30 }, { won: 8, of: 30 }, true]);
  assert.equal(splits([match(taps.slice(20, 40))]).find((s) => s.id === "length")?.real ?? false, false);
  assert.deepEqual(splits([match([WON, WON])]), []);
});

test("serves and break points", () => {
  const m = match([{ won: true, end: "serve" }, { won: false, end: "double" }, { ...WON, second: true }, { won: false, end: "unseen" }], NOW, 6);
  assert.deepEqual(firstServes([m]), { in: 1, of: 3 });
  const faced = match([...times(3, missed("forehand")), WON, WON, missed("forehand"), ...times(3, WON), missed("forehand"), missed("net")], NOW, 6);
  assert.deepEqual(breakPoints([faced]), { won: 0, had: 2, saved: 2, faced: 3 });
});

test("a part costs less since a day only when it's past luck, and a set each side is the least it takes", () => {
  const set = (bh: number, of: number, at: number) => match([...times(bh, missed("backhand")), ...times(of - bh, WON)], at);
  const day = NOW - 14 * DAY;
  const is = (a: number, b: number) => since([set(a, 100, day - DAY), set(b, 100, NOW)], "backhand", day).is;
  assert.deepEqual([is(18, 5), is(18, 12), is(5, 18)], ["less", "level", "more"]);
  assert.deepEqual(since([set(18, 100, day - DAY)], "backhand", day), { before: { won: 18, of: 100 }, after: { won: 0, of: 0 }, is: "early" });
});

test("a plan's shot says which part it's for", () => {
  const of = (shot: string) => partFor({ aim: { on: "words", shot, target: "" } });
  assert.deepEqual(["first serve", "Second serve return", "backhand cross-court", "BH volley", "Forehand", "wide serve", "7-iron", "smash", "inside-out FH"].map(of), ["serve", "return", "backhand", "net", "forehand", "serve", null, "net", "forehand"]);
  const plan = (id: string, shot: string, made: number, ended?: true) => ({ id, player: "alex ", made, aim: { on: "words", shot, target: "" }, ...(ended ? { ended } : {}) }) as unknown as Plan;
  const g = gameOf("Alex", [match([WON]), match([])], { ...EMPTY_STORE, plans: [plan("a", "backhand", 1), plan("b", "backhand slice", 3, true), { ...plan("c", "serve", 4), player: "Jo" }] });
  assert.deepEqual([g.matches.length, g.plans.map((p) => p.id), planFor(g, "backhand")?.id, planFor(g, "serve")], [1, ["b", "a"], "a", undefined]);
});
