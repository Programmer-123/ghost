import assert from "node:assert/strict";
import { test } from "node:test";
import { play, type Format, type Pair, type Point } from "../game/match";
import { ask, doubt, fit, likely, told, type Outcome, type Seen } from "./fit";

const SETS: Format = { games: 6 };

/** A made-up match the camera saw: who won each point, played out by the rules, with the ends changing or not. */
function made(wins: readonly boolean[], format: Format, { ends = true, near = true, sure = 0.8, wrong = [] as number[], faults = [] as number[] } = {}) {
  let by: "us" | "them" = "us", sets = 0, games = 0;
  const points: Point[] = [], seen: Seen[] = [], truth: Outcome[] = [], at: boolean[] = [];
  let here = near;
  wins.forEach((won, i) => {
    const s = play({ first: "us", format, points }).score;
    by = s.server;
    // They change after every odd game of a set, and between sets when the set had an odd number of games.
    const now = s.games[0] + s.games[1], fresh = s.sets.length > sets, played = fresh ? s.sets[sets][0] + s.sets[sets][1] : now;
    if (ends && (fresh || now !== games) && played % 2 === 1) here = !here;
    [sets, games] = [s.sets.length, now];
    const deuce = (s.points[0] + s.points[1]) % 2 === 0, nearServes = (by === "us") === here;
    const base = { real: 0.97, by: nearServes ? 0.97 : 0.03, deuce: deuce ? 0.9 : 0.1 };
    if (faults.includes(i)) { seen.push({ ...base, fault: 0.9, near: nearServes ? 0.8 : 0.2 }); truth.push("fault"); at.push(here); }
    const nearWon = (won !== wrong.includes(i)) === here;
    seen.push({ ...base, fault: 0.03, near: nearWon ? sure : 1 - sure });
    truth.push(won ? "won" : "lost");
    at.push(here);
    points.push({ by, won, end: "unseen" });
  });
  const { score } = play({ first: "us", format, points });
  return { seen, truth, at, final: [...score.sets, ...(score.over ? [] : [score.games])] as Pair[] };
}
const game = (us: boolean) => [us, us, !us, us, us];
/** Two sets, 6-1 6-4. */
const straight = [true, true, false, true, true, true, true, true, true, false, true, false, true, true, false, false, true].flatMap(game);

test("a match seen well comes out as it was played", () => {
  const m = made(straight, SETS);
  assert.deepEqual(m.final, [[6, 1], [6, 4]]);
  const f = fit(m.seen, m.final, SETS, true)!;
  assert.deepEqual(f.map(likely), m.truth);
  assert.deepEqual(f.map((x) => x.near > 0.5), m.at);
});

test("the final score puts right a few points the camera got wrong", () => {
  const wrong = [4, 23, 42, 61, 79], m = made(straight, SETS, { wrong });
  const right = fit(m.seen, m.final, SETS, true)!.filter((x, i) => likely(x) === m.truth[i]).length;
  assert.ok(right > straight.length - wrong.length, `${right} of ${straight.length}`);
});

test("a missed first serve is not taken for a point", () => {
  const m = made(straight, SETS, { faults: [0, 7, 30, 55] });
  const f = fit(m.seen, m.final, SETS, true)!;
  assert.deepEqual(f.map(likely), m.truth);
  assert.ok(f[1].second > 0.5 && f[0].second < 0.5);
});

test("players who never change ends are followed too", () => {
  const m = made(straight, SETS, { ends: false });
  assert.ok(m.at.every(Boolean));
  assert.deepEqual(fit(m.seen, m.final, SETS, true)!.map(likely), m.truth);
});

test("a point that never made it onto the video leaves the rest right", () => {
  const m = made(straight, SETS), gone = 33;
  const seen = m.seen.filter((_, i) => i !== gone), truth = m.truth.filter((_, i) => i !== gone);
  const f = fit(seen, m.final, SETS, true)!;
  assert.ok(f.filter((x, i) => likely(x) === truth[i]).length >= truth.length - 1);
});

test("somebody hitting a ball back between points is left out", () => {
  const m = made(straight, SETS), stray: Seen = { real: 0.1, fault: 0.1, near: 0.6, by: 0.5, deuce: 0.5 };
  const seen = [...m.seen.slice(0, 20), stray, ...m.seen.slice(20)];
  assert.equal(likely(fit(seen, m.final, SETS, true)![20]), "none");
});

test("one answer from the coach settles that rally, and the most doubtful is asked about first", () => {
  const m = made(straight, SETS, { sure: 0.6, wrong: [12] });
  m.seen[12] = { ...m.seen[12], near: 0.5 };
  const f = fit(m.seen, m.final, SETS, true)!, q = ask(f);
  assert.ok(q >= 0 && f.every((x) => doubt(x) <= doubt(f[q])));
  const after = fit(m.seen.map((s, i) => (i === q ? told(s, (m.truth[q] === "won") === m.at[q] ? "near" : "far") : s)), m.final, SETS, true)!;
  assert.equal(likely(after[q]), m.truth[q]);
  assert.ok(doubt(after[q]) < 0.01);
});

test("nothing is asked once every rally is sure enough", () => {
  assert.equal(ask([{ won: 0.99, lost: 0.01, fault: 0, none: 0 }]), -1);
});

test("a score no match can end on is turned down", () => {
  const m = made(straight, SETS);
  assert.equal(fit(m.seen, [[6, 9]], SETS, true), null);
  assert.equal(fit(m.seen, [], SETS, true), null);
  assert.equal(fit(m.seen, m.final, { games: 0 }, true), null);
});

test("a video that stops part way through a game is fitted to the games so far", () => {
  const wins = [...straight.slice(0, 25), true, false], m = made(wins, SETS);
  assert.deepEqual(m.final, [[4, 1]]);
  assert.deepEqual(fit(m.seen, m.final, SETS, true)!.map(likely), m.truth);
});
