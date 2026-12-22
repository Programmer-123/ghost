// A coach's results, added up. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/record.test.ts
// Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { DAY_MS, parseRoute, type Kind, type Plan } from "./plan";
import { clearWords, headline, months, range, totalOf, whoWords } from "./record";
import { samplePlans } from "./sample";

const T0 = Date.UTC(2026, 10, 20, 10);
let made = 0;
const plan = (counts: [day: number, kind: Kind, hit: number][], over: Partial<Plan> = {}): Plan => ({
  id: `made${String(++made).padStart(4, "0")}`, made: T0, coach: "Sam", player: "Zoë", hand: "right", aim: { on: "words", shot: "serve", target: "Deep half" }, fix: null, cue: "Reach up.", drill: "", gap: 2, other: "",
  counts: counts.map(([day, kind, hit]) => ({ at: T0 + day * DAY_MS, kind, hit, of: kind === "practice" ? 20 : 40 })), ...over,
});
const now = T0 + 20 * DAY_MS;

test("everyone re-tested is in the total, up or down, and the rest are owned up to", () => {
  const total = totalOf([
    plan([[0, "first", 10], [14, "retest", 24]]), // clearly up
    plan([[0, "first", 18], [15, "retest", 20]]), // up, by what luck gives
    plan([[1, "first", 20], [16, "retest", 20]]), // level
    plan([[1, "first", 22], [16, "retest", 16]]), // down
    plan([[0, "first", 12], [5, "practice", 9]]), // due on day 14 and never came back
    plan([[2, "first", 12]], { ended: true }), // moved on without one
    plan([[15, "first", 12]]), // not due yet, so nothing is missing
    plan([]), // never started
    plan([[0, "first", 5], [14, "retest", 40]], { sample: true }), // made up, beside real players
  ], now);
  assert.equal(total.mock, false);
  assert.deepEqual([total.rows.length, total.up, total.clear, total.missing], [4, 2, 1, 2]);
  assert.deepEqual([total.before, total.after], [44, 50], "70 of 160, then 80 of 160");
  assert.equal(headline(total), "2 of 4 hit the target more often.");
  assert.equal(clearWords(total), "1 rose by more than luck usually gives.");
  assert.equal(whoWords(total), "Every full re-test is counted, up or down: 4 in all. 2 more weren't re-tested in full.");
  assert.equal(months(total), "Nov to Dec 2026");
});

test("a team that changes shot before a re-test is due leaves nobody out, and after it does", () => {
  const team = { id: "team0001", name: "Imperial squash" };
  const old = { ...plan([[0, "first", 14]]), id: "old00001", made: T0, player: "Zoë", team, ended: true };
  const next = (days: number) => ({ ...old, id: "new00001", made: T0 + days * DAY_MS, ended: undefined, counts: [], aim: { on: "words" as const, shot: "drop", target: "In the front box" } });
  assert.equal(totalOf([old, next(5)], now).missing, 0);
  assert.equal(totalOf([old, next(15)], now).missing, 1); // it was due on day 14
  assert.equal(totalOf([old, { ...next(5), player: "Sam" }], now).missing, 1);
  assert.equal(totalOf([old, { ...next(5), aim: old.aim }], now).missing, 1); // the next fix on the same shot
});

test("the newest re-test counts, as on the player's own result, and the shot that isn't coached never does", () => {
  const p = plan([[0, "first", 10], [14, "retest", 24], [28, "retest", 14]]);
  p.counts.push({ at: T0 + 14 * DAY_MS, kind: "retest", hit: 40, of: 40, other: true });
  const { rows, after } = totalOf([p], now);
  assert.deepEqual([rows[0].after.hit, after], [14, 35]);
});

test("a re-test stopped after a few balls isn't a result", () => {
  const p = plan([[0, "first", 14], [14, "retest", 4]]);
  p.counts[1].of = 4;
  const total = totalOf([p], now);
  assert.deepEqual([total.rows.length, total.up, total.clear, total.missing], [0, 0, 0, 1]);
});

test("one or two re-tests don't make a headline", () => {
  const one = plan([[0, "first", 10], [14, "retest", 24]]);
  assert.equal(headline(totalOf([], now)), "No re-tests yet.");
  assert.equal(headline(totalOf([one], now)), "1 re-test in.");
  assert.equal(headline(totalOf([one, { ...one, id: "again002" }], now)), "2 re-tests in.");
  const three = [one, one, one];
  assert.equal(headline(totalOf(three, now)), "All 3 hit the target more often.");
  assert.equal(headline(totalOf(three.map(() => plan([[0, "first", 20], [14, "retest", 20]])), now)), "None of 3 hit the target more often.");
});

test("made-up players give a made-up total that says so, and an empty list gives none", () => {
  const total = totalOf(samplePlans(now), now);
  assert.equal(total.mock, true);
  assert.ok(total.rows.length >= 3 && total.rows.every((r) => r.plan.sample) && total.up < total.rows.length);
  assert.deepEqual(totalOf([], now).rows, []);
  assert.equal(totalOf([], now).mock, false);
});

test("the chart holds every count and never makes a small change look steep", () => {
  const of = (...pairs: [number, number][]) => range(totalOf(pairs.map(([a, b]) => plan([[0, "first", a], [14, "retest", b]])), now));
  assert.deepEqual(of([20, 21]), [40, 80]);
  assert.deepEqual(of([0, 40]), [0, 100]);
  assert.deepEqual(of([0, 1]), [0, 40]);
  assert.deepEqual(of([39, 40]), [60, 100]);
  assert.deepEqual(parseRoute("#/record"), { to: "record" });
});
