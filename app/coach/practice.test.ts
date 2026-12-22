// The practice steps. Run from the repo root as plan.test.ts is. Every player and count here is made up.

import assert from "node:assert/strict";
import { test } from "node:test";
import { DAY_MS, addCount, decode, dropCount, encode, merge, nameless, needsYou, readPlan, refresh, stateOf, type Count, type Plan } from "./plan";
import { STEPS, asksCoach, practiceNow, reworded, setStep, type Step } from "./practice";
import { coachWhy, countMessage, countedAt, countedHow, nextUp, practiceLine, stepAim, stepWords, whyWords } from "./practice-words";

const T0 = 29_000_000 * 60_000;
const day = (n: number) => T0 + Math.round((n * DAY_MS) / 60_000) * 60_000;
const first = (hit: number): Count => ({ at: day(0), kind: "first", hit, of: 40 });
const did = (n: number, step: Step, hit: number, of = 20): Count => ({ at: day(n), kind: "practice", hit, of, step });
const plan = (counts: Count[], over: Partial<Plan> = {}): Plan => ({
  id: "abcd1234", made: T0, coach: "Sam", player: "Zoë", hand: "right", aim: { on: "court", stroke: "backhand", shot: "straight-drive", size: "standard" },
  fix: null, cue: "Racket up early.", drill: "", gap: 4, other: "", counts, practice: { at: T0, step: null }, ...over,
});
const at = (p: Plan) => { const n = practiceNow(p); return n && `${n.step} ${n.why}`; };

test("the first count picks where they start", () => {
  assert.equal(at(plan([first(14)])), "0 first-low");
  assert.equal(at(plan([first(15)])), "1 first-mid");
  assert.equal(at(plan([first(28)])), "2 first-high");
});

test("no steps without a cue, a first count or the coach's say", () => {
  assert.equal(at(plan([])), null);
  assert.equal(at(plan([first(20)], { cue: "" })), null);
  assert.equal(at(plan([first(20)], { practice: undefined })), null);
  assert.equal(at(plan([first(20)], { ended: true })), null);
});

test("it takes two different days to move, unless a count is lopsided", () => {
  assert.equal(at(plan([first(20), did(2, 1, 15)])), "1 first-mid");
  assert.equal(at(plan([first(20), did(2, 1, 15), did(2.05, 1, 15)])), "1 first-mid", "one good day");
  assert.equal(at(plan([first(20), did(2, 1, 15), did(4, 1, 13)])), "2 harder");
  assert.equal(at(plan([first(20), did(2, 1, 7), did(4, 1, 7)])), "0 easier");
  assert.equal(at(plan([first(20), did(2, 1, 18)])), "2 harder");
  assert.equal(at(plan([first(20), did(2, 1, 2)])), "0 easier");
  assert.equal(at(plan([first(20), did(2, 1, 9, 9), did(4, 1, 9, 9), did(6, 1, 9, 9), did(8, 1, 9, 9)])), "1 first-mid", "counts stopped early say nothing");
});

test("a move starts the next step from nothing, and counts from another step are left out", () => {
  const up = [first(20), did(2, 1, 15), did(4, 1, 15)];
  assert.equal(at(plan([...up, did(6, 2, 15)])), "2 harder");
  assert.equal(at(plan([...up, did(6, 1, 1), did(8, 1, 1)])), "2 harder", "an older link's counts");
  assert.equal(at(plan([...up, did(6, 2, 15), did(8, 2, 14)])), "3 harder");
});

test("it goes back to the coach when the counts can't decide", () => {
  assert.equal(at(plan([first(10), did(2, 0, 6), did(4, 0, 6)])), "0 ask-hard");
  assert.equal(at(plan([first(20), did(2, 1, 10), did(4, 1, 10), did(6, 1, 10)])), "1 first-mid");
  assert.equal(at(plan([first(20), did(2, 1, 10), did(4, 1, 10), did(6, 1, 10), did(8, 1, 10)])), "1 ask-steady");
  assert.equal(at(plan([first(20), did(2, 4, 19)], { practice: { at: T0, step: 4 } })), "4 ask-done");
  assert.equal(at(plan([first(20), did(1, 1, 19), did(2, 2, 1), did(3, 1, 19), did(4, 2, 1)])), "1 ask-swings");
  const p = plan([first(10), did(2, 0, 6), did(4, 0, 6)]);
  assert.ok(asksCoach(p));
  assert.equal(stateOf(p, day(5)), "look");
  assert.ok(needsYou("look"));
  assert.equal(stateOf(p, day(28)), "retest", "a re-test that is due comes first");
});

test("the coach overrules it", () => {
  const p = plan([first(10), did(2, 0, 6), did(4, 0, 6)]);
  const set = setStep(p, day(5), 3);
  assert.equal(at(set), "3 coach");
  assert.equal(stateOf(set, day(5)), "practising");
  assert.equal(at({ ...set, counts: [...set.counts, did(6, 3, 5), did(8, 3, 5)] }), "2 easier");
  const held = setStep(p, day(5), 0, { hold: true, own: "Only shadow swings first." });
  assert.equal(at({ ...held, counts: [...held.counts, did(6, 0, 20), did(8, 0, 20)] }), "0 held");
  assert.match(practiceLine(held)!, /Only shadow swings first\./);
});

test("a new cue starts the counting again on the same step", () => {
  const p = plan([first(20), did(2, 1, 10), did(4, 1, 10), did(6, 1, 10), did(8, 1, 10)]);
  assert.equal(at(reworded(p, { ...p, cue: "Turn." }, day(9))), "1 coach");
  assert.equal(at(reworded(p, { ...p, drill: "Two bounces." }, day(9))), "1 ask-steady");
});

test("links carry it, and older ones open as they did", () => {
  const p = setStep(plan([first(10), did(2, 0, 6)]), day(3), 2, { hold: true, own: "Half court." });
  assert.deepEqual(decode(encode(p)), p);
  assert.deepEqual(decode(encode(plan([first(10)]))), plan([first(10)]));
  assert.deepEqual(decode(encode({ ...p, team: { id: "team1234", name: "Firsts" } }))?.practice, p.practice);
  const old = plan([first(10)], { practice: undefined });
  assert.equal(decode(encode(old))?.practice, undefined);
  assert.deepEqual(nameless(p).practice, undefined);
  assert.deepEqual(readPlan({ ...p, practice: { at: day(1), step: 9, hold: true, own: 4 } })?.practice, { at: day(1), step: null });
  assert.equal(readPlan({ ...p, practice: "x" })?.practice, undefined);
  assert.equal(readPlan({ ...p, counts: [{ ...did(2, 1, 5), step: 7 }] })?.counts[0].step, undefined);
});

test("a count the coach takes out stops steering, and travels beside the step", () => {
  const p = plan([first(20), did(2, 1, 15), did(4, 1, 15)]);
  assert.equal(at(p), "2 harder");
  const less = dropCount(p, p.counts[2]);
  assert.equal(at(less), "1 first-mid");
  assert.deepEqual(decode(encode(less)), less);
});

test("an older link doesn't undo the coach's newer step, and a newer one brings it", () => {
  const was = plan([first(20)]);
  const now = setStep(was, day(3), 3);
  assert.equal(at(refresh(addCount(now, did(4, 3, 10)), was)), "3 coach");
  assert.equal(at(refresh(was, now)), "3 coach");
  assert.equal(at(merge(now, was)), "3 coach");
});

test("every step says what to do, for every sport and size", () => {
  const aims: Plan["aim"][] = [
    ...(["small", "standard", "big"] as const).map((size): Plan["aim"] => ({ on: "court", stroke: "forehand", shot: "drop", size })),
    { on: "words", shot: "7-iron", target: "Within 10 yards" }, { on: "words", shot: "first serve", target: "Wide half" }, { on: "words", shot: "backhand", target: "Past the line" },
  ];
  for (const aim of aims) {
    const names = ([0, 1, 2, 3, 4] as const).map((s) => stepWords({ aim }, s));
    assert.equal(new Set(names.map((n) => n.name)).size, 5);
    for (const n of names) assert.ok(n.how.length > 10 && !/undefined|NaN/.test(n.how));
    for (const s of [1, 2, 3] as const) assert.deepEqual(stepAim({ aim }, s), aim, "only the ends move the target");
  }
});

test("what is said never calls a step back failing, and says what changed", () => {
  const was = plan([first(20), did(2, 1, 6)]);
  const is = addCount(was, did(4, 1, 6));
  assert.match(nextUp(was, is)!, /^Next time: a bigger box\. You got 12 of 40/);
  assert.equal(nextUp(plan([first(20)]), was), null);
  for (const p of [is, plan([first(10), did(2, 0, 6), did(4, 0, 6)])]) {
    const now = practiceNow(p)!;
    assert.doesNotMatch(whyWords(p, now) + coachWhy(p, now), /fail|worse|poor|bad/i);
  }
});

// The odds quoted in README.md. A made-up player whose true share never changes, counting 20 twice a week for 2 weeks,
// with good and bad days (a normal shift on the log-odds scale, 0.4 is about 10 points at 50%).
test("luck alone rarely moves a player who is where they should be", () => {
  let seed = 7;
  const random = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
  const normal = () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
  const moved = (share: number, spread: number) => {
    const N = 4000, got = { up: 0, down: 0 };
    for (let i = 0; i < N; i++) {
      let p = plan([first(20)]);
      for (const d of [2, 5, 9, 12]) {
        const odds = Math.log(share / (1 - share)) + spread * normal();
        const today = 1 / (1 + Math.exp(-odds));
        let hit = 0;
        for (let b = 0; b < 20; b++) if (random() < today) hit++;
        p = { ...p, counts: [...p.counts, did(d, 1, hit)] };
        const w = practiceNow(p)!;
        if (w.step !== 1) { got[w.step > 1 ? "up" : "down"]++; break; }
      }
    }
    return { up: got.up / N, down: got.down / N };
  };
  const table = [0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9].map((s) => [s, moved(s, 0), moved(s, 0.4)] as const);
  if (process.env.SHOW) for (const [s, a, b] of table) console.log(s, a, b);
  const mid = table[2];
  assert.ok(mid[1].up + mid[1].down < 0.15 && mid[2].up + mid[2].down < 0.3);
  assert.ok(table[0][2].down > 0.95 && table[6][2].up > 0.95);
});

test("a count off the coach's target never goes out without its step", () => {
  const words = (shot: string): Plan["aim"] => ({ on: "words", shot, target: "Past the line" });
  const court = (size: "standard" | "big" | "small"): Plan["aim"] => ({ on: "court", stroke: "backhand", shot: "straight-drive", size });
  for (const aim of [court("standard"), court("big"), court("small"), words("7-iron"), words("Second serve"), words("Forehand cross-court")]) {
    const p = plan([first(14)], { aim });
    const asSetText = countMessage(p, did(2, 1, 19), "u");
    const said = new Set<string>();
    for (const step of STEPS) {
      // As the coach gets it: after a trip through the link.
      const sent = decode(encode(addCount(p, did(2, step, 19)))) as Plan;
      const c = sent.counts.at(-1)!;
      const [text, page] = [countMessage(sent, c, "u"), countedAt(sent, c)];
      if (step === 1) {
        assert.equal(countedHow(sent, c), null);
        assert.equal(text, asSetText);
        continue;
      }
      const how = countedHow(sent, c);
      assert.ok(how, `${step} says how it was counted`);
      assert.ok(text.includes(`19 of 20 in ${how},`), text);
      assert.ok(page.includes(how) && page.includes(stepWords(sent, step).how), page);
      said.add(text);
    }
    assert.equal(said.size, 4, "each step reads differently");
  }
  const p = plan([first(14)]);
  assert.equal(countMessage(p, did(2, 0, 19), "u"), "Zo\u00eb: 19 of 20 in on a bigger box, backhand straight drive. u");
  assert.equal(countMessage(p, did(2, 3, 9), "u"), "Zo\u00eb: 9 of 20 in with another shot in between, backhand straight drive. u");
  assert.equal(countMessage(p, first(14), "u").includes(" in, backhand straight drive."), true);
});
