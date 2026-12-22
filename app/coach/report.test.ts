// What goes in a lesson report. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/report.test.ts
// Every player, count and swing here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Body } from "../swing/body";
import { LM, summarise, type MetricId, type SwingRead } from "../swing/measure";
import { DAY_MS, addCount, lessonOn, merge, parseRoute, putLesson, readPlan, type Count, type Kind, type Lesson, type Plan } from "./plan";
import { angleOf, basis, fileName, has, lessonFor, lined, measured, rows, starter, tidy, written, type Sources } from "./report";
import { SAMPLE_RESULT, samplePlans } from "./sample";
import { sampleLesson, sampleSwings } from "./sample-lesson";
import { VERDICT_WORDS } from "./words";

const T0 = 29_000_000 * 60_000;
const day = (n: number) => T0 + n * DAY_MS;
const count = (n: number, kind: Kind, hit: number, of = 40): Count => ({ at: day(n), kind, hit, of });
const plan = (over: Partial<Plan> = {}): Plan => ({
  id: "abcd1234", made: T0, coach: "Sam", player: "Zoë", hand: "right", aim: { on: "court", stroke: "forehand", shot: "straight-drive", size: "standard" },
  fix: null, cue: "Bend your front knee.", drill: "Ten slow feeds.", gap: 2, other: "", counts: [], ...over,
});
const lesson = (n: number, over: Partial<Lesson> = {}): Lesson => ({ at: day(n), note: "Good work.", next: "Ten slow feeds.", when: "", ...over });

/** A body check whose swings each had these numbers. */
function body(values: Partial<Record<MetricId, number[]>>): Body {
  const n = Math.max(...Object.values(values).map((v) => v!.length));
  const swings: SwingRead[] = Array.from({ length: n }, (_, i) => ({ t: i * 5000, forward: 1, values: Object.fromEntries(Object.entries(values).map(([id, v]) => [id, v![i]])), why: {} }));
  const points = Array.from({ length: 33 }, (_, i) => ({ x: 0.5, y: i === LM.lShoulder || i === LM.rShoulder ? 0.3 : 0.5, v: 1 }));
  return { made: T0, hand: "right", aspect: 1, fps: 60, byHand: false, swings, summary: summarise(swings), shown: { t: 0, points, forward: 1 } };
}
const around = (v: number) => [-3, -2, -1, 0, 0, 1, 2, 3].map((d) => v + d);
const src = (before: Body | null, after: Body | null): Sources => ({ swings: { before: before && { body: before, frame: null }, after: after && { body: after, frame: null } }, stills: { reply: null, before: null, after: null } });

test("only a change the body check calls real is shown as one", () => {
  const m = measured(src(body({ knee: around(30), lean: around(8) }), body({ knee: around(55), lean: around(9) })).swings)!;
  assert.equal(m.kind, "both");
  assert.deepEqual(rows(m).map((r) => [r.id, r.before, r.after, r.word]), [["knee", "30°", "55°", "more bent"]]);
  assert.match(basis(m, true), /^The middle of 8 swings before and 8 after\. Only called a change because .* It doesn't prove that's why the count moved\.$/);
  assert.doesNotMatch(basis(m, false), /count/, "with no count beside it there is nothing to disown");
});

test("when nothing moved by enough, nothing is called a change", () => {
  const m = measured(src(body({ knee: around(30) }), body({ knee: around(33) })).swings)!;
  assert.deepEqual(rows(m), []);
  assert.equal(basis(m, true), "The middle of 8 swings before and 8 after.");
});

test("one video is where they are starting from, not a change", () => {
  const m = measured(src(body({ knee: around(30) }), null).swings)!;
  assert.equal(m.kind, "one");
  assert.deepEqual(rows(m), []);
  assert.equal(measured(src(null, null).swings), null);
});

test("a part is only offered when there is something to show", () => {
  const none = has(plan(), src(null, null));
  assert.deepEqual(none, { swing: false, count: false, changed: false, drawing: false, practise: true });
  const all = has(plan({ counts: [count(0, "first", 14)] }), src(body({ knee: around(30) }), body({ knee: around(55) })));
  assert.deepEqual(all, { swing: true, count: true, changed: true, drawing: false, practise: true });
});

test("the note it starts for the coach says what was counted and nothing else", () => {
  assert.equal(starter(plan()), "");
  const first = plan({ counts: [count(0, "first", 14)] });
  assert.equal(starter(first), "Zoë, your first count was 14 of 40. That's the number to move.");
  const second = addCount(addCount(first, count(5, "practice", 9, 20)), count(14, "retest", 25));
  assert.equal(starter(second), "Zoë, you started at 14 of 40 on your forehand straight drive. This time you got 25. You sent me one practice count in between.");
  assert.equal(starter({ ...second, player: "" }).slice(0, 14), "You started at");
});

test("a day has one lesson, and the last thing written that day stands", () => {
  const one = putLesson(plan(), lesson(0));
  const reworded = putLesson(one, lesson(0, { at: day(0) + 60_000, note: "Better." }));
  assert.deepEqual(reworded.lessons?.map((l) => l.note), ["Better."]);
  assert.equal(putLesson(reworded, lesson(0, { note: "Old." })), reworded, "an older copy of the same day changes nothing");
  const two = putLesson(reworded, lesson(7));
  assert.equal(two.lessons?.length, 2);
  assert.equal(lessonOn(two, day(7))?.note, "Good work.");
  assert.equal(putLesson(plan(), lesson(0, { note: "", next: "", when: "" })).lessons, undefined, "one with nothing in it isn't kept");
});

test("two phones' lessons come together, and what is read back is checked", () => {
  const mine = putLesson(plan(), lesson(0));
  const theirs = putLesson(plan(), lesson(7, { note: "From the other phone." }));
  assert.deepEqual(merge(mine, theirs).lessons?.map((l) => l.note), ["Good work.", "From the other phone."]);
  const kept = { ...mine, lessons: [...mine.lessons!, { at: "yesterday", note: 4 }, null, { at: day(3), note: "x".repeat(9_000), next: 2 }] };
  const back = readPlan(JSON.parse(JSON.stringify(kept)))!;
  assert.equal(back.lessons?.length, 2);
  assert.equal(back.lessons?.[1].note.length, 420);
  assert.equal(back.lessons?.[1].next, "");
});

test("a new lesson starts from the drill, and isn't kept until something is written", () => {
  const l = lessonFor(plan(), day(0));
  assert.equal(l.next, "Ten slow feeds.");
  assert.equal(written(plan(), l), false);
  assert.equal(written(plan(), tidy({ ...l, note: "  " })), false);
  assert.equal(written(plan(), { ...l, when: "Tuesday" }), true);
});

test("the file is called something a player would open", () => {
  const at = Date.UTC(2026, 11, 22, 12);
  assert.equal(fileName(plan({ player: "Maya" }), at), "Maya - lesson 22 December 2026");
  assert.equal(fileName(plan({ player: "" }), at), "Lesson 22 December 2026");
  assert.equal(fileName(plan({ player: "A/B: C" }), at), "A B C - lesson 22 December 2026");
});

test("the report has an address of its own", () => {
  assert.deepEqual(parseRoute("#/p/abcd1234/report"), { to: "report", id: "abcd1234" });
});

test("the made-up player's report has a real change in it, and is made up only for them", () => {
  const maya = samplePlans(day(20)).find((p) => p.id === SAMPLE_RESULT)!;
  const swings = sampleSwings(maya);
  const m = measured(swings)!;
  assert.deepEqual(rows(m).map((r) => r.id), ["knee"]);
  assert.ok(lined(swings.before!.body) && angleOf("knee", lined(swings.after!.body)!, maya.hand));
  assert.ok(sampleLesson(maya, 0));
  const real = { ...maya, sample: undefined };
  assert.deepEqual(sampleSwings(real), { before: null, after: null });
  assert.equal(sampleLesson(real, 0), null);
});

test("nothing in it says the lesson moved the number", () => {
  const m = measured(src(body({ knee: around(30) }), body({ knee: around(55) })).swings)!;
  const said = [basis(m, true), ...Object.values(VERDICT_WORDS), starter(plan({ counts: [count(0, "first", 14), count(14, "retest", 25)] }))].join(" ");
  assert.doesNotMatch(said, /because of|thanks to|worked|caused|made you/i);
});
