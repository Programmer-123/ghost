// What goes in a lesson report. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/report.test.ts
// Every player, count and swing here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Body } from "../swing/body";
import { show } from "../swing/compare";
import { LM, summarise, type MetricId, type SwingRead } from "../swing/measure";
import { DAY_MS, lessonOn, merge, parseRoute, putLesson, readPlan, type Count, type Kind, type Lesson, type Plan } from "./plan";
import { aimFor, angleOf, asOf, askCount, basis, betweenWords, changeWords, dueWords, figureOf, fileName, has, lessonFor, measured, names, noteLines, pickerAt, shapeOf, startBasis, tidy, typical, whenWords, whyNone, written, type Sources } from "./report";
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
  return { made: T0, hand: "right", aspect: 1, fps: 60, byHand: false, swings, summary: summarise(swings), refused: [], view: { turn: 0, arm: "near" }, shown: { t: 0, points, forward: 1 } };
}
const around = (v: number) => [-3, -2, -1, 0, 0, 1, 2, 3].map((d) => v + d);
const src = (before: Body | null, after: Body | null): Sources => ({ swings: { before: before && { body: before, frame: null }, after: after && { body: after, frame: null } }, stills: { reply: null, before: null, after: null } });


test("only a change the body check calls real is shown as one", () => {
  const m = measured(src(body({ knee: around(30), bodyLean: around(8) }), body({ knee: around(55), bodyLean: around(9) })));
  assert.deepEqual(m.map((r) => [r.id, show(r.id, r.before), show(r.id, r.after), changeWords(r)]), [["knee", "30°", "55°", "Front knee bend at the hit. More bent."]]);
  assert.match(basis(m[0], true), /^Your typical swing, from 8 swings before and 8 after\. .* It doesn't prove this is why the count moved\. The knee is a coarse number/);
  assert.doesNotMatch(basis(m[0], false), /count/, "with no count that moved beside it there is nothing to disown");
});

test("the swings behind a number are the ones it was read on", () => {
  const part = body({ knee: around(30), bodyLean: around(8) });
  const hidden = part.swings.map((s, i) => (i < 2 ? { ...s, values: { bodyLean: s.values.bodyLean } } : s));
  const m = measured(src({ ...part, swings: hidden, summary: summarise(hidden) }, body({ knee: around(60) })));
  assert.deepEqual(m.find((c) => c.id === "knee")?.read, [6, 8]);
});

test("when nothing moved by enough, or there is one swing each, nothing is called a change", () => {
  assert.deepEqual(measured(src(body({ knee: around(30) }), body({ knee: around(33) }))), []);
  assert.deepEqual(measured(src(body({ knee: [30] }), body({ knee: [60] }))), []);
});

test("two videos read as different hands are never compared", () => {
  assert.deepEqual(measured(src(body({ knee: around(30) }), { ...body({ knee: around(60) }), hand: "left" })), []);
});

test("two videos that can't be compared give no number, and say why", () => {
  const [a, b] = [body({ knee: around(30) }), body({ knee: around(60) })];
  const why = (before: Body, after: Body) => {
    assert.deepEqual(measured(src(before, after)), []);
    return whyNone(src(before, after));
  };
  assert.match(why(a, { ...b, hand: "left" }), /right-handed/);
  assert.match(why(a, { ...b, view: { turn: 40, arm: "near" } }), /same spot/);
  assert.match(why({ ...a, view: undefined }, b), /older version/);
  assert.match(why({ ...a, refused: undefined }, b), /older version/);
  assert.match(why(body({ knee: [30, 31] }), b), /6 swings/);
  assert.match(why(a, body({ knee: around(33) })), /normally vary/);
});

test("the phone's own tip is taken off a lean, off the drawing, and the player is told", () => {
  const two = { ...src(body({ bodyLean: around(8) }), body({ bodyLean: around(30) })), tilt: 5 };
  const [c] = measured(two);
  assert.deepEqual([show("bodyLean", c.before), show("bodyLean", c.after)], ["8°", "25°"]);
  assert.match(basis(c, false), /tipped 5° between/);
  assert.doesNotMatch(basis(measured({ ...two, tilt: 0 })[0], false), /tipped/);
  // On a picture the dashed line leans with it. On lines alone the body is stood up and the dashed line is straight.
  const lean = (tilt: number, still: number) => {
    const { at, from, to } = angleOf("bodyLean", figureOf(two.swings.after!.body, tilt)!, "right", still)!;
    const way = (d: { x: number; y: number }) => (Math.atan2(d.x - at.x, d.y - at.y) * 180) / Math.PI;
    return way(to) - way(from);
  };
  assert.ok(Math.abs(lean(0, 5) - lean(5, 0)) < 1e-9 && Math.abs(lean(0, 0) - lean(0, 5) - 5) < 1e-9);
});

test("one video is where they are starting from, not a change", () => {
  const one = src(body({ knee: around(30) }), null);
  assert.deepEqual(measured(one), []);
  assert.deepEqual(shapeOf(one, false), { kind: "one", side: "before" });
  assert.match(startBasis(1), /from 1 swing\./);
  assert.doesNotMatch(startBasis(8), /°/, "one camera's angle means nothing without another to compare");
});

test("the biggest change is offered first", () => {
  const m = measured(src(body({ knee: around(20), bodyLean: around(2) }), body({ knee: around(60), bodyLean: around(20) })));
  assert.deepEqual(m.map((c) => c.id), ["knee", "bodyLean"]);
});

const still = { image: new Blob(), w: 4, h: 5, view: { zoom: 1, x: 0.5, y: 0.5 }, marks: [{ ink: "do" as const, tool: "line" as const, at: [[0, 0], [1, 1]] as [number, number][] }] };
test("a part is only offered when there is something to show", () => {
  assert.deepEqual(has(plan(), src(null, null), true), { swing: false, count: false, drawing: false });
  assert.deepEqual(has(plan({ counts: [count(0, "first", 14)] }), src(body({ knee: around(30) }), body({ knee: around(55) })), false), { swing: true, count: true, drawing: false });
});

test("only the lines means no picture of them anywhere", () => {
  const photos = { ...src(null, null), stills: { reply: still, before: still, after: still } };
  assert.deepEqual(has(plan(), photos, true), { swing: true, count: false, drawing: true });
  assert.deepEqual(has(plan(), photos, false), { swing: false, count: false, drawing: false });
});

test("a note keeps its lines, and a line that was started and left empty goes", () => {
  const l = tidy(lesson(0, { note: "  Really good.\n\nWent well: you got down to it.\nWatch for: \n" }));
  assert.equal(l.note, "Really good.\nWent well: You got down to it.");
  assert.deepEqual(noteLines(l.note), [{ lead: null, text: "Really good." }, { lead: "Went well", text: "You got down to it." }]);
  assert.equal(readPlan(JSON.parse(JSON.stringify(putLesson(plan(), l))))?.lessons?.[0].note, l.note);
});

test("a name left off is looked for in every word the coach typed", () => {
  const p = plan({ player: "Mary-Jane O'Neil", cue: "Elbow up." });
  assert.equal(names(p, lesson(0)), false);
  assert.equal(names(p, lesson(0, { note: "Great work, Mary-Jane!" })), true);
  assert.equal(names(p, lesson(0, { next: "Ten feeds, mary." })), true);
  assert.equal(names({ ...p, cue: "Elbow up, O'Neil." }, lesson(0)), true);
  assert.equal(names(plan(), lesson(0, { note: "Well done Zoe." })), true, "with or without the accent");
});

test("the next lesson has the right weekday, worked out and not typed", () => {
  assert.equal(whenWords("2027-01-06T18:00"), "Wednesday 6 January, 6 pm");
  assert.equal(whenWords("2027-01-06T09:30"), "Wednesday 6 January, 9.30 am");
  assert.equal(whenWords("Same time next week"), "Same time next week");
  assert.match(pickerAt(day(0), 14, 18), /^\d{4}-\d\d-\d\dT18:00$/);
});

test("the report is about the day of the lesson, whatever has come in since", () => {
  const p = plan({ counts: [count(0, "first", 14), count(5, "practice", 9, 20), count(14, "retest", 25), count(16, "practice", 12, 20)] });
  const then = asOf(p, lesson(14, { next: "Off the back wall." }));
  assert.equal(then.counts.length, 3);
  assert.equal(then.drill, "Off the back wall.");
  assert.equal(betweenWords(p), "1 practice count in between.", "practice after the re-test isn't in between");
});

test("a count that is due is due now, not on a day that has gone", () => {
  const p = plan({ counts: [count(0, "first", 14)] });
  assert.match(dueWords(p, day(3))!, /^Around \d+ \w+$/);
  assert.equal(dueWords(p, day(20)), "Now");
  assert.equal(dueWords(plan(), day(0)), null);
});

test("the button says the count it opens, and isn't there when there is nothing to count", () => {
  assert.equal(askCount(plan({ counts: [count(0, "first", 14)] }), lesson(1))?.button, "Count 20 balls");
  assert.deepEqual(askCount(plan({ remote: true }), lesson(0)), { button: "Count 40 balls", line: "Then count 40 balls and send Sam the number." });
  assert.equal(askCount(plan({ remote: true, cue: "", counts: [count(0, "first", 14)] }), lesson(1)), null);
});

test("practice that changes says what is easier or harder about it, and aims at that box", () => {
  const p = plan({ practice: { at: day(0), step: null }, counts: [count(0, "first", 8)] });
  assert.match(askCount(p, lesson(1))!.line, /^A bigger box\. .* send Sam each number\.$/);
  assert.deepEqual(aimFor(p, lesson(1)), { ...p.aim, size: "big" });
  const due = plan({ remote: true, practice: { at: day(0), step: null }, counts: [] });
  assert.deepEqual(aimFor(due, lesson(1)), due.aim, "a test is always at the coach's own target");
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
  assert.equal(written(plan().drill, l), false);
  assert.equal(written(plan().drill, tidy({ ...l, note: " \n " })), false);
  assert.equal(written(plan().drill, { ...l, when: "Tuesday" }), true);
});

test("the file is called something a player would open", () => {
  const at = Date.UTC(2026, 11, 22, 12);
  assert.equal(fileName(plan({ player: "Maya" }), at), "Maya - lesson 22 December 2026");
  assert.equal(fileName(plan({ player: "" }), at), "Lesson 22 December 2026");
  assert.equal(fileName(plan({ player: "A/B: C" }), at), "A B C - lesson 22 December 2026");
});

test("the report has an address of its own", () => {
  assert.deepEqual(parseRoute("#/p/abcd1234/report"), { to: "report", id: "abcd1234" });
  assert.deepEqual(parseRoute("#/p/abcd1234/report/1740000000000"), { to: "report", id: "abcd1234", at: 1_740_000_000_000 });
  assert.deepEqual(parseRoute("#/p/abcd1234/report/<b>"), { to: "report", id: "abcd1234" });
});

test("the made-up player's report has a real change in it, and is made up only for them", () => {
  const maya = samplePlans(day(20)).find((p) => p.id === SAMPLE_RESULT)!;
  const swings = sampleSwings(maya);
  assert.deepEqual(measured({ swings }).map((r) => r.id), ["knee"]);
  assert.ok(angleOf("knee", figureOf(swings.after!.body)!, maya.hand));
  assert.ok(typical(swings.after!.body, "knee"));
  assert.ok(sampleLesson(maya, 0));
  const real = { ...maya, sample: undefined };
  assert.deepEqual(sampleSwings(real), { before: null, after: null });
  assert.equal(sampleLesson(real, 0), null);
});

test("nothing in it says the lesson moved the number", () => {
  const [c] = measured(src(body({ knee: around(30) }), body({ knee: around(55) })));
  assert.doesNotMatch([basis(c, true), startBasis(8), ...Object.values(VERDICT_WORDS)].join(" "), /because of|thanks to|worked|caused|made you/i);
});

test("the angle is drawn on the leg the number was read from, whichever way they face", () => {
  const b = body({ knee: around(30) });
  const points = b.shown!.points.map((p) => ({ ...p }));
  [[LM.lHip, 0.5, 0.5], [LM.rHip, 0.5, 0.5], [LM.lKnee, 0.4, 0.7], [LM.rKnee, 0.6, 0.7], [LM.lAnkle, 0.3, 0.9], [LM.rAnkle, 0.7, 0.9]].forEach(([i, x, y]) => (points[i] = { x, y, v: 1 }));
  const kneeAt = (forward: -1 | 0 | 1) => angleOf("knee", figureOf({ ...b, shown: { t: 0, points, forward } })!, "right")!.at.x;
  assert.ok(kneeAt(1) > 0 && kneeAt(-1) < 0);
  assert.ok(kneeAt(0) < 0, "with no way to tell, the leg opposite the hand");
});

test("the elbow is drawn from the side of the body to the upper arm of the arm they hit with", () => {
  const f = figureOf(body({ elbowOut: around(45) }))!;
  for (const [hand, shoulder, hip, elbow] of [["right", LM.rShoulder, LM.rHip, LM.rElbow], ["left", LM.lShoulder, LM.lHip, LM.lElbow]] as const) {
    assert.deepEqual(angleOf("elbowOut", f, hand), { at: f.pts[shoulder], from: f.pts[hip], to: f.pts[elbow] });
  }
});
