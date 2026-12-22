// What goes in a lesson report. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/report.test.ts
// Every player, count and swing here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Body } from "../swing/body";
import { LM, summarise, type MetricId, type SwingRead } from "../swing/measure";
import { DAY_MS, lessonOn, merge, parseRoute, putLesson, readPlan, type Count, type Kind, type Lesson, type Plan } from "./plan";
import { aimFor, angleOf, asOf, askCount, basis, betweenWords, changeWords, dueWords, figureOf, fileName, has, lessonFor, measured, names, noteLines, pickerAt, plainly, shapeOf, startBasis, tidy, typical, whenWords, whyNone, written, type Sources } from "./report";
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
const src = (before: Body | null, after: Body | null): Sources => ({ swings: { before: before && { body: before, frame: null }, after: after && { body: after, frame: null } }, stills: { reply: null, before: null, after: null }, tilt: null });


test("only a change the body check calls real is shown as one", () => {
  const m = measured(src(body({ knee: around(30), bodyLean: around(8) }), body({ knee: around(55), bodyLean: around(9) })));
  assert.deepEqual(m.map((r) => [r.id, plainly(r.id, r.before), plainly(r.id, r.after), changeWords(r)]), [["knee", "30°", "55°", "Front knee bend at the hit. More bent."]]);
  assert.match(basis(m[0], true), /^Your typical swing, from 8 swings before and 8 after\. .* It doesn't prove this is why the count moved\.$/);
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

test("a phone tipped between the two videos isn't told to a player as a lean", () => {
  const two = src(body({ bodyLean: around(8) }), body({ bodyLean: around(20) }));
  assert.deepEqual(measured({ ...two, tilt: 12 }), []);
  const [c] = measured({ ...two, tilt: 3 });
  assert.equal(plainly(c.id, c.after), "17°");
  assert.match(basis(c, false), /tipped 3° between the two videos, and that has been taken off/);
  assert.doesNotMatch(basis(measured(two)[0], false), /tipped/);
});

test("over a tipped picture the lean is drawn from the hall's upright", () => {
  const b = body({ bodyLean: around(8) }), turnOf = (tilt: number, left: number) => {
    const a = angleOf("bodyLean", figureOf(b, tilt)!, "right", left)!, up = (d: { x: number; y: number }) => Math.atan2(d.x - a.at.x, d.y - a.at.y);
    return ((up(a.to) - up(a.from)) * 180) / Math.PI;
  };
  assert.ok(Math.abs(turnOf(5, 0) - turnOf(0, 5)) < 1e-6 && Math.abs(turnOf(0, 0) - turnOf(0, 5) - 5) < 1e-6);
});

test("when there is no number, the coach is told the true reason", () => {
  const a = body({ knee: around(30) });
  assert.match(whyNone(src(a, { ...body({ knee: around(60) }), view: { turn: 60, arm: "near" } })), /different angles/);
  assert.match(whyNone(src(a, { ...body({ knee: around(60) }), view: undefined })), /older version/);
  assert.match(whyNone(src(a, { ...body({ knee: around(60) }), refused: undefined })), /older version/);
  assert.match(whyNone(src(a, body({ knee: [60, 61, 62] }))), /Too few swings/);
  assert.match(whyNone(src(a, body({ knee: around(31) }))), /enough to be sure/);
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

test("numbers read the way a player would say them", () => {
  assert.deepEqual([plainly("bodyLean", -6), plainly("bodyLean", 11), plainly("bodyLean", -0.3), plainly("knee", 57.4), plainly("ready", 750)], ["6°", "11°", "0°", "57°", "0.75 s"]);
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
  assert.deepEqual(measured({ swings, tilt: null }).map((r) => r.id), ["knee"]);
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
