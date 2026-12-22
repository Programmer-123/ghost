// node --import jiti/register --test app/why/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { asksWay, bodyOf } from "../swing/body";
import { FEWEST, chanceOf } from "../swing/compare";
import { LM, METRICS, type Pose, type SwingRead } from "../swing/measure";
import { ASPECT, dice, exampleOf, swingPoses, type Swing } from "./example";
import { FROM, TO, bodyAt, laid, trail, type Film } from "./ghost";
import { NEAR, WHOLE, answerOf, bunched, halvesOf, looksFurther, nextToRead, picturesOf, shortOf, splitBy, timeOf, told, typical, type Ball, type Mark } from "./why";

const APART = 6000;
/** Twenty or so balls from letters: "i" went in, "o" didn't. */
const ballsOf = (letters: string): Ball[] => [...letters].map((c, i) => ({ t: 3000 + i * APART, mark: c === "i" ? "in" : "out" }));
/** A made-up player's pictures round every ball, read the way the page reads them. */
function filmed(balls: readonly Ball[], swing: (b: Ball, i: number, d: ReturnType<typeof dice>) => Swing, seed = 5): Pose[] {
  const d = dice(seed);
  return balls.flatMap((b, i) => swingPoses(swing(b, i, d), b.t, 30, { before: NEAR.before, after: NEAR.after }, d));
}
const setOf = (balls: readonly Ball[], swing: Parameters<typeof filmed>[1], seed?: number) => halvesOf(filmed(balls, swing, seed), balls, "right", ASPECT, 30, 0);
const TEN_EACH = "iooiiooioiioooiioioi";

test("a difference that's there is found, and only that one", () => {
  const balls = ballsOf(TEN_EACH), h = setOf(balls, (b, _, d) => ({ knee: (b.mark === "in" ? 46 : 28) + d.near() * 4, lean: 6 + d.near() * 2 }));
  const a = answerOf(h, balls);
  assert.deepEqual(a.different.map((c) => c.id), ["knee"]);
  assert.ok(Math.abs(a.different[0].before - 28) < 4 && Math.abs(a.different[0].after - 46) < 4, JSON.stringify(a.different[0]));
  assert.deepEqual(a.close.map((c) => c.id), ["bodyLean"]);
  assert.deepEqual([a.left, a.short, a.bunch], [[], null, null]);
});

test("the same swing on every ball is nothing different, and neither is a difference the camera could have made", () => {
  const balls = ballsOf(TEN_EACH);
  const same = answerOf(setOf(balls, (_, __, d) => ({ knee: 37 + d.near() * 5, lean: 6 + d.near() * 3 })), balls);
  assert.deepEqual(same.different, []);
  assert.equal(same.close.length, METRICS.length);
  // As steady a difference as there could be, but smaller than what the tracker gets wrong.
  const small = answerOf(setOf(balls, (b) => ({ knee: b.mark === "in" ? 42 : 35, lean: 6 })), balls);
  assert.deepEqual(small.different, []);
  assert.ok(small.close.find((c) => c.id === "knee")!.p! < 0.01);
});

test("one odd swing isn't a difference", () => {
  const balls = ballsOf("iiiiiioooooo");
  for (const odd of [0, 6]) assert.deepEqual(answerOf(setOf(balls, (_, i, d) => ({ knee: i === odd ? 95 : 36 + d.near() * 3, lean: 6 })), balls).different, []);
});

test("too few of one kind is said, with how many more, and nothing is called", () => {
  const balls = ballsOf("iiiiiiiiiiiioii" + "oo"), h = setOf(balls, (b) => ({ knee: b.mark === "in" ? 50 : 20, lean: b.mark === "in" ? 20 : 0 }));
  const a = answerOf(h, balls);
  assert.deepEqual([a.different, a.close], [[], []]);
  assert.equal(a.left.length, METRICS.length);
  assert.ok(a.left.every((l) => l.why.includes(String(FEWEST))));
  // 3 misses in 17 balls, so 3 more take about 17 more.
  assert.deepEqual(a.short, [{ mark: "out", more: 3, balls: 17 }]);
  // Half the misses can't be read: twice as many are needed for the same.
  const few = shortOf({ ...h, out: { ...h.out, swings: [...h.out.swings, ...h.out.swings], summary: h.out.summary.map((s) => ({ ...s, of: 6 })) } }, balls)!;
  assert.equal(few[0].more, 6);
  assert.equal(shortOf(setOf(ballsOf(TEN_EACH), () => ({ knee: 30, lean: 5 })), ballsOf(TEN_EACH)), null);
  // None of one kind yet: no rate to go by.
  assert.deepEqual(shortOf(setOf(ballsOf("iiiiiiii"), () => ({ knee: 30, lean: 5 })), ballsOf("iiiiiiii")), [{ mark: "out", more: 12, balls: null }]);
});

test("misses that come together in time are noticed, and scattered ones aren't", () => {
  assert.equal(bunched(ballsOf("iiiiiiiiiiiiiiioiooo")), "late");
  assert.equal(bunched(ballsOf("oooooiiiiiiiiiiiiiii")), "early");
  assert.equal(bunched(ballsOf(TEN_EACH)), null);
  // One or two at the end is luck.
  assert.equal(bunched(ballsOf("iiiiiiiiiiiiiiiiiioo")), null);
});

test("which way they were hitting is asked once and told to both halves", () => {
  // Filmed from behind: the hand hardly crosses the picture.
  const balls = ballsOf("iiiiiioooooo"), poses = filmed(balls, () => ({ knee: 40, lean: 5 })).map((q) => ({ ...q, p: q.p.map((s, i) => (i === LM.rWrist ? { ...s, x: 0.5 } : s)) }));
  const h = halvesOf(poses, balls, "right", ASPECT, 30, 0);
  assert.ok(asksWay(h.in) && asksWay(h.out));
  assert.ok(h.in.swings.every((s) => s.values.knee === undefined));
  const t = told(h, "right");
  for (const mark of ["in", "out"] as const) assert.ok(t[mark].summary.find((s) => s.id === "knee")!.middle! > 30, mark);
  assert.ok(told(h, "neither").in.summary.every((s) => s.id !== "knee" || s.why === "view"));
});

test("the two drawn are the ones nearest the middle of their own half, by what was different", () => {
  const balls = ballsOf("iiiiiiioooooooo"), knees = [38, 42, 46, 45, 49, 52, 58, 18, 22, 24, 26, 28, 31, 35, 40];
  const h = setOf(balls, (_, i) => ({ knee: knees[i], lean: 5 }));
  const drawn = (mark: Mark) => balls.findIndex((b) => Math.abs(b.t - typical(h[mark], ["knee"])!) < 60);
  assert.equal(drawn("in"), 2);
  assert.ok([10, 11].includes(drawn("out")), String(drawn("out")));
  assert.equal(typical({ ...h.in, swings: [] }), null);
  // Nothing could be read of a swing, and there's still one to draw.
  assert.ok(typical({ ...h.in, summary: [], swings: h.in.swings.map((s) => ({ ...s, values: {} })) }) !== null);
});

test("the pictures asked for are round the hit, the nearest first, and none is outside the video", () => {
  for (const fps of [24, 30, 59.94, 240]) {
    const got = picturesOf(5000, NEAR, fps, 60), times = got.map((k) => timeOf(k, fps));
    assert.ok(Math.abs(times[0] - 5000) <= 1000 / fps, `${fps}`);
    assert.ok(times.some((t) => t < 5000 - NEAR.before + 45) && times.some((t) => t > 5000 + NEAR.after - 45));
    assert.ok(times.every((t) => t > 5000 - NEAR.before - 45 && t < 5000 + NEAR.after + 45));
    assert.ok(got.length < 20, `${fps}: ${got.length}`);
    // The hit's own picture and the two beside it, whatever the rate.
    assert.ok([-1, 0, 1].every((d) => got.includes(Math.floor((5000 / 1000) * fps) + d)));
  }
  assert.ok(picturesOf(100, WHOLE, 30, 0.3).every((k) => k >= 0 && timeOf(k, 30) < 300));
});

test("what the numbers get from the pictures near the hit is what they get from the whole second", () => {
  const balls = ballsOf("iioo"), d = dice(3), far = balls.flatMap((b) => swingPoses({ knee: 40, lean: 8 }, b.t, 30, WHOLE, d));
  const near = far.filter((p) => balls.some((b) => p.t >= b.t - NEAR.before && p.t <= b.t + NEAR.after)), hits = balls.map((b) => b.t);
  assert.equal(looksFurther(near, far, hits, "right", ASPECT), false);
  // A measure that needed more than this would show: here, one that has lost the pictures it uses now.
  assert.equal(looksFurther(near.filter((p) => balls.every((b) => p.t > b.t)), far, hits, "right", ASPECT), true);
});

test("marked balls are read first, then the ones about to be marked, and never somebody else's", () => {
  const marks = [{ t: 1, mark: "not" as const }, { t: 2, mark: null }, { t: 3, mark: "in" as const }, { t: 4, mark: null }], done = new Set<number>();
  const order: (number | null)[] = [];
  for (let i = 0; i < 4; i += 1) {
    const next = nextToRead(marks, (t) => done.has(t));
    order.push(next);
    if (next !== null) done.add(next);
  }
  assert.deepEqual(order, [3, 2, 4, null]);
});

// ---- the two laid over each other -----------------------------------------------------------------------------------

const film = (swing: Swing, hit = 3000, move = (p: { x: number; y: number }) => p): Film => ({
  hit, aspect: ASPECT, times: [], pictures: [], crop: { x: 0, y: 0, w: 1, h: 1 },
  poses: swingPoses(swing, hit, 30, { before: 950, after: 400 }).map((p) => ({ t: p.t - hit, points: p.p.map((s) => ({ ...s, ...(s.v && move(s)) })) })),
});
const foot = (points: { x: number; y: number }[]) => Math.max(points[LM.lAnkle].y, points[LM.rAnkle].y);

test("a good one filmed further off and to the side lands on the miss at the hit, the same size", () => {
  const miss = film({ knee: 35, lean: 5 }), good = film({ knee: 35, lean: 5 }, 9000, (p) => ({ x: 0.1 + p.x * 0.8, y: 0.05 + p.y * 0.8 }));
  const lay = laid(good, miss)!, [a, b] = [bodyAt(miss.poses, 0)!, bodyAt(good.poses, 0)!];
  assert.ok(Math.abs(lay.scale - 1.25) < 0.02, String(lay.scale));
  for (const i of [LM.lShoulder, LM.rWrist, LM.lKnee, LM.rAnkle]) {
    const on = lay.put({ x: b[i].x * ASPECT, y: b[i].y });
    assert.ok(Math.hypot(on.x - a[i].x * ASPECT, on.y - a[i].y) < 0.02, `point ${i}`);
  }
  // Both windows show the player's feet in the same place.
  const at = (box: { y: number; h: number }, y: number) => (y - box.y) / box.h;
  assert.ok(Math.abs(at(lay.windows.out, foot(a)) - at(lay.windows.in, foot(b))) < 0.01);
});

test("a deeper bend shows as a lower body on the same ground, not as feet through the floor", () => {
  const miss = film({ knee: 20, lean: 5 }), good = film({ knee: 60, lean: 5 }), lay = laid(good, miss)!;
  const [a, b] = [bodyAt(miss.poses, 0)!, bodyAt(good.poses, 0)!], y = (i: number) => lay.put({ x: 0, y: b[i].y }).y;
  assert.ok(Math.abs(Math.max(y(LM.lAnkle), y(LM.rAnkle)) - foot(a)) < 0.01);
  assert.ok(y(LM.lHip) > a[LM.lHip].y + 0.01);
});

test("the window holds both whole swings near the hit, and stays inside the video where it can", () => {
  const miss = film({ knee: 35, lean: 5 }), good = film({ knee: 45, lean: 9 }), { windows, put } = laid(good, miss)!, w = windows.out;
  assert.ok(w.x >= 0 && w.x + w.w <= ASPECT + 1e-9 && w.y >= 0 && w.y + w.h <= 1 + 1e-9, JSON.stringify(w));
  for (const p of good.poses.filter((q) => q.t > -400 && q.t < 200)) {
    const h = put({ x: p.points[LM.rWrist].x * ASPECT, y: p.points[LM.rWrist].y });
    assert.ok(h.x > w.x && h.x < w.x + w.w && h.y > w.y && h.y < w.y + w.h);
  }
});

test("a swing with nobody in it at the hit isn't laid over anything, and no body is made up in a gap", () => {
  const miss = film({ knee: 35, lean: 5 }), gone = { ...miss, poses: miss.poses.filter((p) => Math.abs(p.t) > 200) };
  assert.equal(laid(gone, miss), null);
  assert.equal(bodyAt(gone.poses, 0), null);
  assert.ok(bodyAt(miss.poses, 10));
  assert.ok(trail(miss, "right").length === 1 && trail(miss, "right")[0].length > 60);
});

// ---- the examples, and how often it's wrong -------------------------------------------------------------------------

test("the two made-up sets say what they are there to say", () => {
  const same = exampleOf("same", 0), a = answerOf(same.halves, same.balls);
  assert.deepEqual([a.different, a.left, a.short, a.bunch], [[], [], null, null]);
  const other = answerOf(exampleOf("different", 0).halves, exampleOf("different", 0).balls);
  assert.deepEqual([other.different.map((c) => c.id), other.left, other.bunch], [["knee"], [], null]);
  for (const e of [same, exampleOf("different", 0)]) {
    assert.ok(laid(e.films.in, e.films.out));
    assert.ok(e.films.in.poses[0].t < FROM && e.films.in.poses.at(-1)!.t > TO);
    // What's drawn is one of its own balls, marked as it says.
    for (const mark of ["in", "out"] as const) assert.ok(e.balls.some((b) => b.t === e.films[mark].hit && b.mark === mark));
  }
});

test("dealing the marks at random calls a difference in no more than 5 sets in 100, over all the numbers together", () => {
  // Swings far wilder than a real player's, so the floors stop nothing and the test alone has to hold.
  const SETS = 240, readOf = (t: number, d: ReturnType<typeof dice>): SwingRead => ({ t, forward: 1, values: Object.fromEntries(METRICS.map((m) => [m.id, 60 + d.near() * 25])), why: {}, turn: 90 });
  let called = 0;
  for (let n = 0; n < SETS; n += 1) {
    const d = dice(n * 7 + 3), letters = Array.from({ length: 20 }, (_, i) => (i < 10 ? "i" : "o")).map((c) => ({ c, by: d.next() })).sort((a, b) => a.by - b.by).map((x) => x.c).join("");
    const balls = ballsOf(letters), all = { ...bodyOf([], [], "right", 1, 30, false, 0), swings: balls.map((b) => readOf(b.t, d)) };
    if (answerOf(splitBy(all, balls), balls).different.length) called += 1;
  }
  assert.ok(called / SETS <= 0.05, `${called} of ${SETS}`);
  assert.ok(chanceOf([1, 2, 3], [1, 2, 3]) > 0.5);
});
