// node --import jiti/register --test app/swing/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { bodyOf } from "./body";
import { LM, type Hand } from "./measure";
import { planFor, spread, type Look } from "./pictures";

/** A small fixed sequence, so a failure can be run again. */
function dice(seed: number) {
  let s = seed * 7919 + 1;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}

/**
 * A made-up clip: the body in each picture, or null for nobody. Hits a few seconds apart; the hand goes up some time
 * before each and comes down to it, blurred on the way, with the tracker shaking, losing points and losing the body now
 * and then. Every so often a swing nobody is in, and players side on, facing the camera, and hitting either way. Never two
 * empty swings together: measure.ts took legs by place in the list until 22 Dec 2026, which reached past both.
 */
function clip(seed: number, fps: number) {
  const r = dice(seed), hand: Hand = r() < 0.7 ? "right" : "left", hits: number[] = [];
  for (let t = 600 + r() * 1500; hits.length < 6; t += 800 + r() * 3500) hits.push(t);
  const way = r() < 0.5 ? 1 : -1, across = r() < 0.75 ? 1 : 0.1, size = 0.5 + r(), sure = 0.25 + r() * 0.75, shake = r() * 0.01;
  const swings = hits.map((t, i) => ({ t, up: 200 + r() * 1100, back: r() * 500, gone: r() < 0.25 && i % 2 === 1, out: r(), x: 0.3 + r() * 0.4 }));
  const looks = new Map<number, Look>();
  const at = (k: number): Look => {
    const had = looks.get(k);
    if (had !== undefined) return had;
    const q = dice(seed * 1000 + k), t = ((k + 0.5) * 1000) / fps, s = swings.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a)), to = t - s.t;
    if (s.gone || q() < 0.03) return looks.set(k, null), null;
    const y = (n: number) => 0.55 + (n - 0.55) * size, p = Array.from({ length: 33 }, () => ({ x: s.x, y: y(0.5), v: 0.99 }));
    const put = (i: number, x: number, yy: number, v = 0.7 + q() * 0.3) => { p[i] = { x: s.x + x * size * way * across + (q() - 0.5) * shake, y: y(yy) + (q() - 0.5) * shake, v }; };
    put(LM.lShoulder, 0.01, 0.3); put(LM.rShoulder, -0.01, 0.3); put(LM.lHip, 0.01, 0.55); put(LM.rHip, -0.01, 0.55);
    put(LM.lKnee, 0.08, 0.72); put(LM.rKnee, -0.05, 0.75); put(LM.lAnkle, 0.06, 0.93); put(LM.rAnkle, -0.1, 0.95, q());
    const up = to < -120 && to > -120 - s.up + s.back ? 1 : 0;
    for (const [e, w] of [[LM.lElbow, LM.lWrist], [LM.rElbow, LM.rWrist]]) { put(e, 0.05 + to / 9000, 0.42, sure + q() * 0.4); put(w, 0.1 + to / 1500, up ? 0.25 : 0.52, (to > -200 ? sure * 0.7 : sure) * (0.4 + q())); }
    const look = { p, w: p.map((a, i): [number, number, number] => [a.x - s.x, a.y - 0.55, (i % 2 ? 1 : -1) * s.out * 0.1 * q()]) };
    looks.set(k, look);
    return look;
  };
  return { hand, hits, at, fps, aspect: 16 / 9, seconds: hits[5] / 1000 + 0.06 };
}
type Clip = ReturnType<typeof clip>;

function readAll(c: Clip, hand?: Hand) {
  const plan = planFor({ ...c, hand }), read: number[] = [];
  for (let pass = 0; pass < 2; pass += 1) c.hits.forEach((_, i) => {
    for (let k = plan.next(i); k !== null; k = plan.next(i)) {
      assert.ok(!plan.has(k), "no picture is read twice");
      plan.saw(k, c.at(k));
      read.push(k);
    }
  });
  return { plan, read };
}
const numbers = (c: Clip, poses: ReturnType<ReturnType<typeof planFor>["poses"]>) => {
  const { swings, summary, shown } = bodyOf(poses, c.hits, c.hand, c.aspect, c.fps, false, 0);
  return { swings, summary, t: shown?.t, points: shown?.points, forward: shown?.forward };
};

test("reading only the pictures that matter gives every number reading them all does", () => {
  let all = 0, fewer = 0, swings = 0;
  for (const fps of [30, 59.94, 240]) for (let seed = 1; seed <= 12; seed += 1) {
    const c = clip(seed, fps), full = readAll(c), lean = readAll(c, c.hand);
    const want = numbers(c, full.plan.poses());
    assert.deepEqual(numbers(c, lean.plan.poses()), want, `clip ${seed} at ${fps} a second`);
    swings += want.swings.length;
    all += full.read.length;
    fewer += lean.read.length;
  }
  assert.ok(swings > 120, `${swings} swings read`);
  assert.ok(fewer < all * 0.9, `${fewer} of ${all} pictures`);
});

test("filling in the drawn swing's other pictures afterwards changes no number", () => {
  for (let seed = 1; seed <= 12; seed += 1) {
    const c = clip(seed, 59.94), { plan } = readAll(c, c.hand), before = numbers(c, plan.poses());
    if (before.t === undefined) continue;
    const i = c.hits.reduce((a, h, j) => (Math.abs(h - before.t!) < Math.abs(c.hits[a] - before.t!) ? j : a), 0);
    for (const k of plan.round(i)) if (!plan.has(k)) plan.saw(k, c.at(k));
    assert.deepEqual(numbers(c, plan.poses()), before, `clip ${seed}`);
    // About 30 a second across the whole of it, with no gap longer than two pictures but where nobody was seen.
    const times = plan.round(i).map(plan.timeOf);
    assert.ok(times.every((t, j) => !j || t - times[j - 1] < 40));
  }
});

test("without a hand, every picture round every hit is read, in time order", () => {
  const c = clip(3, 59.94), { plan, read } = readAll(c);
  assert.deepEqual([...new Set(read)].sort((a, b) => a - b), [...new Set(c.hits.flatMap((_, i) => [...plan.round(i)]))].sort((a, b) => a - b));
  assert.ok(c.hits.every((h, i) => plan.round(i).some((k) => Math.abs(plan.timeOf(k) - h) <= 500 / c.fps + 0.01)), "the hit's own picture is always one of them");
});

test("nobody in the picture at the hit is found out in a few pictures, not all of them", () => {
  const c = { ...clip(1, 59.94), at: () => null }, { read } = readAll(c, "right"), { read: all } = readAll(c);
  assert.ok(read.length < all.length / 2, `${read.length} of ${all.length}`);
});

test("reading fewer hits than were heard spreads them through the clip", () => {
  const hits = [1, 2, 3, 4, 5, 6, 7, 8, 9].map((s) => s * 1000);
  assert.deepEqual(spread(hits, 12), hits);
  assert.deepEqual(spread(hits, 3), [1000, 5000, 9000]);
  assert.deepEqual(spread(hits, 1), [5000]);
  assert.deepEqual(spread([], 3), []);
});

test("a hand that is level with the hips until the hit: the pictures after it are read before the swing's direction is settled", () => {
  // From a real swing (aryan's, 58.6 s): every unread picture was filled in with a hand level with the hips too, so
  // nothing seemed to move, the direction looked settled at "none", and the lean was lost with it.
  for (const way of [1, -1]) {
    const at = (k: number): Look => {
      const to = ((k + 0.5) * 1000) / 60 - 2000, p = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, v: 0.99 }));
      const put = (i: number, x: number, y: number) => { p[i] = { x, y, v: 0.99 }; };
      put(LM.lShoulder, 0.51, 0.35); put(LM.rShoulder, 0.51, 0.35); put(LM.lHip, 0.5, 0.55); put(LM.rHip, 0.5, 0.55);
      put(LM.lKnee, 0.53, 0.7); put(LM.rKnee, 0.48, 0.72); put(LM.lAnkle, 0.54, 0.9); put(LM.rAnkle, 0.45, 0.9);
      put(LM.rElbow, 0.5, 0.45); put(LM.rWrist, 0.5 + way * Math.max(0, to - 10) / 500, 0.55);
      return { p, w: p.map((a) => [a.x - 0.5, a.y - 0.55, 0]) };
    };
    const c: Clip = { hand: "right", hits: [2000], at, fps: 60, aspect: 16 / 9, seconds: 4 };
    const all = readAll(c).plan.poses(), few = readAll(c, "right").plan.poses();
    assert.equal(bodyOf(all, c.hits, "right", c.aspect, 60, false, 0).swings[0].forward, way);
    assert.deepEqual(numbers(c, few), numbers(c, all));
  }
});
