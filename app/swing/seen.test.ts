// node --import jiti/register --test app/swing/seen.test.ts
//
// Made-up bodies. How far out it is on real swings was measured on aryan's own footage (README, "The hit from the hand
// alone").
import assert from "node:assert/strict";
import { test } from "node:test";
import { LM, type Pose, type Spot } from "./measure";
import { NOT_SEEN, seenHit, seenLook, type SeenHit } from "./seen";

const TORSO = 0.25;
type Made = {
  /** When the ball is hit, ms. */
  hit?: number;
  /** Torso lengths a second the hand comes through at. */
  through?: number;
  /** The hand comes through level, so it never turns from down to up. */
  level?: boolean;
  /** How long after the hit a second, slower burst starts in the follow-through, ms. */
  again?: number;
  left?: boolean;
  /** Torso lengths a second the whole body moves across the picture. */
  running?: number;
  /** Nobody in the pictures between these two moments. */
  gone?: [number, number];
};

/** A hand that comes down and across for 200 ms to the hit, then goes up slowly. One body for each moment asked for. */
function bodies(times: readonly number[], { hit = Infinity, through = 11, level, again, left, running = 0, gone = [0, 0] }: Made): Pose[] {
  const during = (t: number, from: number, long: number) => Math.max(0, Math.min(long, t - from)) / 1000;
  return times.filter((t) => t < gone[0] || t >= gone[1]).map((t) => {
    const at = 0.5 + (running * TORSO * t) / 1000, came = through * during(t, hit - 200, 200), on = 3 * during(t, hit, 1000) + (again === undefined ? 0 : 7 * during(t, hit + again, 150));
    const p: Spot[] = Array.from({ length: 33 }, () => ({ x: at, y: 0.5, v: 0.9 }));
    for (const i of [LM.lShoulder, LM.rShoulder]) p[i] = { x: at, y: 0.3, v: 0.9 };
    for (const i of [LM.lHip, LM.rHip]) p[i] = { x: at, y: 0.3 + TORSO, v: 0.9 };
    // Three parts across to four down on the way to the ball, and straight up after it.
    p[left ? LM.lWrist : LM.rWrist] = { x: at + (level ? came + on : 0.6 * came) * TORSO, y: 0.2 + (level ? 0 : 0.8 * came - on) * TORSO, v: 0.5 };
    return { t, p };
  });
}
const seen = (rough: number, made: Made, off?: number) => seenHit(bodies(seenLook(rough, off), made), rough, made.left ? "left" : "right", 1, off);
const isNear = (s: SeenHit, t: number, within: number) => assert.ok("t" in s && Math.abs(s.t - t) <= within, `${JSON.stringify(s)} is not within ${within} of ${t}`);

test("the hit is where the hand turns, however far off the rough moment was", () => {
  for (let off = -150; off <= 150; off += 10) isNear(seen(2000 + off, { hit: 2000 }), 2000, 20);
  for (let off = -250; off <= 250; off += 10) isNear(seen(2000 + off, { hit: 2000 }, 250), 2000, 20);
});

test("a second quick stretch in the follow-through isn't taken for the hit", () => {
  for (const again of [60, 100, 150]) for (const off of [-150, 0, 150]) isNear(seen(2000 + off, { hit: 2000, again }), 2000, 20);
});

test("a left-hander, and a player on the run", () => {
  isNear(seen(2050, { hit: 2000, left: true }), 2000, 20);
  isNear(seen(2050, { hit: 2000, running: 5 }), 2000, 20);
});

test("no swing is no hit: standing still, running, and long before or after one", () => {
  assert.deepEqual(seen(2000, {}), { why: "still" });
  assert.deepEqual(seen(2000, { running: 5 }), { why: "still" });
  for (const off of [-900, -500, 600, 900]) assert.deepEqual(seen(2000 + off, { hit: 2000 }), { why: "still" });
});

test("a swing further off than was looked isn't given as the hit here", () => {
  assert.deepEqual(seen(2210, { hit: 2000 }), { why: "edge" });
});

test("a hand that comes through level has a swing but no moment", () => {
  const s = seen(2000, { hit: 2000, level: true });
  assert.ok("why" in s && s.why === "unclear" && Math.abs(s.about! - 2000) <= 40, JSON.stringify(s));
});

test("too few bodies, or none beside the hit, is no answer", () => {
  assert.deepEqual(seenHit([], 2000, "right", 1), { why: "unseen" });
  const s = seen(2000, { hit: 2000, gone: [1930, 2110] });
  assert.ok("why" in s, JSON.stringify(s));
});

test("a slow hand is refused, not guessed at", () => {
  assert.deepEqual(seen(2000, { hit: 2000, through: 4 }), { why: "still" });
});

test("a plain reason for every refusal", () => {
  for (const says of Object.values(NOT_SEEN)) assert.match(says, /^(the|there)/);
});
