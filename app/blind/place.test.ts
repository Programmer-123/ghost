import assert from "node:assert/strict";
import { test } from "node:test";
import { LM, type Pose } from "../swing/measure";
import { FLOOR, MOMENTS, VIEW, placeOf, put, type Patch } from "./place";

/** A made-up player standing at `x`, `tall` pixels from shoulders to ankles, their ankles on `floor`, walking `step` pixels a picture. */
function standing({ w = 1000, h = 1000, x = 500, tall = 400, floor = 800, step = 0, n = 30, v = 0.9 } = {}): Pose[] {
  return Array.from({ length: n }, (_, i) => {
    const p = Array.from({ length: 33 }, () => ({ x: 0, y: 0, v: 0 }));
    const at = (k: number, dx: number, up: number) => (p[k] = { x: (x + i * step + dx) / w, y: (floor - up * tall) / h, v });
    at(LM.lShoulder, -20, 1); at(LM.rShoulder, 20, 1); at(LM.lHip, -15, 0.62); at(LM.rHip, 15, 0.62);
    at(LM.lKnee, -15, 0.3); at(LM.rKnee, 15, 0.3); at(LM.lAnkle, -15, 0); at(LM.rAnkle, 15, 0);
    return { t: i * 33, p } as Pose;
  });
}
/** That player as a cut-out: a plain block, shoulders to ankles. */
const block = (x: number, tall: number, floor: number): Patch => { const w = Math.round(tall * 0.2), h = tall; return { x: Math.round(x - w / 2), y: floor - tall, w, h, v: new Uint8Array(w * h).fill(255) }; };
const rows = (v: Float32Array) => { const on = Array.from({ length: VIEW.h }, (_, y) => v.subarray(y * VIEW.w, (y + 1) * VIEW.w).some((s) => s >= 0.5)); return [on.indexOf(true), on.lastIndexOf(true)]; };

test("the same player is drawn the same size on the same floor, near or far, in either size of picture", () => {
  const seen = [[500, 400, 800, 1000, 1000], [200, 130, 420, 640, 480], [900, 700, 1000, 1920, 1080]].map(([x, tall, floor, w, h]) => {
    const place = placeOf(standing({ x, tall, floor, w, h }), w, h)!;
    assert.ok(Math.abs(place.body - tall) < tall * 0.02);
    const g = put(block(x, tall, floor), place, 100);
    const on = Array.from({ length: VIEW.w }, (_, i) => g.v[(FLOOR - 20) * VIEW.w + i] >= 0.5);
    return [...rows(g.v), on.indexOf(true), on.lastIndexOf(true)];
  });
  for (const s of seen) s.forEach((n, i) => assert.ok(Math.abs(n - seen[0][i]) <= 1, JSON.stringify(seen)));
  assert.ok(Math.abs(seen[0][1] - FLOOR) <= 6 && seen[0][1] < FLOOR);
  assert.ok(Math.abs((seen[0][2] + seen[0][3]) / 2 - VIEW.w / 2) <= 1);
});

test("a player who runs through the picture stays in view, and one who only leans isn't followed", () => {
  const run = placeOf(standing({ x: 200, step: 20 }), 1000, 1000)!;
  assert.ok(Math.abs(run.middle(0) - 200) < 5 && Math.abs(run.middle(29 * 33) - 780) < 5);
  const lean = placeOf(standing({ x: 480, step: 2 }), 1000, 1000)!;
  assert.equal(lean.middle(0), lean.middle(900));
});

test("too little of the player gives no place, never a wild one", () => {
  assert.equal(placeOf([], 1000, 1000), null);
  assert.equal(placeOf(standing({ n: 4 }), 1000, 1000), null);
  assert.equal(placeOf(standing({ v: 0.1 }), 1000, 1000), null);
});

test("the moments run through the hit in order, thickest just before it", () => {
  assert.ok(MOMENTS.includes(0));
  assert.ok(MOMENTS.every((m, i) => !i || m > MOMENTS[i - 1]));
  assert.equal(MOMENTS.length, 30);
});
