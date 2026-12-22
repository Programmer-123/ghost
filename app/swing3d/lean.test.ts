import assert from "node:assert/strict";
import { test } from "node:test";
import { LM, type Pose, type Spot3 } from "../swing/measure";
import { leanAt, leanIn } from "./lean";

const rad = (d: number) => (d * Math.PI) / 180;
/** A trunk `over` degrees from upright, falling towards `way` (0 across the picture, 90 straight away from the camera). */
function body(over: number, way: number, t = 0, v = 1): Pose {
  const w: Spot3[] = Array.from({ length: 33 }, () => [0, 0, 0]);
  const top: Spot3 = [0.5 * Math.sin(rad(over)) * Math.cos(rad(way)), -0.5 * Math.cos(rad(over)), 0.5 * Math.sin(rad(over)) * Math.sin(rad(way))];
  w[LM.lHip] = [0.1, 0, 0.02];
  w[LM.rHip] = [-0.1, 0, -0.02];
  w[LM.lShoulder] = [top[0] + 0.15, top[1], top[2] - 0.05];
  w[LM.rShoulder] = [top[0] - 0.15, top[1], top[2] + 0.05];
  return { t, w, p: w.map(() => ({ x: 0.5, y: 0.5, v })) };
}
const near = (a: number | null, b: number) => assert.ok(a !== null && Math.abs(a - b) < 1e-6, `${a} is not ${b}`);

test("the same lean reads the same from every side", () => {
  for (let way = 0; way < 360; way += 30) near(leanIn(body(20, way)), 20);
  near(leanIn(body(0, 0)), 0);
});

test("a tipped phone is taken off", () => {
  // A scene turned 6 clockwise shows an upright player leaning 6 to the right.
  near(leanIn(body(6, 0)), 6);
  near(leanIn(body(6, 0), 6), 0);
  near(leanIn(body(6, 180), -6), 0);
});

test("no number when the trunk isn't seen or there is no 3D", () => {
  assert.equal(leanIn(body(20, 0, 0, 0.4)), null);
  assert.equal(leanIn({ ...body(20, 0), w: undefined }), null);
});

test("a hit takes the middle picture, and refuses a jump or too few pictures", () => {
  const run = (xs: number[]) => xs.map((x, i) => body(x, 40, 1000 + (i - 1) * 20));
  near(leanAt(run([19, 20, 22]), 1000), 20);
  assert.equal(leanAt(run([19, 40, 21]), 1000), null);
  assert.equal(leanAt(run([19, 20]), 1000), null);
  assert.equal(leanAt(run([19, 20, 22]), 2000), null);
});
