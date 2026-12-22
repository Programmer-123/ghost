import assert from "node:assert/strict";
import { test } from "node:test";
import { LM } from "../swing/measure";
import { exampleOf } from "./example";
import { FROM, HIGH, TO, WIDE, bodyAt, handOf, laid, nearestTo, trail, type Film } from "./ghost";
import { momentsOf } from "./moments";

const { good, miss } = exampleOf();
/** The same swing filmed from further away, with the player somewhere else in the picture. */
const moved = (f: Film, k: number, x: number, y: number): Film => ({ ...f, poses: f.poses.map((p) => ({ t: p.t, points: p.points.map((s) => ({ x: s.x * k + x, y: s.y * k + y, v: s.v })) })) });
const near = (a: number, b: number, by = 0.004) => assert.ok(Math.abs(a - b) <= by, `${a} is not ${b}`);

test("the good one is laid on the miss at the hit: the same feet, the same size, wherever each stood", () => {
  const far = moved(good, 0.6, 0.3, 0.2), lay = laid(far, miss)!;
  near(lay.scale, laid(good, miss)!.scale / 0.6, 0.02);
  const feet = (f: Film) => { const b = bodyAt(f.poses, 0)!; return { x: ((b[LM.lHip].x + b[LM.rHip].x) / 2) * f.aspect, y: Math.max(b[LM.lAnkle].y, b[LM.rAnkle].y) }; };
  const on = lay.put(feet(far)), own = feet(miss);
  near(on.x, own.x);
  near(on.y, own.y);
});

test("both windows are the same shape and the miss's is inside its own picture", () => {
  const { windows } = laid(moved(good, 0.6, 0.3, 0.2), miss)!;
  for (const w of [windows.good, windows.miss]) near(w.w / w.h, WIDE / HIGH, 0.001);
  assert.ok(windows.miss.x >= -0.001 && windows.miss.x + windows.miss.w <= miss.aspect + 0.001);
});

test("nobody at the hit means nothing is laid over anything", () => {
  assert.equal(laid(good, { ...miss, poses: miss.poses.filter((p) => Math.abs(p.t) > 300) }), null);
  assert.equal(laid({ ...good, poses: [] }, miss), null);
});

test("a body between two pictures is between them, and none is made up across a gap", () => {
  const spot = (x: number) => Array.from({ length: 33 }, () => ({ x, y: 0.5, v: 1 }));
  const poses = [{ t: 0, points: spot(0.2) }, { t: 40, points: spot(0.4) }, { t: 400, points: spot(0.9) }];
  near(bodyAt(poses, 20)![0].x, 0.3, 1e-9);
  assert.equal(bodyAt(poses, 220), null);
});

test("the hand with the racket is the one that swung", () => {
  assert.equal(handOf(good), "right");
  const mirrored: Film = { ...good, poses: good.poses.map((p) => ({ t: p.t, points: p.points.map((_, i) => p.points[i === LM.lWrist ? LM.rWrist : i === LM.rWrist ? LM.lWrist : i]) })) };
  assert.equal(handOf(mirrored), "left");
  assert.ok(trail(good, "right")[0].length > 20);
});

test("the pictures looked at go right round the hit, each once, and the body is read in every one near it", () => {
  for (const fps of [15, 25, 29.97, 30, 59.94, 60, 120, 240]) {
    const all = momentsOf(5, fps, 60), gaps = all.slice(1).map((m, i) => m.t - all[i].t);
    assert.ok(all[0].t >= FROM - 1000 / fps && all[0].t < FROM + 70, `${fps}: starts at ${all[0].t}`);
    assert.ok(all.at(-1)!.t > TO - 70 && all.at(-1)!.t <= TO + 1000 / fps, `${fps}: ends at ${all.at(-1)!.t}`);
    assert.ok(Math.max(...gaps) - Math.min(...gaps) < 0.001 && Math.min(...gaps) > 15, `${fps}: ${gaps[0]} apart`);
    assert.ok(Math.abs(all[nearestTo(all.map((m) => m.t), 0)].t) <= 1000 / fps, `${fps}: no picture at the hit`);
    assert.ok(all.filter((m) => Math.abs(m.t) <= 120).every((m) => m.body));
    const read = all.filter((m) => m.body);
    assert.ok(read.slice(1).every((m, i) => m.t - read[i].t < 80), `${fps}: a gap in the body`);
    assert.ok(read.length <= 70, `${fps}: ${read.length} bodies to read`);
  }
});

test("a hit near the start or the end of the video only asks for pictures there are", () => {
  assert.ok(momentsOf(0.2, 30, 60).every((m) => 200 + m.t >= 0));
  assert.ok(momentsOf(2.9, 30, 3).every((m) => 2900 + m.t <= 3000));
});
