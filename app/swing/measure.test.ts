// node --import jiti/register --test app/swing/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { bodyOf, lineUp } from "./body";
import { chanceOf, compare, show } from "./compare";
import { LM, METRICS, readSwing, summarise, type Pose, type Spot, type Spot3 } from "./measure";

/**
 * A made-up right-hander filmed side on, hitting towards the picture's right, at 60 pictures a second. Sizes are in
 * frame heights on a square frame. `knee` is the front knee's bend; `depth` tips the front shin towards the camera.
 */
function player({ knee = 40, depth = 0, armOut = 50, jump = 0, t0 = 1000 } = {}): Pose[] {
  const poses: Pose[] = [];
  for (let k = 0; k < 120; k += 1) {
    const t = k * (1000 / 60), s = (t - t0) / 1000; // seconds from the hit
    const p: Spot[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, v: 0.99 }));
    const w: Spot3[] = Array.from({ length: 33 }, () => [0, 0, 0]);
    const put = (i: number, x: number, y: number, z = 0) => { p[i] = { x, y, v: 0.99 }; w[i] = [x - 0.5, y - 0.5, z]; };
    put(LM.lShoulder, 0.5, 0.3); put(LM.rShoulder, 0.5, 0.3);
    put(LM.lHip, 0.5, 0.55); put(LM.rHip, 0.5, 0.55);
    // Front (left) leg: thigh forward and down, shin bent back by `knee` from straight.
    const thigh = 0.2, shin = 0.2, a1 = (20 * Math.PI) / 180, a2 = a1 - (knee * Math.PI) / 180;
    const kx = 0.5 + thigh * Math.sin(a1), ky = 0.55 + thigh * Math.cos(a1);
    put(LM.lKnee, kx, ky);
    put(LM.lAnkle, kx + shin * Math.sin(a2) * Math.cos(depth), ky + shin * Math.cos(a2), shin * Math.sin(depth) * 3);
    put(LM.rKnee, 0.45, 0.75); put(LM.rAnkle, 0.4, 0.95);
    // Arm: swinging forward through the hit, the elbow `armOut` degrees from the side of the body.
    const swing = 2.5 * s, ang = (armOut * Math.PI) / 180;
    put(LM.rElbow, 0.5 + 0.15 * Math.sin(ang), 0.3 + 0.15 * Math.cos(ang));
    put(LM.rWrist, 0.5 + 0.15 * Math.sin(ang) + 0.12 + swing * 0.3, 0.3 + 0.15 * Math.cos(ang) + 0.05);
    put(LM.lElbow, 0.45, 0.4); put(LM.lWrist, 0.42, 0.45);
    if (jump && Math.abs(t - t0) < 1) p[LM.lKnee] = { ...p[LM.lKnee], x: p[LM.lKnee].x + jump };
    poses.push({ t, p, w });
  }
  return poses;
}

test("a knee bent across the picture reads as its bend", () => {
  for (const knee of [20, 40, 60]) {
    const r = readSwing(player({ knee }), 1000, "right", 1)!;
    assert.ok(Math.abs(r.values.knee! - knee) < 1, `${knee} read as ${r.values.knee}`);
    assert.equal(r.forward, 1);
  }
});

test("with no way forward to go on, the front knee isn't guessed", () => {
  const still = player().map((q) => ({ ...q, p: q.p.map((a, i) => (i === LM.rWrist ? { ...a, x: 0.7 } : a)) }));
  const r = readSwing(still, 1000, "right", 1)!;
  assert.equal(r.forward, 0);
  assert.equal(r.values.knee, undefined);
  assert.equal(r.why.knee, "view");
});

test("a shin pointing at the camera isn't read", () => {
  const r = readSwing(player({ depth: 1 }), 1000, "right", 1)!;
  assert.equal(r.values.knee, undefined);
  assert.equal(r.why.knee, "plane");
});

test("a tracker jump at the hit leaves that swing out", () => {
  const r = readSwing(player({ jump: 0.08 }), 1000, "right", 1)!;
  assert.equal(r.why.knee, "wobble");
});

test("the elbow's distance from the body reads as the angle to the body's side", () => {
  const r = readSwing(player({ armOut: 50 }), 1000, "right", 1)!;
  assert.ok(Math.abs(r.values.armAway! - 50) < 1, String(r.values.armAway));
});

test("too few readable swings say why instead of a number", () => {
  const s = summarise([readSwing(player({ depth: 1 }), 1000, "right", 1)!]);
  const knee = s.find((x) => x.id === "knee")!;
  assert.equal(knee.middle, null);
  assert.equal(knee.why, "plane");
});

const swingsWith = (knees: number[]) => knees.map((knee) => readSwing(player({ knee }), 1000, "right", 1)!);

test("the same player twice is no change, and a big shift is", () => {
  const a = summarise(swingsWith([38, 42, 40, 44, 36, 41, 39, 43])), same = summarise(swingsWith([41, 37, 43, 39, 40, 42, 38, 44]));
  const knee = (c: ReturnType<typeof compare>) => c.find((x) => x.id === "knee")!;
  assert.equal(knee(compare(a, same)).real, false);
  const bent = summarise(swingsWith([55, 58, 54, 57, 56, 59, 53, 57]));
  const c = knee(compare(a, bent));
  assert.equal(c.real, true);
  assert.ok(c.by > 10);
});

test("a shift smaller than the tracker's own error is never called, however steady the swings", () => {
  const a = summarise(swingsWith([40, 40, 40, 40, 40])), b = summarise(swingsWith([45, 45, 45, 45, 45]));
  assert.equal(compare(a, b).find((x) => x.id === "knee")!.real, false);
});

test("the chance of a gap is about 1 when the two are the same and small when they are apart", () => {
  assert.ok(chanceOf([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) > 0.9);
  assert.ok(chanceOf([1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15, 16]) < 0.01);
});

test("a clip's body picks the swing nearest its middle, and lines up hips at the origin facing right", () => {
  const poses = [...player({ knee: 30, t0: 500 }), ...player({ knee: 40, t0: 500 }).map((p) => ({ ...p, t: p.t + 3000 })), ...player({ knee: 50, t0: 500 }).map((p) => ({ ...p, t: p.t + 6000 }))];
  const b = bodyOf(poses, [500, 3500, 6500], "right", 1, 60, false);
  assert.equal(b.swings.length, 3);
  assert.ok(Math.abs(b.shown!.t - 3500) < 20);
  const up = lineUp(b.shown!.points, 1, -1);
  assert.ok(Math.abs((up[LM.lHip].x + up[LM.rHip].x) / 2) < 1e-9);
  assert.ok(Math.abs(up[LM.lShoulder].y - 1) < 1e-9);
});

test("numbers read the way a coach says them", () => {
  assert.equal(show("knee", 41.6), "42°");
  assert.equal(show("ready", 734), "730 ms");
  assert.equal(show("ahead", 0.31), "31%");
});

test("nothing is called with fewer than six readable swings on either side, and six are enough", () => {
  const one = summarise(swingsWith([30])), two = summarise(swingsWith([60, 61])), many = summarise(swingsWith([60, 61, 59, 60, 62]));
  for (let n = 3; n <= 6; n += 1) {
    const around = (v: number) => summarise(swingsWith([0, 1, -1, 2, -2, 0.5].slice(0, n).map((d) => v + d)));
    const knee = compare(around(20), around(60)).find((c) => c.id === "knee")!;
    assert.deepEqual([knee.real, knee.few], [n === 6, n < 6], `${n} swings each`);
  }
  for (const [a, b] of [[one, one.map((s) => (s.id === "knee" ? { ...s, middle: 70, values: [70] } : s))], [many, two], [two, many]] as const) assert.ok(compare(a, b).every((c) => !c.real));
});

test("a number held back is never compared, even in a body saved while it was shown", () => {
  assert.deepEqual(METRICS.map((m) => m.id), ["knee", "lean"]);
  const old = (v: number) => [...summarise(swingsWith([40, 41, 39, 40])), { ...summarise(swingsWith([40, 41, 39, 40]))[0], id: "armAway" as const, middle: v, values: [v, v, v, v] }];
  assert.deepEqual(compare(old(20), old(60)).map((c) => c.id).sort(), ["knee", "lean"]);
});

test("the same swings filmed with the phone tipped 6 degrees are not a lean change", () => {
  const tip = (poses: Pose[], deg: number) => {
    const c = Math.cos((deg * Math.PI) / 180), s = Math.sin((deg * Math.PI) / 180);
    return poses.map((q) => ({ ...q, p: q.p.map((a) => ({ ...a, x: 0.5 + (a.x - 0.5) * c - (a.y - 0.5) * s, y: 0.5 + (a.x - 0.5) * s + (a.y - 0.5) * c })) }));
  };
  const knees = [38, 42, 40, 44, 36, 41, 39, 43];
  for (const deg of [-6, 6]) {
    const tipped = summarise(knees.map((knee) => readSwing(tip(player({ knee }), deg), 1000, "right", 1)!));
    const c = compare(summarise(swingsWith(knees)), tipped);
    assert.ok(Math.abs(Math.abs(c.find((x) => x.id === "lean")!.by) - 6) < 0.5);
    assert.ok(c.every((x) => !x.real));
  }
});
