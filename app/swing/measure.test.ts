// node --import jiti/register --test app/swing/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { DRAWN, bodyOf, lineUp } from "./body";
import { chanceOf, compare, show } from "./compare";
import { LM, readSwing, summarise, type Pose, type Spot, type Spot3 } from "./measure";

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

/** The pictures the page reads round a hit: 30 a second from 1 s before to 0.1 s after, and the hit's two neighbours. */
const asRead = (poses: Pose[], hit: number) => poses.filter((q, i) => (q.t >= hit - 1005 && q.t <= hit + 105 && i % 2 === 0) || Math.abs(q.t - hit) < 20);
/** The same player `size` times as big in the picture: nearer the camera. */
const bigger = (poses: Pose[], size: number) => poses.map((q) => ({ ...q, p: q.p.map((s) => ({ ...s, x: 0.5 + (s.x - 0.5) * size, y: 0.95 + (s.y - 0.95) * size })) }));
const later = (poses: Pose[], ms: number) => poses.map((q) => ({ ...q, t: q.t + ms }));

test("a swing is measured from its own pictures only, however near the next hit is in the list or in time", () => {
  const first = asRead(player({ t0: 1200 }), 1200);
  const alone = readSwing(first, 1200, "right", 1)!;
  for (const gap of [1500, 3000]) {
    // The next swing, and the one before, are played twice as near the camera, so any picture of theirs changes the leg.
    const next = later(bigger(asRead(player({ t0: 1200 }), 1200), 2), gap), last = later(bigger(asRead(player({ t0: 1200 }), 1200), 2), -gap);
    const both = readSwing([...last, ...first, ...next], 1200, "right", 1, [1200 - gap, 1200, 1200 + gap])!;
    assert.deepEqual(both, alone);
  }
  assert.ok(alone.values.ahead !== undefined);
});

test("two hits so close that their pictures mix: the first swing's pictures aren't the second's look back", () => {
  // The hand is up all through the first swing's build-up and down for the second's, whose hit is 0.6 s later.
  const poses = player({ t0: 1000 });
  for (const q of poses) {
    const up = q.t < 1050;
    q.p[LM.rWrist] = { ...q.p[LM.rWrist], y: up ? 0.2 : q.t < 1500 ? 0.5 : 0.3 };
  }
  const told = readSwing(poses, 1600, "right", 1, [1000, 1600])!;
  assert.ok(told.values.ready! <= 120, String(told.values.ready));
  // And with the hand up throughout, the look back stops where the last swing ended.
  for (const q of poses) q.p[LM.rWrist] = { ...q.p[LM.rWrist], y: 0.2 };
  assert.ok(readSwing(poses, 1600, "right", 1, [1000, 1600])!.values.ready! <= 475 + 1);
});

test("a missing picture beside the hit is a reason, not another moment's picture", () => {
  const poses = player().filter((q) => !(q.t > 1000 + 5 && q.t < 1100));
  const r = readSwing(poses, 1000, "right", 1)!;
  assert.equal(r.values.knee, undefined);
  assert.equal(r.why.knee, "unseen");
  // The hit's own picture missing, with the nearest one far off: no swing at all.
  assert.equal(readSwing(player().filter((q) => Math.abs(q.t - 1000) > 45), 1000, "right", 1), null);
});

test("only the pictures a number needs are looked at, and the leg only when contact in front could be read", () => {
  const touched = (poses: Pose[]) => {
    const seen: number[] = [];
    readSwing(poses.map((q) => ({ get p() { seen.push(q.t); return q.p; }, t: q.t, w: q.w })), 1000, "right", 1);
    return [...new Set(seen)].sort((a, b) => a - b);
  };
  const down = player();
  for (const q of down) q.p[LM.rWrist] = { ...q.p[LM.rWrist], y: Math.abs(q.t - 1000) < 40 ? 0.45 : 0.7 };
  const all = touched(down).filter((t) => t > 1000);
  assert.ok(Math.max(...all) <= 1125);
  for (const q of down) q.p[LM.lAnkle] = { ...q.p[LM.lAnkle], v: 0.1 };
  assert.ok(touched(down).filter((t) => t > 1000).length < all.length);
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

test("the drawn swing carries its own pictures round the hit, uneven gaps and all, with unseen points left out", () => {
  const three = [0, 3000, 6000].flatMap((later) => player({ knee: 30 + later / 300, t0: 1200 }).map((q) => ({ ...q, t: q.t + later })));
  // Look-back pictures thinned unevenly, a wrist nobody saw 0.5 s before, and one picture whose hips weren't seen.
  const gone = [-900, -883, -600, -583, -567, -400].map((d) => 4200 + d);
  const poses = three.filter((q) => !gone.some((t) => Math.abs(q.t - t) < 5)).map((q) => ({ ...q, p: q.p.map((s) => ({ ...s, x: s.x + 0.000012345 })) }));
  const unseen = poses.find((q) => Math.abs(q.t - 3700) < 5)!, lost = poses.find((q) => Math.abs(q.t - 3900) < 5)!;
  unseen.p[LM.rWrist] = { x: 0.9, y: 0.9, v: 0.29 };
  lost.p[LM.lHip] = { x: 0.9, y: 0.9, v: 0.1 };
  const b = bodyOf(poses, [1200, 4200, 7200], "right", 1, 60, false);
  assert.ok(Math.abs(b.shown!.t - 4200) < 20);
  const m = b.shown!.motion!;
  // Only this swing, in order, from about 1 s before to 0.1 s after, and the drawn picture is 0.
  assert.ok(m[0].t < -950 && m[0].t >= -1050 && m.at(-1)!.t > 80 && m.at(-1)!.t <= 150);
  assert.ok(m.every((q, i) => !i || q.t > m[i - 1].t));
  const hit = m.find((q) => q.t === 0)!;
  hit.points.forEach((s, i) => assert.ok(Math.hypot(s.x - b.shown!.points[i].x, s.y - b.shown!.points[i].y) < 1e-4));
  // The gaps are still gaps, the picture that can't be lined up is gone, and the unseen wrist isn't drawn.
  for (const t of [...gone, 3900]) assert.ok(m.every((q) => Math.abs(q.t + b.shown!.t - t) > 5), `a picture at ${t}`);
  const w = m.find((q) => Math.abs(q.t + 500) < 5)!.points[LM.rWrist];
  assert.deepEqual(w, { x: 0, y: 0, v: 0 });
  assert.ok(w.v < DRAWN);
  // Rounded, so a kept body stays small.
  assert.ok(JSON.stringify(m).length < 90_000, String(JSON.stringify(m).length));
  assert.ok(m.every((q) => q.points.length === 33 && q.points.every((s) => Number(s.x.toFixed(4)) === s.x && Number(s.v.toFixed(2)) === s.v)));
});

test("a body kept before the motion was added still lines up and compares", () => {
  const three = [0, 3000, 6000].flatMap((later) => player().map((q) => ({ ...q, t: q.t + later })));
  const old = JSON.parse(JSON.stringify(bodyOf(three, [1000, 4000, 7000], "right", 1, 60, false))) as ReturnType<typeof bodyOf>;
  delete old.shown!.motion;
  assert.equal(lineUp(old.shown!.points, old.aspect, old.shown!.forward).length, 33);
  assert.equal(compare(old.summary, old.summary).some((c) => c.real), false);
});

test("numbers read the way a coach says them", () => {
  assert.equal(show("knee", 41.6), "42°");
  assert.equal(show("ready", 734), "730 ms");
  assert.equal(show("ahead", 0.31), "31%");
});
