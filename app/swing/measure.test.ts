// node --import jiti/register --test app/swing/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { DRAWN, asksWay, bodyOf, lineUp, readBefore, shownOf, viewOf, withWay, type Body } from "./body";
import { FEWEST, MOST_TIPPED, SAME_VIEW, chanceOf, compare, moved, notAlike, show, showBy, wordFor, type Change, type Filmed } from "./compare";
import { LEFT_OUT, LM, METRICS, asShown, leanOf, readSwing, summarise, wayOf, whyNot, type MetricId, type Pose, type Spot, type Spot3, type Summary, type SwingRead } from "./measure";

/** Two clips' numbers, both filmed from the player's left. */
const from = (summary: Summary[], turn = 80, swings: SwingRead[] = []): Filmed => ({ summary, swings, hand: "right", view: { turn, arm: turn > 0 ? "far" : "near" } });
/** The picture's lean is also called when it only stood back because the lean in 3D said the same. */
const called = (c: Change) => c.real || c.why === "same";
/** What moved between two clips' numbers, filmed alike. */
const changed = (a: Summary[], b: Summary[]) => compare(from(a), from(b));
/** The page's numbers and the ones held back. */
const EVERY = [...METRICS, ...LEFT_OUT];

/**
 * A made-up right-hander filmed side on, hitting towards the picture's right, at 60 pictures a second. Sizes are in
 * frame heights on a square frame. `knee` is the front knee's bend; `depth` tips the front shin towards the camera;
 * `lean` is the body's, forward; `backFoot` is how far across the back foot is. The
 * hand is up from `ready` ms before the hit to 100 ms before it, and down by 30 ms before it. `slow` plays the whole thing that many times slower.
 */
function player({ knee = 40, lean = 0, depth = 0, armOut = 50, jump = 0, t0 = 1000, ready = 600, slow = 1, backFoot = 0.2 } = {}): Pose[] {
  const poses: Pose[] = [];
  for (let k = 0; k < 120; k += 1) {
    const t = k * (1000 / 60), s = (t - t0) / slow / 1000; // seconds from the hit
    const p: Spot[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, v: 0.99 }));
    const w: Spot3[] = Array.from({ length: 33 }, () => [0, 0, 0]);
    const put = (i: number, x: number, y: number, z = 0) => { p[i] = { x, y, v: 0.99 }; w[i] = [x - 0.5, y - 0.5, z]; };
    const over = 0.5 + 0.25 * Math.tan((lean * Math.PI) / 180);
    put(LM.lShoulder, over, 0.3, -0.09); put(LM.rShoulder, over, 0.3, 0.09); // their left shoulder nearest the camera
    put(LM.lHip, 0.5, 0.55); put(LM.rHip, 0.5, 0.55);
    // Front (left) leg: thigh forward and down, shin bent back by `knee` from straight.
    const thigh = 0.2, shin = 0.2, a1 = (20 * Math.PI) / 180, a2 = a1 - (knee * Math.PI) / 180;
    const kx = 0.5 + thigh * Math.sin(a1), ky = 0.55 + thigh * Math.cos(a1);
    put(LM.lKnee, kx, ky);
    put(LM.lAnkle, kx + shin * Math.sin(a2) * Math.cos(depth), ky + shin * Math.cos(a2), shin * Math.sin(depth) * 3);
    put(LM.rKnee, 0.35, 0.75); put(LM.rAnkle, backFoot, 0.95);
    // Arm: swinging forward through the hit, the elbow `armOut` degrees from the side of the body.
    const swing = 2.5 * s * 3, ang = (armOut * Math.PI) / 180;
    put(LM.rElbow, 0.5 + 0.15 * Math.sin(ang), 0.3 + 0.15 * Math.cos(ang), 0.09);
    const up = s < -ready / 1000 - 1e-6 ? 0 : Math.min(1, Math.max(0, (-0.03 - s) / 0.07)), low = 0.3 + 0.15 * Math.cos(ang) + 0.05;
    put(LM.rWrist, 0.5 + 0.15 * Math.sin(ang) + 0.12 + Math.max(-0.3, swing * 0.3), low + (0.25 - low) * up, 0.09);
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
  assert.equal(r.why.knee, "way");
  // It's the page that couldn't tell, so the filming isn't blamed.
  assert.doesNotMatch(whyNot("knee", "way"), /film|camera/);
});

/** The same swing off the other foot, as on a backhand: every left leg point is the right one's. */
const offRightFoot = (poses: Pose[]) => poses.map((q) => {
  const legs: Record<number, number> = { [LM.lKnee]: LM.rKnee, [LM.rKnee]: LM.lKnee, [LM.lAnkle]: LM.rAnkle, [LM.rAnkle]: LM.lAnkle };
  return { ...q, p: q.p.map((_, i) => q.p[legs[i] ?? i]), w: q.w!.map((_, i) => q.w![legs[i] ?? i]) };
});

test("the front knee is the front leg's, forehand or backhand, and isn't read when the feet can't be told apart", () => {
  const backhand = readSwing(offRightFoot(player({ knee: 35 })), 1000, "right", 1)!;
  assert.ok(Math.abs(backhand.values.knee! - 35) < 1, String(backhand.values.knee));
  // The front ankle is at 0.5 and half a torso is 0.125.
  assert.ok(readSwing(player({ backFoot: 0.36 }), 1000, "right", 1)!.values.knee !== undefined);
  for (const backFoot of [0.4, 0.5, 0.55]) assert.equal(readSwing(player({ backFoot }), 1000, "right", 1)!.why.knee, "feet", `back foot at ${backFoot}`);
  // The tracker takes one leg for the other in the picture after the hit.
  const poses = player(), other = offRightFoot(player());
  assert.equal(readSwing(poses.map((q, i) => (q.t > 1005 && q.t < 1025 ? other[i] : q)), 1000, "right", 1)!.why.knee, "feet");
  assert.match(whyNot("knee", "feet"), /^the front leg couldn't be told from the back one/);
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
  const r = readSwing(player({ armOut: 50 }), 1000, "right", 1, [], LEFT_OUT)!;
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
  const alone = readSwing(first, 1200, "right", 1, [1200], EVERY)!;
  for (const gap of [1500, 3000]) {
    // The next swing, and the one before, are played twice as near the camera, so any picture of theirs changes the leg.
    const next = later(bigger(asRead(player({ t0: 1200 }), 1200), 2), gap), last = later(bigger(asRead(player({ t0: 1200 }), 1200), 2), -gap);
    const both = readSwing([...last, ...first, ...next], 1200, "right", 1, [1200 - gap, 1200, 1200 + gap], EVERY)!;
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
  const told = readSwing(poses, 1600, "right", 1, [1000, 1600], EVERY)!;
  assert.ok(told.values.ready! <= 120, String(told.values.ready));
  // With the hand up throughout, the look back stops where the last swing ended, and that isn't a time it went up.
  for (const q of poses) q.p[LM.rWrist] = { ...q.p[LM.rWrist], y: 0.2 };
  assert.equal(readSwing(poses, 1600, "right", 1, [1000, 1600], EVERY)!.why.ready, "slow");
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
  const touched = (poses: Pose[], which = LEFT_OUT) => {
    const seen: number[] = [];
    readSwing(poses.map((q) => ({ get p() { seen.push(q.t); return q.p; }, t: q.t, w: q.w })), 1000, "right", 1, [1000], which, 1);
    return [...new Set(seen)].sort((a, b) => a - b);
  };
  const down = player();
  for (const q of down) q.p[LM.rWrist] = { ...q.p[LM.rWrist], y: Math.abs(q.t - 1000) < 40 ? 0.45 : 0.7 };
  const all = touched(down).filter((t) => t > 1000);
  assert.ok(Math.max(...all) <= 1125);
  for (const q of down) q.p[LM.lAnkle] = { ...q.p[LM.lAnkle], v: 0.1 };
  assert.ok(touched(down).filter((t) => t > 1000).length < all.length);
  // The page's own numbers need only the two pictures either side of the hit.
  const shown = touched(player(), [...METRICS]);
  assert.ok(Math.min(...shown) >= 930 && Math.max(...shown) <= 1070);
});

test("when the hand went up is read when the pictures show it going up", () => {
  for (const ready of [300, 600, 900]) {
    const r = readSwing(asRead(player({ t0: 1200, ready }), 1200), 1200, "right", 1, [], EVERY)!;
    assert.ok(Math.abs(r.values.ready! - ready) <= 34, `${ready} read as ${r.values.ready}`);
  }
});

test("how far back the page looks is never given as the time the hand went up", () => {
  // Up for longer than the second that is read: a reason, however long it was.
  const early = readSwing(asRead(player({ t0: 1200, ready: 5000 }), 1200), 1200, "right", 1, [], EVERY)!;
  assert.equal(early.values.ready, undefined);
  assert.equal(early.why.ready, "slow");
  // Slowed down four times: the hand's rise is 2.4 s back, and a clip slowed eight times never shows a real swing's speed.
  for (const [slow, ready] of [[4, 600], [8, 100], [8, 600]]) {
    const r = readSwing(asRead(player({ t0: 1200, slow, ready }), 1200), 1200, "right", 1, [], EVERY)!;
    assert.equal(r.values.ready, undefined, `slowed ${slow} times`);
    assert.equal(r.why.ready, "slow");
  }
  // Out of sight while it went up: nobody saw when.
  const hidden = asRead(player({ t0: 1200 }), 1200);
  for (const q of hidden) if (q.t > 450 && q.t < 700) q.p[LM.rWrist] = { ...q.p[LM.rWrist], v: 0.1 };
  assert.equal(readSwing(hidden, 1200, "right", 1, [], EVERY)!.why.ready, "unseen");
  assert.match(whyNot("ready", "slow"), /already up a second before the hit.*slowed down/);
});

const clipOf = (id: MetricId, values: number[]): Summary => ({ id, read: values.length, of: values.length, middle: values.length ? values.toSorted((a, b) => a - b)[values.length >> 1] : null, spread: 1, why: null, values });

test("nothing is called from fewer than three swings, however far apart they are", () => {
  // As the page reads them: one or two swings give no clip number at all, so there is nothing to compare.
  for (const n of [1, 2]) {
    const a = summarise(swingsWith(Array(n).fill(20))), b = summarise(swingsWith(Array(n).fill(70)));
    assert.equal(a.find((s) => s.id === "knee")!.middle, null);
    assert.deepEqual(a.find((s) => s.id === "knee")!.values.length, n); // kept, to show each swing's own
    assert.deepEqual(changed(a, b), []);
  }
  // And should a clip's number ever come from fewer, it is shown and never called.
  for (const [n, m] of [[1, 1], [2, 2], [2, 12], [12, 1]]) {
    const [c] = changed([clipOf("knee", Array(n).fill(20))], [clipOf("knee", Array(m).fill(70))]);
    assert.deepEqual([c.real, c.p, c.by], [false, null, 50], `${n} against ${m}`);
  }
  // Nor can three against three, or anything short of what the page tells the coach it takes, with every number read.
  const clip = (n: number, more: number) => METRICS.map((m) => clipOf(m.id, Array.from({ length: n }, (_, i) => 100 + ((i * 7) % n) + more)));
  for (let n = 3; n < FEWEST; n += 1) assert.ok(changed(clip(n, 0), clip(n, 300)).every((c) => !c.real), `${n} swings each`);
  assert.ok(changed(clip(FEWEST, 0), clip(FEWEST, 300)).every(called));
});

test("one video hitting left and one hitting right are never compared, whoever said which way", () => {
  const way = (forward: -1 | 0 | 1) => Array.from({ length: 9 }, (_, i): SwingRead => ({ t: i, forward, values: {}, why: {} }));
  const clip = (knee: number, forward: -1 | 0 | 1) => from([clipOf("knee", Array(9).fill(knee))], 80, way(forward));
  assert.equal(notAlike(clip(20, -1), clip(60, 1)), "way");
  assert.deepEqual(compare(clip(20, -1), clip(60, 1)).map((c) => [c.real, c.p, c.why]), [[false, null, "way"]]);
  for (const [a, b] of [[1, 1], [-1, -1], [0, 1]] as const) assert.equal(notAlike(clip(20, a), clip(60, b)), null);
  assert.ok(compare(clip(20, 1), clip(60, 1))[0].real);
});

test("a body kept with the numbers since left out still opens, and they are neither shown nor compared", () => {
  const kept = (ahead: number, armAway: number, ready: number): Body => ({
    made: 0, hand: "right", aspect: 1, fps: 60, byHand: false, swings: [], shown: null,
    summary: [clipOf("ahead", Array(9).fill(ahead)), clipOf("armAway", Array(9).fill(armAway)), clipOf("knee", Array(9).fill(40)), clipOf("bodyLean", Array(9).fill(5)), clipOf("ready", Array(9).fill(ready))],
  });
  const before = kept(0.1, 20, 1001), after = kept(0.6, 60, 500);
  assert.deepEqual(shownOf(before).map((s) => s.id), ["knee", "bodyLean"]);
  assert.deepEqual(shownOf(after).map((s) => s.id), ["knee", "bodyLean"]);
  // The look back's own length was once kept as the time the hand went up. If that number comes back, it isn't one.
  assert.deepEqual([asShown(before.summary[4]).middle, asShown(before.summary[4]).why, asShown(after.summary[4]).middle], [null, "slow", 500]);
  const changes = compare(before, after);
  assert.deepEqual(changes.map((c) => c.id).sort(), ["bodyLean", "knee"]);
  assert.ok(changes.every((c) => !c.real));
  assert.equal(show("ahead", 0.31), "31%"); // anything still naming one can say it
  // "Lean into the shot" was another number, read forwards from a guess: it's never set against body lean.
  const lean = { ...clipOf("bodyLean", Array(9).fill(19)), id: "lean" as MetricId }, was = { ...from([clipOf("knee", Array(9).fill(40)), lean]) };
  assert.deepEqual(compare(was, from([clipOf("knee", Array(9).fill(40)), clipOf("bodyLean", Array(9).fill(-19))])).map((c) => c.id), ["knee"]);
});

const swingsWith = (knees: number[]) => knees.map((knee) => readSwing(player({ knee }), 1000, "right", 1)!);

test("the same player twice is no change, and a big shift is", () => {
  const a = summarise(swingsWith([38, 42, 40, 44, 36, 41, 39, 43])), same = summarise(swingsWith([41, 37, 43, 39, 40, 42, 38, 44]));
  const knee = (c: ReturnType<typeof compare>) => c.find((x) => x.id === "knee")!;
  assert.equal(knee(changed(a, same)).real, false);
  const bent = summarise(swingsWith([55, 58, 54, 57, 56, 59, 53, 57]));
  const c = knee(changed(a, bent));
  assert.equal(c.real, true);
  assert.ok(c.by > 10);
});

test("a shift smaller than the tracker's own error is never called, however steady the swings", () => {
  const a = summarise(swingsWith([40, 40, 40, 40, 40])), b = summarise(swingsWith([45, 45, 45, 45, 45]));
  assert.equal(changed(a, b).find((x) => x.id === "knee")!.real, false);
});

test("the chance of a gap is about 1 when the two are the same and small when they are apart", () => {
  assert.ok(chanceOf([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) > 0.9);
  assert.ok(chanceOf([1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15, 16]) < 0.01);
  // Seven a side, and one of the second seven back among the first.
  assert.ok(chanceOf([38, 41, 36, 44, 40, 43, 39], [52, 55, 50, 58, 54, 41, 57]) < 0.025);
  // One wild swing isn't a change, and neither are ties.
  assert.ok(chanceOf([38, 41, 36, 44, 40, 43, 39], [39, 42, 37, 43, 40, 38, 95]) > 0.3);
  assert.equal(chanceOf([2, 2, 2, 2, 2, 2], [2, 2, 2, 2, 2, 2]), 1);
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

test("a video read on an earlier day than the count beside it is told from one read the same day", () => {
  const at = (day: number, hour: number) => new Date(2026, 11, day, hour).getTime(), read = { made: at(8, 9) } as Body;
  assert.deepEqual([at(8, 8), at(8, 20), at(7, 20), at(9, 1), at(22, 9)].map((t) => readBefore(read, t)), [false, false, false, true, true]);
});

test("a body kept before the motion was added still lines up and compares", () => {
  const three = [0, 3000, 6000].flatMap((later) => player().map((q) => ({ ...q, t: q.t + later })));
  const old = JSON.parse(JSON.stringify(bodyOf(three, [1000, 4000, 7000], "right", 1, 60, false))) as ReturnType<typeof bodyOf>;
  delete old.shown!.motion;
  assert.equal(lineUp(old.shown!.points, old.aspect, old.shown!.forward).length, 33);
  assert.equal(compare(old, old).some((c) => c.real), false);
});

test("numbers read the way a coach says them", () => {
  assert.equal(show("knee", 41.6), "42°");
  assert.equal(show("ready", 734), "730 ms");
  assert.deepEqual([showBy("knee", 3.6), showBy("knee", -3.6), showBy("knee", -0.3), showBy("knee", 0)], ["+4°", "−4°", "0°", "0°"]);
  // 47.6 to 50.3 is shown as 48° and 50°, so it moved by 2° and not 3°.
  assert.equal(moved({ id: "elbowOut", before: 47.6, after: 50.3, by: 2.7, real: false, p: 1 }), "+2°");
});

test("nothing is called with fewer than six readable swings on either side, and six are enough", () => {
  const one = summarise(swingsWith([30])), two = summarise(swingsWith([60, 61])), many = summarise(swingsWith([60, 61, 59, 60, 62]));
  for (let n = 3; n <= 6; n += 1) {
    const around = (v: number) => summarise(swingsWith([0, 1, -1, 2, -2, 0.5].slice(0, n).map((d) => v + d)));
    const knee = changed(around(20), around(60)).find((c) => c.id === "knee")!;
    assert.deepEqual([knee.real, knee.why], n === 6 ? [true, undefined] : [false, "few"], `${n} swings each`);
  }
  for (const [a, b] of [[one, one.map((s) => (s.id === "knee" ? { ...s, middle: 70, values: [70] } : s))], [many, two], [two, many]] as const) assert.ok(changed(a, b).every((c) => !c.real));
});

test("a number held back is never compared, even in a body saved while it was shown", () => {
  assert.deepEqual(METRICS.map((m) => m.id), ["knee", "bodyLean", "lean3d", "elbowOut"]);
  const old = (v: number) => [...summarise(swingsWith([40, 41, 39, 40])), { ...summarise(swingsWith([40, 41, 39, 40]))[0], id: "armAway" as const, middle: v, values: [v, v, v, v] }];
  assert.ok(changed(old(20), old(60)).every((c) => c.id !== "armAway"));
});

/** Swings of one player in a row, `ms` apart, as one clip. */
const inARow = (all: Pose[][], ms = 3000) => ({ poses: all.flatMap((poses, i) => later(poses, i * ms)), hits: all.map((_, i) => 1000 + i * ms) });

test("body lean is how far over they are in the picture, either way, and says so when it changes sides", () => {
  const lean = (degrees: number[], turn = 80): Filmed => {
    const swings = degrees.map((d) => readSwing(player({ lean: d }), 1000, "right", 1)!);
    return { ...from(summarise(swings).filter((s) => s.id !== "lean3d"), turn, swings) };
  };
  // Without the lean in 3D, as a clip has it when its 3D wasn't read.
  const about = (d: number) => [0, 1, -1, 2, -2, 0.5, -0.5, 0].map((x) => d + x), told = (a: number, b: number) => compare(lean(about(a)), lean(about(b)), 0).find((c) => c.id === "bodyLean")!;
  // [before, after, called, in words, the two numbers, how much]
  for (const [a, b, real, words, shown, by] of [
    [8, 18, true, "leaning over more", ["8°", "18°"], "+10°"], [-8, -18, true, "leaning over more", ["8°", "18°"], "+10°"],
    [18, 8, true, "more upright", ["18°", "8°"], "−10°"], [-18, -8, true, "more upright", ["18°", "8°"], "−10°"],
    [8, -8, true, "leaning the other way", ["8°", "8°"], "16°"], [-8, 8, true, "leaning the other way", ["8°", "8°"], "16°"],
    [3, -12, true, "leaning the other way", ["3°", "12°"], "15°"], [0, -9, true, "leaning over more", ["0°", "9°"], "+9°"],
    [3, -3, false, "no clear change", ["3°", "3°"], "6°"], [10, 15, false, "no clear change", ["10°", "15°"], "+5°"],
  ] as const) {
    const c = told(a, b);
    assert.deepEqual([c.real, wordFor(c), [show(c.id, c.before), show(c.id, c.after)], moved(c)], [real, words, [...shown], by], `${a} to ${b}`);
    assert.ok(Math.abs(c.after - c.before - c.by) < 1e-9);
  }
});

test("a clip with forehands and backhands in it has no lean, and says to film one stroke at a time", () => {
  const read = (leans: number[]) => summarise(leans.map((lean) => readSwing(player({ lean }), 1000, "right", 1)!)).find((s) => s.id === "bodyLean")!;
  for (const leans of [[19, 18, 20, -11, -12, -10], [19, 18, 20, 17, 21, 19, -11, -12], [-8, 9, -8, 9]]) assert.deepEqual([read(leans).middle, read(leans).why, read(leans).values.length], [null, "mixed", leans.length], String(leans));
  assert.match(whyNot("bodyLean", "mixed"), /^the body leans one way in some swings and the other way in others\. Film one stroke at a time/);
  // One odd swing, or an upright player either side of straight, isn't two strokes.
  for (const leans of [[19, 18, 20, 17, 21, 19, 18, -11], [-4, 3, -2, 4, 1, -1]]) assert.notEqual(read(leans).middle, null, String(leans));
});

test("from behind nothing is read that needs the way forward, and the lean is still the same swing's", () => {
  // Bent 20 degrees over the ball, which is what a camera behind them sees.
  const bent = [38, 40, 42, 39].map((knee) => player({ knee }).map((q) => ({ ...q, w: q.w!.map(([x, y, z]): Spot3 => [x, y, z + (y < 0.05 ? (0.05 - y) * Math.tan(Math.PI / 9) : 0)]) })));
  for (const [deg, side] of [[-90, 1], [-80, 1], [-100, 1], [90, -1]] as const) {
    const { poses, hits } = inARow(bent.map((q) => turned(q, deg))), body = bodyOf(poses, hits, "right", 1, 60, false);
    assert.equal(wayOf(poses, hits, "right", 1), 0, `${deg}`);
    assert.ok(body.swings.length === 4 && body.swings.every((s) => s.forward === 0 && s.values.knee === undefined && s.why.knee === "way"));
    assert.ok(asksWay(body));
    assert.ok(Math.abs(body.summary.find((s) => s.id === "bodyLean")!.middle! - side * 20) < 1.5, `${deg}: ${body.summary.find((s) => s.id === "bodyLean")!.middle}`);
  }
  // Going across the picture both ways in one clip: nobody can say which way is forward.
  const right = player(), left = turned(player(), 180), split = inARow([right, left, right, left]), same = inARow([left, left, left, left]);
  assert.equal(wayOf(split.poses, split.hits, "right", 1), 0);
  assert.equal(wayOf(same.poses, same.hits, "right", 1), -1);
});

test("when the page can't tell which way they were hitting, the coach's answer says which knee is the front one", () => {
  // Side on, but the hand is going away from the camera as it hits, as on a backhand.
  const away = (poses: Pose[]) => poses.map((q) => ({ ...q, p: q.p.map((a, i) => (i === LM.rWrist ? { ...a, x: 0.62 } : a)) }));
  const knees = [36, 38, 40, 42, 44, 40], swings = knees.map((knee) => away(player({ knee })));
  const read = (clips: Pose[][]) => { const { poses, hits } = inARow(clips); return bodyOf(poses, hits, "right", 1, 60, false, 5); };
  const knee = (b: Body) => b.summary.find((s) => s.id === "knee")!, lean = (b: Body) => b.summary.find((s) => s.id === "bodyLean")!;
  const body = read(swings);
  assert.ok(asksWay(body) && body.told === undefined && knee(body).middle === null && knee(body).why === "way" && lean(body).middle !== null);
  const right = withWay(body, "right"), left = withWay(body, "left"), neither = withWay(body, "neither");
  assert.ok(Math.abs(knee(right).middle! - 40) < 1 && knee(right).read === 6, String(knee(right).middle));
  assert.ok(right.told === "right" && right.shown!.forward === 1 && right.swings.every((s) => s.forward === 1));
  // The other answer reads the other leg, which is nearly straight here.
  assert.ok(knee(left).middle! < 30 && left.shown!.forward === -1, String(knee(left).middle));
  assert.ok(knee(neither).middle === null && knee(neither).why === "view" && neither.shown!.forward === 0);
  // Nothing else hangs on it, the answer can be changed, and it all comes back from what was kept.
  for (const b of [right, left, neither]) assert.deepEqual(lean(b), lean(body));
  assert.deepEqual(withWay(JSON.parse(JSON.stringify(withWay(neither, "left"))) as Body, "right"), JSON.parse(JSON.stringify(right)));
  assert.ok(asksWay(right));
  // Against a second video the coach's knee counts like any other.
  const bent = withWay(read(knees.map((k) => away(player({ knee: k + 20 })))), "right");
  assert.ok(compare(right, bent).find((c) => c.id === "knee")!.real);
  assert.ok(!compare(neither, bent).some((c) => c.id === "knee"));
});

test("a swing that plainly went the other way to the coach's answer has no knee, and a clip the page can read isn't asked about", () => {
  const plain = player({ knee: 40 }), away = plain.map((q) => ({ ...q, p: q.p.map((a, i) => (i === LM.rWrist ? { ...a, x: 0.62 } : a)) }));
  const { poses, hits } = inARow([away, away, away, away, plain]), body = bodyOf(poses, hits, "right", 1, 60, false);
  assert.ok(asksWay(body) && body.swings[4].either!.own === 1 && body.swings[0].either!.own === undefined);
  const left = withWay(body, "left"), right = withWay(body, "right");
  assert.ok(left.swings[4].values.knee === undefined && left.swings[4].why.knee === "way" && left.swings[0].values.knee !== undefined);
  assert.ok(right.swings[4].values.knee !== undefined);
  const clear = inARow([plain, plain, plain]);
  assert.ok(!asksWay(bodyOf(clear.poses, clear.hits, "right", 1, 60, false)));
});

/** The pictures turned clockwise by `deg`, as level.ts counts it. */
function tipped(poses: Pose[], deg: number): Pose[] {
  const c = Math.cos((deg * Math.PI) / 180), s = Math.sin((deg * Math.PI) / 180);
  return poses.map((q) => ({ ...q, w: q.w!.map(([x, y, z]): Spot3 => [x * c - y * s, x * s + y * c, z]), p: q.p.map((a) => ({ ...a, x: 0.5 + (a.x - 0.5) * c - (a.y - 0.5) * s, y: 0.5 + (a.x - 0.5) * s + (a.y - 0.5) * c })) }));
}
/** The same player as a left-hander, seen in a mirror. */
const mirrored = (poses: Pose[]): Pose[] => {
  const pair = (i: number) => (i < 11 ? i : i % 2 ? i + 1 : i - 1);
  return poses.map((q) => ({ t: q.t, p: q.p.map((_, i) => ({ ...q.p[pair(i)], x: 1 - q.p[pair(i)].x })), w: q.w!.map((_, i): Spot3 => [-q.w![pair(i)][0], q.w![pair(i)][1], q.w![pair(i)][2]]) }));
};

/** The same player seen from `deg` degrees further round, as the tracker's 3D points would have it. */
function turned(poses: Pose[], deg: number): Pose[] {
  const c = Math.cos((deg * Math.PI) / 180), s = Math.sin((deg * Math.PI) / 180);
  return poses.map((q) => {
    const w = q.w!.map(([x, y, z]): Spot3 => [x * c - z * s, y, x * s + z * c]);
    return { t: q.t, w, p: q.p.map((a, i) => ({ v: a.v, x: 0.5 + w[i][0] / 2, y: 0.5 + w[i][1] / 2 })) };
  });
}

test("a clip knows where it was filmed from, and which side the playing arm was on", () => {
  const swings = (deg: number, hand: "right" | "left" = "right") => [40, 41, 42].map((knee) => readSwing(turned(player({ knee }), deg), 1000, hand, 1)!);
  // The made-up player is filmed from their left. A quarter turn one way is behind their back, the other in front.
  for (const [deg, turn] of [[0, 90], [-90, 0], [90, 180], [180, -90], [15, 105]]) {
    const v = viewOf(swings(deg), "right")!;
    assert.ok(Math.abs(((v.turn - turn + 540) % 360) - 180) < 0.01, `${deg}: ${v.turn}`);
  }
  assert.equal(viewOf(swings(0), "right")!.arm, "far");
  assert.equal(viewOf(swings(0), "left")!.arm, "near");
  assert.equal(viewOf(swings(180), "right")!.arm, "near");
  // Two views either side of straight in front are close together, not a whole turn apart.
  assert.ok(Math.abs(Math.abs(viewOf([...swings(85), ...swings(95)], "right")!.turn) - 180) < 0.01);
  assert.equal(viewOf([], "right"), undefined);
});

test("the elbow is read from behind on the racket arm's side, as the angle to the body's side, and from nowhere else", () => {
  // The upper arm `out` degrees from straight down, towards their front and right, which is across the picture from there.
  const armed = (out: number, deg = -140) => {
    const a = (out * Math.PI) / 180, r = (-140 * Math.PI) / 180;
    return turned(player().map((q) => ({ ...q, w: q.w!.map((w, i, all): Spot3 => (i === LM.rElbow ? [all[LM.rShoulder][0] + 0.15 * Math.sin(a) * Math.cos(r), all[LM.rShoulder][1] + 0.15 * Math.cos(a), all[LM.rShoulder][2] - 0.15 * Math.sin(a) * Math.sin(r)] : w)) })), deg);
  };
  const read = (clips: Pose[][], hand: "right" | "left" = "right") => { const { poses, hits } = inARow(clips); return bodyOf(poses, hits, hand, 1, 60, false); };
  const elbow = (b: Body) => b.summary.find((s) => s.id === "elbowOut")!;
  // The same angle in the round, with no camera in it.
  const real = (q: Pose) => { const [s, e, h] = [LM.rShoulder, LM.rElbow, LM.rHip].map((i) => q.w![i]), u = [0, 1, 2].map((k) => e[k] - s[k]), v = [0, 1, 2].map((k) => h[k] - s[k]); return (Math.acos((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / Math.hypot(...u) / Math.hypot(...v)) * 180) / Math.PI; };
  for (const out of [25, 45, 65]) {
    const b = read([armed(out), armed(out), armed(out)]);
    assert.ok(Math.abs(b.view!.turn + 50) < 0.1 && Math.abs(elbow(b).middle! - real(armed(out)[60])) < 3, `${out}: ${elbow(b).middle}, really ${real(armed(out)[60])}, from ${b.view!.turn}`);
    // A left-hander in a mirror, from behind on their left.
    const left = read([armed(out), armed(out), armed(out)].map(mirrored), "left");
    assert.ok(Math.abs(elbow(left).middle! - elbow(b).middle!) < 0.01);
    // Behind on the other side, or taken for the other hand, it's the wrong arm or hidden.
    assert.equal(elbow(read([armed(out), armed(out), armed(out)].map(mirrored))).why, "behind");
  }
  for (const deg of [0, -90, -60, 90, 180]) assert.deepEqual([elbow(read([armed(45, deg), armed(45, deg), armed(45, deg)])).middle, elbow(read([armed(45, deg), armed(45, deg), armed(45, deg)])).why], [null, "behind"], `${deg}`);
  assert.equal(whyNot("elbowOut", "behind"), "the hitting arm can only be read from behind them, on their racket arm's side");
});

test("two videos filmed from different places are never called a change, and say why", () => {
  const before = from(summarise(swingsWith([38, 42, 40, 44, 36, 41, 39, 43]))), after = summarise(swingsWith([68, 72, 70, 74, 66, 71, 69, 73]));
  const knee = (b: Filmed) => compare(before, b).find((c) => c.id === "knee")!;
  assert.deepEqual([knee(from(after)).real, knee(from(after)).why], [true, undefined]);
  for (const turn of [80 + SAME_VIEW + 1, 80 - SAME_VIEW - 1, -100, 0, 180]) {
    assert.deepEqual([knee(from(after, turn)).real, knee(from(after, turn)).p, knee(from(after, turn)).why], [false, null, "view"], String(turn));
    assert.equal(notAlike(before, from(after, turn)), "view");
  }
  // One or two swings have a view too, so too few swings is never put down to an old video. No swings have nothing to say.
  const two = swingsWith([40, 41]), few = { summary: summarise(two), swings: two, hand: "right" as const, view: viewOf(two, "right") };
  assert.equal(notAlike({ ...few, view: { turn: 80, arm: "far" } }, few), null);
  assert.equal(notAlike(before, { summary: summarise([]), swings: [], hand: "right" }), null);
  const unseen: Filmed = { summary: after, swings: [], hand: "right" };
  // Read before the view was kept, or as another hand: nobody can say they were filmed alike.
  assert.deepEqual([knee(unseen).real, knee(unseen).why], [false, "old"]);
  assert.deepEqual([knee({ ...from(after), hand: "left" }).real, knee({ ...from(after), hand: "left" }).why], [false, "hand"]);
});

test("the same swings seen from a little further round are not a change", () => {
  // Bent 20 degrees to the side as well, so walking round them moves the lean.
  const bent = (deg: number) => bodyOf([0, 3000, 6000, 9000, 12000, 15000, 18000, 21000].flatMap((later, i) => {
    const poses = player({ knee: 38 + i }).map((q) => ({ ...q, w: q.w!.map(([x, y, z]): Spot3 => [x, y, z + (y < 0.05 ? (0.05 - y) * Math.tan(Math.PI / 9) : 0)]) }));
    return turned(poses, deg).map((q) => ({ ...q, t: q.t + later }));
  }), [0, 3000, 6000, 9000, 12000, 15000, 18000, 21000].map((t) => t + 1000), "right", 1, 60, false);
  const straight = bent(0);
  assert.equal(straight.swings.length, 8);
  for (const deg of [-24, -15, -8, 8, 15, 24]) {
    const c = compare(straight, bent(deg), 0), lean = c.find((x) => x.id === "bodyLean")!;
    assert.ok(Math.abs(lean.by) > 0.3 * Math.abs(deg), `${deg}: ${lean.by}`);
    assert.ok(c.every((x) => !x.real && x.why === "small"), `${deg}: ${JSON.stringify(c)}`);
  }
});

/** Eight swings of a player whose trunk leans `side` to the right in the picture and `deep` away from it, degrees. */
const leaning = (side: number, deep: number, tip = 0): Filmed => {
  const over = (d: number) => Math.tan((d * Math.PI) / 180);
  const swings = [0, 1, -1, 2, -2, 0.5, -0.5, 0].map((more) => {
    const seen = player({}).map((q) => ({
      ...q,
      p: q.p.map((a) => ({ ...a, x: a.x + (a.y < 0.5 ? (0.5 - a.y) * over(side + more) : 0) })),
      w: q.w!.map(([x, y, z]): Spot3 => (y < 0 ? [x - y * over(side + more), y, z - y * over(deep ? deep + more : 0)] : [x, y, z])),
    }));
    return readSwing(tipped(seen, tip), 1000, "right", 1)!;
  });
  return { swings, summary: summarise(swings), view: { turn: 80, arm: "far" }, hand: "right" };
};
const leans = (a: Filmed, b: Filmed, tilt: number | null = 0) => Object.fromEntries(compare(a, b, tilt).filter((c) => c.id === "bodyLean" || c.id === "lean3d").map((c) => [c.id, c]));

test("each lean calls the change the other can't see, and one change is never called twice", () => {
  // Bent further away from the camera: nothing moves in the picture.
  const away = leans(leaning(0, 12), leaning(0, 26));
  assert.deepEqual([away.lean3d.real, wordFor(away.lean3d), away.bodyLean.real, away.bodyLean.why], [true, "leaning over more, towards or away from the camera", false, "small"]);
  // Already well over, then tipped sideways: how far over hardly changes.
  const sideways = leans(leaning(0, 30), leaning(11, 30));
  assert.deepEqual([sideways.lean3d.real, sideways.bodyLean.real, wordFor(sideways.bodyLean)], [false, true, "leaning over more"]);
  // Seen by both, it is called once.
  const both = leans(leaning(5, 0), leaning(20, 0));
  assert.deepEqual([both.lean3d.real, both.bodyLean.real, both.bodyLean.why], [true, false, "same"]);
  // From one side to the other is only in the picture's.
  const across = leans(leaning(12, 0), leaning(-12, 0));
  assert.deepEqual([across.lean3d.real, wordFor(across.bodyLean)], [false, "leaning the other way"]);
});

test("a phone's tip is turned back out of the lean in 3D, swing by swing, and only when every swing kept its trunk", () => {
  for (const tip of [-11, -6, 6, 11]) for (const [side, deep] of [[15, 0], [0, 20], [10, 15]]) {
    const at = `${side} and ${deep}, tipped ${tip}`, none = leans(leaning(side, deep), leaning(side, deep, tip), tip).lean3d;
    assert.ok(Math.abs(none.by) < 0.05 && !none.real && none.tilt === tip, `${at}: ${none.by}`);
  }
  const film = leaning(15, 0, 6), bare = { ...film, swings: film.swings.map((s) => ({ ...s, trunk: undefined })) };
  const left = leans(leaning(15, 0), bare, 6).lean3d;
  assert.ok(Math.abs(left.by - 6) < 0.05 && left.tilt === undefined && !left.real);
});

test("the lean in 3D needs the whole trunk seen, and is the angle of the trunk it keeps", () => {
  const read = (change: (q: Pose) => Pose) => readSwing(player({ lean: 12 }).map(change), 1000, "right", 1)!;
  const whole = read((q) => q);
  assert.ok(Math.abs(whole.values.lean3d! - 12) < 0.01 && Math.abs(leanOf(whole.trunk!) - 12) < 0.01);
  for (const without of [read((q) => ({ t: q.t, p: q.p })), read((q) => ({ ...q, p: q.p.map((a, i) => (i === LM.rHip ? { ...a, v: 0.4 } : a)) }))]) {
    assert.deepEqual([without.values.lean3d, without.why.lean3d, without.trunk], [undefined, "unseen", undefined]);
  }
});

test("a tipped phone is not a lean change, and a real one shows through it, whichever way they face and either hand", () => {
  const players: [string, "right" | "left", -1 | 1, (q: Pose[]) => Pose[]][] = [
    ["right-hander going right", "right", 1, (q) => q], ["right-hander going left", "right", -1, (q) => turned(q, 180)],
    ["left-hander going left", "left", -1, mirrored], ["left-hander going right", "left", 1, (q) => turned(mirrored(q), 180)],
  ];
  for (const [who, hand, way, seen] of players) {
    const film = (lean: number, tip: number): Filmed => {
      const swings = [0, 1, 2, 3, 1, 2, 1, 2].map((more, i) => readSwing(tipped(seen(player({ knee: 38 + i, lean: 5 + lean + more })), tip), 1000, hand, 1)!);
      assert.ok(swings.every((s) => s.forward === way), who);
      return { swings, summary: summarise(swings), view: viewOf(swings, hand), hand };
    };
    const lean = (more: number, tip: number, told: number | null) => compare(film(0, 0), film(more, tip), told).find((c) => c.id === "bodyLean")!;
    for (const tip of [-11, -6, 6, 11]) {
      const none = lean(0, tip, tip), raw = lean(0, tip, null), at = `${who}, tipped ${tip}`;
      assert.ok(Math.abs(none.by) < 0.01 && !none.real, `${at}: ${none.by}`);
      assert.ok(Math.abs(none.tilt! - tip * way) < 0.01, `${at}: took off ${none.tilt}`);
      assert.ok(Math.abs(raw.by - tip * way) < 0.01 && raw.tilt === undefined, `${at}: ${raw.by} when nobody could tell`);
      for (const more of [-9, 9]) {
        const real = lean(more, tip, tip);
        assert.ok(called(real) && Math.abs(real.by - more) < 0.01, `${at}, leaning ${more} more: ${JSON.stringify(real)}`);
      }
    }
    // The two drawings are laid over each other with the tip taken off too.
    const drawn = (tip: number) => tipped(seen(player({ lean: 5 })), tip).find((q) => Math.abs(q.t - 1000) < 9)!.p;
    lineUp(drawn(8), 1, way, 8).forEach((a, i) => {
      const b = lineUp(drawn(0), 1, way)[i];
      assert.ok(Math.hypot(a.x - b.x, a.y - b.y) < 1e-6, `${who}, point ${i}`);
    });
    // When it couldn't be told, a phone 6 degrees over still isn't a change, and one tipped too far is never called.
    assert.deepEqual([lean(0, 6, null).real, lean(0, -6, null).real], [false, false]);
    assert.deepEqual([lean(9, 14, 14).real, lean(9, 14, 14).why, lean(9, -14, -14).why, lean(9, 14, 14).tilt], [false, "tilt", "tilt", undefined]);
    // The knee is an angle between two parts of the body: a tipped phone doesn't touch it.
    const [knee] = compare(film(0, 0), film(0, 11), 11).filter((c) => c.id === "knee");
    assert.deepEqual([Math.abs(knee.by) < 0.01, knee.tilt], [true, undefined]);
  }
  assert.ok(MOST_TIPPED >= 11 && MOST_TIPPED < 14);
});
