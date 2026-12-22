// node --import jiti/register --test app/filming/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { LM, type Pose, type Spot } from "../swing/measure";
import { FAULTS, factsOf, faultOf, verdictOf, type FaultId, type Seen } from "./check";
import { spotOf } from "./spots";

const HITS = [2000, 5000, 8000, 11000, 14000, 17000];
const ASPECT = 16 / 9;

type Made = { tall?: number; down?: number; along?: number; behind?: boolean; hits?: number[] };
/** A made-up right-hander at each hit, filmed at 30 a second: `tall` of the picture's height from head to feet, their
 *  head `down` it, `along` it, hitting across the picture or, from behind, away from it. */
function clip({ tall = 0.5, down = 0.25, along = 0.5, behind = false, hits = HITS }: Made = {}): Seen {
  const poses: Pose[] = hits.flatMap((hit) => Array.from({ length: 34 }, (_, k) => {
    const s = (k - 30) / 30; // seconds from the hit
    const p: Spot[] = Array.from({ length: 33 }, () => ({ x: along, y: down + tall * 0.1, v: 0.99 }));
    const put = (i: number, x: number, y: number) => { p[i] = { x: along + (x * tall) / ASPECT, y: down + y * tall, v: 0.99 }; };
    const wide = behind ? 0.12 : 0.02;
    put(LM.nose, 0, 0);
    put(LM.lShoulder, -wide, 0.18); put(LM.rShoulder, wide, 0.18);
    put(LM.lHip, -wide / 2, 0.5); put(LM.rHip, wide / 2, 0.5);
    put(LM.lKnee, 0.05, 0.72); put(LM.rKnee, -0.05, 0.72);
    for (const foot of [LM.lAnkle, 29, 31]) put(foot, 0.05, 0.92);
    for (const foot of [LM.rAnkle, 30, 32]) put(foot, -0.1, 0.92);
    const swing = Math.max(-0.4, Math.min(0.4, s * 5));
    if (behind) put(LM.rWrist, 0.3, 0.4 - swing);
    else put(LM.rWrist, swing + 0.2, 0.4);
    return { t: hit + ((k - 30) * 1000) / 30, p };
  }));
  return { poses, pictures: poses.map(() => ({ body: true })), hits, heard: hits.length, held: null, aspect: ASPECT, light: 120 };
}
/** The same clip with its first `share` of pictures lost. */
const losing = (share: number, seen: Seen): Seen => ({ ...seen, poses: seen.poses.filter((_, i) => i % 20 >= share * 20), pictures: seen.poses.map((_, i) => ({ body: i % 20 >= share * 20 })) });
const says = (seen: Seen) => faultOf(factsOf(seen, "right"));

test("a clip filmed as asked is good", () => {
  assert.equal(says(clip()), null);
  assert.deepEqual(verdictOf(factsOf(clip(), "right")), { fault: null, stops: false, reason: "This video can be read.", fix: "" });
});

test("each thing that spoils a clip is named", () => {
  const cases: [FaultId, Seen][] = [
    ["dark", { ...losing(0.4, clip()), light: 30 }],
    ["far", losing(0.2, clip({ tall: 0.24 }))],
    ["nobody", losing(0.6, clip())],
    ["crowd", { ...clip(), held: "two" }],
    ["jumped", { ...clip(), held: "jump" }],
    ["not-side", clip({ behind: true })],
    ["head", clip({ tall: 0.8, down: -0.05 })],
    ["feet", clip({ tall: 0.9, down: 0.2 })],
    ["hand", clip({ along: 0.95 })],
    ["few", clip({ hits: HITS.slice(0, 2) })],
    ["try", clip({ hits: HITS.slice(0, 4) })],
  ];
  for (const [fault, seen] of cases) assert.equal(says(seen), fault, `${fault}: ${JSON.stringify(factsOf(seen, "right"))}`);
  assert.deepEqual(cases.map(([f]) => f), [...FAULTS], "every fault has a case, in order");
});

test("things that did no harm aren't complained about", () => {
  assert.equal(says({ ...clip(), light: 30 }), null, "dim, with the body still found");
  assert.equal(says(losing(0.05, clip({ tall: 0.29 }))), null, "small, with the body still found");
});

test("four swings looked at out of ten heard is not too few", () => {
  assert.equal(says({ ...clip({ hits: HITS.slice(0, 4) }), heard: 10 }), null);
});

test("a good video says which number it can't give", () => {
  const said = (knee: boolean, lean: boolean) => verdictOf(factsOf(clip(), "right"), "Stand it there.", [{ name: "Front knee bend", read: knee }, { name: "Lean into the shot", read: lean }]);
  assert.equal(said(true, true).reason, "This video can be read.");
  assert.equal(said(false, true).reason, "This video can be read, all but your front knee bend.");
  assert.deepEqual([said(false, false).fault, said(false, false).fix], ["blank", "Stand it there."]);
});

test("three hits are enough to test the spot, and not enough to measure from", () => {
  const three = factsOf(clip({ hits: HITS.slice(0, 3) }), "right"), { reason, fix, stops } = verdictOf(three, "Stand it there.", [{ name: "Front knee bend", read: false }, { name: "Lean into the shot", read: true }]);
  assert.deepEqual([reason, fix, stops], ["The phone is in a good spot.", "Leave it there and film about ten swings.", false]);
  assert.equal(verdictOf(three, "Stand it there.", [{ name: "Front knee bend", read: false }]).fault, "blank", "a spot no number can be read from isn't a good one");
  assert.equal(says(clip({ behind: true, hits: HITS.slice(0, 3) })), "not-side");
});

test("a hand that isn't moving across, on somebody seen side on, isn't taken for a video from behind", () => {
  const seen = clip(), still = new Set([0, 1, 2]);
  const poses = seen.poses.map((q, i) => (still.has(Math.floor(i / 34)) ? { ...q, p: q.p.map((s, k) => (k === LM.rWrist ? { ...s, x: 0.55 } : s)) } : q));
  assert.equal(says({ ...seen, poses }), null);
  assert.equal(says({ ...seen, poses: poses.filter((_, i) => i < 34 * 3), hits: HITS.slice(0, 3), heard: 10 }), null);
});

test("a tracker that jumps about because the player is tiny is told to go nearer", () => {
  assert.equal(says({ ...clip({ tall: 0.25 }), held: "jump" }), "far");
  assert.equal(says({ ...clip({ tall: 0.25 }), held: "two" }), "crowd");
});

test("one swing on its own doesn't say how a clip was filmed", () => {
  assert.equal(says(clip({ behind: true, hits: HITS.slice(0, 1) })), "few");
  assert.equal(says(clip({ behind: true, hits: HITS.slice(0, 2) })), "not-side");
});

test("a clip filmed too far away says how much nearer", () => {
  const fix = (tall: number) => verdictOf(factsOf(losing(0.2, clip({ tall })), "right")).fix;
  assert.match(fix(0.29), /about half as far away|a few steps nearer/);
  assert.match(fix(0.18), /less than half as far away/);
});

test("from behind with the feet out too, the side comes first: from there neither number can be read", () => {
  assert.equal(says(clip({ behind: true, tall: 0.9, down: 0.2 })), "not-side");
});

test("the fix for the wrong side is the spot for that shot", () => {
  assert.match(verdictOf(factsOf(clip({ behind: true }), "right"), spotOf({ sport: "squash", hand: "right", stroke: "backhand", reach: "usual" }).fix).fix, /right side wall/);
});

