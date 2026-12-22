// node --import jiti/register --test app/filming/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { LM, type Pose, type Spot } from "../swing/measure";
import { FAULTS, factsOf, faultOf, verdictOf, type FaultId, type Seen } from "./check";
import { REACHES, aboutOf, filmingPath, phoneSide, readAbout, spotOf, type About } from "./spots";

const HITS = [2000, 5000, 8000, 11000, 14000, 17000];
const ASPECT = 16 / 9;

type Made = { tall?: number; down?: number; along?: number; behind?: boolean; slow?: number; swaps?: number; hits?: number[] };
/** A made-up right-hander at each hit, filmed at 30 a second: `tall` of the picture's height from head to feet, their
 *  head `down` it, `along` it, hitting across the picture or, from behind, away from it. `swaps` swings jump to someone else. */
function clip({ tall = 0.5, down = 0.25, along = 0.5, behind = false, slow = 1, swaps = 0, hits = HITS }: Made = {}): Seen {
  const poses: Pose[] = hits.flatMap((hit, h) => Array.from({ length: 34 }, (_, k) => {
    const s = (k - 30) / 30 / slow; // seconds from the hit
    const p: Spot[] = Array.from({ length: 33 }, () => ({ x: along, y: down + tall * 0.1, v: 0.99 }));
    const put = (i: number, x: number, y: number) => { p[i] = { x: along + (h < swaps && k > 15 ? 0.3 : 0) + (x * tall) / ASPECT, y: down + y * tall, v: 0.99 }; };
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
  return { poses, lost: [], hits, aspect: ASPECT, light: 120 };
}
/** The same clip with its first `share` of pictures lost. */
const losing = (share: number, seen: Seen): Seen => ({ ...seen, poses: seen.poses.filter((_, i) => i % 20 >= share * 20), lost: seen.poses.filter((_, i) => i % 20 < share * 20).map((p) => p.t) });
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
    ["crowd", { ...clip(), others: [HITS[0] - 200, HITS[3]] }],
    ["jumped", clip({ swaps: 3 })],
    ["slow", clip({ slow: 8 })],
    ["head", clip({ tall: 0.8, down: -0.05 })],
    ["feet", clip({ tall: 0.9, down: 0.2 })],
    ["hand", clip({ along: 0.95 })],
    ["not-side", clip({ behind: true })],
    ["few", clip({ hits: HITS.slice(0, 4) })],
  ];
  for (const [fault, seen] of cases) assert.equal(says(seen), fault, `${fault}: ${JSON.stringify(factsOf(seen, "right"))}`);
  assert.deepEqual(cases.map(([f]) => f), [...FAULTS], "every fault has a case, in order");
});

test("things that did no harm aren't complained about", () => {
  assert.equal(says({ ...clip(), light: 30 }), null, "dim, with the body still found");
  assert.equal(says(losing(0.05, clip({ tall: 0.29 }))), null, "small, with the body still found");
  assert.equal(says({ ...clip(), others: [HITS[0] - 200] }), null, "somebody walking past in one swing");
  assert.equal(says({ ...clip(), others: [HITS[0] + 1500] }), null, "somebody there between the swings");
});

test("a clip filmed too far away says how much nearer", () => {
  const fix = (tall: number) => verdictOf(factsOf(losing(0.2, clip({ tall })), "right")).fix;
  assert.match(fix(0.29), /about half as far away|a few steps nearer/);
  assert.match(fix(0.18), /less than half as far away/);
});

test("the fix for the wrong side is the spot for that shot", () => {
  const about: About = { sport: "squash", hand: "right", stroke: "backhand", reach: "usual" };
  assert.match(verdictOf(factsOf(clip({ behind: true }), "right"), spotOf(about).fix).fix, /right side wall/);
});

test("the phone goes by the other side wall in squash, and in front of the chest in golf and for a serve", () => {
  const side = (a: Partial<About>) => phoneSide({ sport: "squash", hand: "right", stroke: "forehand", reach: "usual", ...a });
  assert.equal(side({}), "left");
  assert.equal(side({ stroke: "backhand" }), "right");
  assert.equal(side({ hand: "left" }), "right");
  assert.equal(side({ sport: "tennis" }), "right");
  assert.equal(side({ sport: "tennis", stroke: "backhand" }), "left");
  assert.equal(side({ sport: "tennis", hand: "left", reach: "high" }), "left");
  assert.equal(side({ sport: "golf" }), "right");
  assert.equal(side({ sport: "golf", hand: "left" }), "left");
});

test("a plan's shot picks its spot, and a spot's address comes back as itself", () => {
  const court = (shot: "drop" | "cross-court-drive" | "boast" | "lob") => aboutOf({ hand: "left", aim: { on: "court", stroke: "backhand", shot, size: "standard" } }).reach;
  assert.deepEqual([court("drop"), court("cross-court-drive"), court("boast"), court("lob")], ["front", "across", "usual", "usual"]);
  const words = (shot: string) => aboutOf({ hand: "right", aim: { on: "words", shot, target: "" } });
  assert.deepEqual(words("Second serve"), { sport: "tennis", hand: "right", stroke: "forehand", reach: "high" });
  assert.equal(words("Backhand down the line").stroke, "backhand");
  assert.equal(words("7 iron").sport, "golf");
  for (const reach of REACHES) {
    const a: About = { sport: "tennis", hand: "left", stroke: "backhand", reach };
    assert.deepEqual(readAbout(filmingPath(a)), a);
  }
  assert.deepEqual(readAbout("nonsense/<b>"), { sport: "squash", hand: "right", stroke: "forehand", reach: "usual" });
});
