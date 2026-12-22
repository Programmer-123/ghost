// node --import jiti/register --test app/filming/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { asksWay, bodyOf } from "../swing/body";
import { LM, type Pose, type Spot, type Spot3 } from "../swing/measure";
import { FAULTS, factsOf, faultOf, fromSpot, placeOf, verdictOf, type FaultId, type Seen } from "./check";
import { START, spotOf, turnFrom, type About } from "./spots";

const HITS = [2000, 5000, 8000, 11000, 14000, 17000];
const ASPECT = 16 / 9;
const BACKHAND: About = { ...START, stroke: "backhand" };

type Made = { tall?: number; down?: number; along?: number; from?: number; chest?: number; still?: boolean; hits?: number[] };
/**
 * A made-up right-hander hitting a forehand, stood in 3D and filmed at 30 a second. `tall` of the picture's height from
 * head to feet, their head `down` it, `along` it. `from` is where the phone stands, degrees clockwise from where the ball
 * goes: 180 behind them, -90 on their left. `chest` is which way they face at the hit, the same way round. `still`: the
 * hand hardly crosses the picture at the hit, as it can look when the hit was timed a little late.
 */
function clip({ tall = 0.5, down = 0.25, along = 0.5, from = -90, chest = 45, still = false, hits = HITS }: Made = {}): Seen {
  const turn = (d: number): [number, number] => [Math.sin((d * Math.PI) / 180), Math.cos((d * Math.PI) / 180)];
  const [lx, ly] = turn(from + 180), [wx, wy] = turn(chest + 90);
  const poses: Pose[] = hits.flatMap((hit) => Array.from({ length: 34 }, (_, k) => {
    const s = (k - 30) / 30; // seconds from the hit
    const p: Spot[] = Array.from({ length: 33 }, () => ({ x: along, y: down + tall * 0.1, v: 0.99 })), w: Spot3[] = Array.from({ length: 33 }, () => [0, 0, 0]);
    /** `wide` along the shoulders to their right, `ahead` towards where the ball goes, `low` below the head: shares of their height. */
    const put = (i: number, wide: number, ahead: number, low: number) => {
      const x = wide * wx, y = wide * wy + ahead, across = x * ly - y * lx, away = x * lx + y * ly;
      p[i] = { x: along + (across * tall) / ASPECT, y: down + low * tall, v: 0.99 };
      w[i] = [across * 1.8, (low - 0.5) * 1.8, away * 1.8];
    };
    put(LM.nose, 0, 0, 0);
    put(LM.lShoulder, -0.11, 0, 0.18); put(LM.rShoulder, 0.11, 0, 0.18);
    put(LM.lHip, -0.06, 0, 0.5); put(LM.rHip, 0.06, 0, 0.5);
    put(LM.lKnee, 0, 0.12, 0.72); put(LM.rKnee, 0, -0.1, 0.72);
    for (const foot of [LM.lAnkle, 29, 31]) put(foot, 0, 0.12, 0.92);
    for (const foot of [LM.rAnkle, 30, 32]) put(foot, 0, -0.14, 0.92);
    put(LM.rElbow, 0.2, 0, 0.32);
    const swing = Math.max(-0.4, Math.min(0.4, s * 5));
    put(LM.rWrist, 0.36, still && s > -0.12 ? 0.05 : swing + 0.05, still && s > -0.12 ? 0.4 - (s + 0.12) * 3 : 0.4);
    return { t: hit + ((k - 30) * 1000) / 30, p, w };
  }));
  return { poses, pictures: poses.map(() => ({ body: true })), hits, heard: hits.length, held: null, aspect: ASPECT, light: 120 };
}
/** The same clip with its first `share` of pictures lost. */
const losing = (share: number, seen: Seen): Seen => ({ ...seen, poses: seen.poses.filter((_, i) => i % 20 >= share * 20), pictures: seen.poses.map((_, i) => ({ body: i % 20 >= share * 20 })) });
/** The same clip with nothing clearly seen at the hits but the shoulders and hips, so a turn and no number of `gone`. */
const hiding = (gone: readonly number[], seen: Seen): Seen => ({ ...seen, poses: seen.poses.map((q) => ({ ...q, p: q.p.map((s, i) => (gone.includes(i) ? { ...s, v: 0.1 } : s)) })) });
const bodyIn = (seen: Seen, about: About) => bodyOf(seen.poses, seen.hits, about.hand, seen.aspect, 30, false, 0);
const facts = (seen: Seen, about = START) => factsOf(seen, fromSpot(bodyIn(seen, about), about), about);
const says = (seen: Seen, about = START) => faultOf(facts(seen, about));
const said = (seen: Seen, about = START) => verdictOf(facts(seen, about), about);
const BEHIND = { from: 180 }, KNEES = [LM.lKnee, LM.rKnee];

test("a clip filmed as asked is good", () => {
  assert.deepEqual(said(clip()), { fault: null, stops: false, reason: "This video can be read.", fix: "" });
});

test("each thing that spoils a clip is named", () => {
  const cases: [FaultId, Seen][] = [
    ["dark", { ...losing(0.4, clip()), light: 30 }],
    ["far", losing(0.2, clip({ tall: 0.24 }))],
    ["nobody", losing(0.6, clip())],
    ["crowd", { ...clip(), held: "two" }],
    ["jumped", { ...clip(), held: "jump" }],
    ["spot", clip(BEHIND)],
    ["head", clip({ tall: 0.8, down: -0.05 })],
    ["feet", clip({ tall: 0.9, down: 0.2 })],
    ["hand", clip({ along: 0.95 })],
    ["few", clip({ hits: HITS.slice(0, 2) })],
    ["blank", hiding([...KNEES, LM.lHip], clip())],
    ["try", clip({ hits: HITS.slice(0, 4) })],
  ];
  for (const [fault, seen] of cases) assert.equal(says(seen), fault, `${fault}: ${JSON.stringify(facts(seen))}`);
  assert.deepEqual(cases.map(([f]) => f), [...FAULTS], "every fault has a case, in order");
});

test("things that did no harm aren't complained about", () => {
  assert.equal(says({ ...clip(), light: 30 }), null, "dim, with the body still found");
  assert.equal(says(losing(0.05, clip({ tall: 0.29 }))), null, "small, with the body still found");
});

test("four swings looked at out of ten heard is not too few", () => {
  assert.equal(says({ ...clip({ hits: HITS.slice(0, 4) }), heard: 10 }), null);
});

test("a video from behind isn't sent back: it says what can be read from there, and where to stand for the rest", () => {
  assert.deepEqual(said(clip(BEHIND)), { fault: "spot", stops: false, reason: "Your body lean and elbow can be read from here, but not your front knee.", fix: spotOf(START).fix });
  const nothing = said(hiding([LM.rElbow, LM.lHip], clip({ ...BEHIND, chest: 45 })));
  assert.equal(nothing.stops, true, "with nothing to read it has to be filmed again");
});

test("a good video says which number it can't give, and doesn't miss the elbow, which only shows from behind", () => {
  assert.equal(said(hiding(KNEES, clip())).reason, "This video can be read, all but your front knee.");
  assert.deepEqual([said(clip()).reason, facts(clip()).read.includes("elbowOut")], ["This video can be read.", false]);
});

test("a video no number can be read from is to be filmed again", () => {
  const v = said(hiding([...KNEES, LM.lHip], clip()));
  assert.deepEqual([v.fault, v.stops, v.fix], ["blank", true, spotOf(START).fix]);
});

test("filmed from the page's spot, the way they were hitting isn't asked for", () => {
  const seen = clip({ still: true });
  assert.ok(asksWay(bodyIn(seen, START)), "the pictures alone can't say");
  assert.ok(facts(seen).read.includes("knee"));
  assert.ok(!facts(clip({ ...BEHIND, still: true })).read.includes("knee"), "and from anywhere else it isn't guessed");
});

test("the phone is where the page says for every sport, hand and shot, however the player turns", () => {
  // The other side of the player, or behind them, is somewhere else. In front of a squash player it can be either.
  const at = (about: About, from: number, chest: number) => placeOf([{ turn: turnOf(from, chest) }, { turn: turnOf(from, chest) }], about);
  const turnOf = (from: number, chest: number) => ((((from - chest + 180) % 360) + 540) % 360) - 180;
  const all: [About, from: number, chest: number][] = [
    [START, -90, 45], [BACKHAND, 90, -60],
    [{ ...START, sport: "tennis" }, 90, 45], [{ ...BACKHAND, sport: "tennis" }, -90, -60], [{ ...START, sport: "tennis", reach: "high" }, 90, 45],
    [{ ...START, sport: "golf" }, 90, 75],
  ];
  for (const [about, from, chest] of all) {
    for (const flip of [1, -1]) {
      const a: About = flip === 1 ? about : { ...about, hand: "left" }, name = JSON.stringify(a);
      assert.equal(Math.round(turnFrom(a)), Math.round(turnOf(from * flip, chest * flip)), name);
      for (const more of [-40, 0, 40]) assert.equal(at(a, from * flip, (chest + more) * flip), "there", `${name} chest ${more}`);
      assert.equal(at(a, -from * flip, chest * flip), "elsewhere", `${name} from the other side`);
      assert.equal(at(a, 180, chest * flip), "elsewhere", `${name} from behind`);
    }
  }
});

test("when it can't be told where the phone was, it says where it has to be for what's missing, and nothing about where it was", () => {
  // aryan's clip from behind, three hits: on two of them the chest was turned less, so it looks nearer to the side.
  assert.equal(placeOf([-19, -121, -16].map((turn) => ({ turn })), START), "unsure");
  const between = { from: 180, chest: 19 };
  assert.deepEqual(said(clip(between)), { fault: "spot", stops: false, reason: "Your body lean can be read, but not your front knee.", fix: "For that, put the phone by the left side wall, level with you." });
  assert.equal(says(clip({ ...between, tall: 0.9, down: 0.2 })), "feet", "feet that can be seen to be out come first");
});

test("three hits are enough to test the spot, and not enough to measure from", () => {
  const three = HITS.slice(0, 3), { reason, fix, stops } = said(clip({ hits: three }));
  assert.deepEqual([reason, fix, stops], ["The phone is in a good spot.", "Leave it there and film about ten swings.", false]);
  assert.equal(says(hiding([...KNEES, LM.lHip], clip({ hits: three }))), "blank", "a spot no number can be read from isn't a good one");
  assert.equal(says(clip({ ...BEHIND, hits: three })), "spot");
});

test("a tracker that jumps about because the player is tiny is told to go nearer", () => {
  assert.equal(says({ ...clip({ tall: 0.25 }), held: "jump" }), "far");
  assert.equal(says({ ...clip({ tall: 0.25 }), held: "two" }), "crowd");
});

test("one swing on its own doesn't say how a clip was filmed", () => {
  assert.equal(says(clip({ ...BEHIND, hits: HITS.slice(0, 1) })), "few");
  assert.equal(says(clip({ ...BEHIND, hits: HITS.slice(0, 2) })), "spot");
});

test("a clip filmed too far away says how much nearer", () => {
  const fix = (tall: number) => said(losing(0.2, clip({ tall }))).fix;
  assert.match(fix(0.29), /about half as far away|a few steps nearer/);
  assert.match(fix(0.18), /less than half as far away/);
});

test("from behind with the feet out too, the spot comes first: moving back wouldn't show the knee", () => {
  assert.equal(says(clip({ ...BEHIND, tall: 0.9, down: 0.2 })), "spot");
});

test("the fix for the wrong spot is the spot for that shot", () => {
  assert.match(said(clip({ ...BEHIND, chest: -60 }), BACKHAND).fix, /right side wall/);
});
