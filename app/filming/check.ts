// Can this clip be read, and if not, what is the one thing to change? The body check already refuses a number it can't
// see. This looks at the same pictures and says why in plain words, with one fix, and never more than one: the first
// thing on the list below, which goes from what stops everything to what costs one number. Each rule is here because
// breaking it on real clips lost readings or made them wrong. Things that turned out not to matter (a dim hall, a
// hand-held phone, noise from the next court) are left alone. README, "What was tested".
//
// It never promises that better filming makes every number readable: one phone can't see everything from one place.
// No React and no browser calls, so check.test.ts can run it.

import { TO_CALL } from "../swing/compare";
import { LM, around, forwardOf, median, nearest, torsoOf, type Hand, type Pose, type Spot } from "../swing/measure";

/** What was looked at in a clip. */
export type Seen = {
  /** Every picture with a body in it, in time order. */
  poses: readonly Pose[];
  /** Times of pictures that were looked at and had nobody in them, ms. */
  lost: readonly number[];
  /** Moments of the hits that were read, ms. A clip with none never gets this far (app/swing/trouble.ts says why). */
  hits: readonly number[];
  /** The picture's width over its height. */
  aspect: number;
  /** Times of pictures with somebody else in them too, ms, when the tracker was asked. */
  others?: readonly number[];
  /** How bright the pictures were on average, 0 black to 255 white, when known. */
  light?: number;
};

export type View = "side" | "behind" | "front";
export type Facts = {
  hits: number;
  /** Share of the pictures looked at that had a body in them. */
  found: number;
  /** Head to feet as a share of the picture's longer side, which is what the body tracker goes by. */
  size: number | null;
  /** Shares of the swings with somebody else in the picture, and where the body jumped across it. */
  crowd: number;
  jumped: number;
  /** Shares of the swings with a foot, the head or the hitting hand outside the picture at the hit. */
  feetOut: number;
  headOut: number;
  handOut: number;
  /** Where the phone stood, from what it saw at the hits. */
  view: View | null;
  /** The hitting hand's fastest, in shoulder-to-hip lengths a second: the middle swing. */
  pace: number | null;
  light: number | null;
};

/** Under this share of the picture's longer side the tracker starts to lose the player. */
export const SMALL = 0.17;
/** What to aim for: big enough, with room for the swing. About half the height of a video filmed sideways. */
export const GOOD_SIZE = 0.3;
/** Share of the pictures a body has to be found in before losing some is no longer put down to a blurred moment. */
const MOST = 0.9;
/** The slowest clip tried moved at 4.6. Played four times slower, none gets near this. */
export const SLOWEST_PACE = 2.5;
/** The hips moved at most 0.025 of the picture between two pictures of a real swing. */
export const JUMP = 0.08;
/** Average brightness where the tracker began to lose the player: 46 lost 3 pictures in 100, 34 lost 43. */
export const DARK = 40;
/** Shares of the swings with somebody else in the picture, and with a jump, that hold back a whole clip. The tracker finds
 *  a second person in only some of the pictures they are in, and found nobody in clips of one player, so the first is low. */
const CROWDED = 0.2, JUMPY = 1 / 3;
const HALF = 0.5;

const hips = (p: Pose) => ({ x: (p.p[LM.lHip].x + p.p[LM.rHip].x) / 2, y: (p.p[LM.lHip].y + p.p[LM.rHip].y) / 2 });
const outside = (s: Spot) => s.y > 0.995 || s.y < 0.005 || s.x > 0.995 || s.x < 0.005;
/** Ankles, heels and toes. */
const FEET = [LM.lAnkle, LM.rAnkle, 29, 30, 31, 32] as const;

export function factsOf(seen: Seen, hand: Hand): Facts {
  const { hits, aspect } = seen, looked = seen.poses.length + seen.lost.length;
  const wrist = hand === "right" ? LM.rWrist : LM.lWrist;
  const flat = (p: Pose) => p.p.map((s) => ({ x: s.x * aspect, y: -s.y }));
  // Each swing's own pictures, and its picture at the hit when there is one.
  const swings = hits.map((t) => around(seen.poses, t, hits));
  const at = swings.flatMap((ps, k) => {
    const i = nearest(ps, hits[k]);
    return i >= 0 && Math.abs(ps[i].t - hits[k]) <= 80 ? [{ ps, i, p: ps[i] }] : [];
  });
  const share = (test: (p: Pose) => boolean) => (at.length ? at.filter(({ p }) => test(p)).length / at.length : 0);

  // Nose to the lower foot is about nine tenths of somebody standing. A foot outside the picture still has a guess.
  const tall = at.map(({ p }) => (Math.max(...FEET.map((f) => p.p[f].y)) - p.p[LM.nose].y) / 0.92 / Math.max(1, aspect));
  const views = at.map(({ ps, i, p }): View => (forwardOf(ps, i, wrist, aspect, torsoOf(flat(p))) ? "side" : p.p[LM.lShoulder].x < p.p[LM.rShoulder].x ? "behind" : "front"));
  const count = (v: View) => views.filter((x) => x === v).length;
  const paces = swings.flatMap((ps) => {
    let best = 0;
    for (let i = 0; i + 2 < ps.length; i += 1) {
      const a = ps[i], b = ps[i + 2], torso = torsoOf(flat(ps[i + 1]));
      if (b.t - a.t > 150 || Math.min(a.p[wrist].v, b.p[wrist].v) < 0.3 || !(torso > 0.02)) continue;
      best = Math.max(best, Math.hypot((b.p[wrist].x - a.p[wrist].x) * aspect, b.p[wrist].y - a.p[wrist].y) / torso / ((b.t - a.t) / 1000));
    }
    return best ? [best] : [];
  });
  const crowded = hits.filter((h) => seen.others?.some((t) => t >= h - 1050 && t <= h + 125));
  const jumped = swings.filter((ps) => ps.some((p, i) => {
    if (!i || p.t - ps[i - 1].t > 150) return false;
    const a = hips(ps[i - 1]), b = hips(p);
    return Math.hypot(b.x - a.x, b.y - a.y) > JUMP;
  }));
  return {
    hits: hits.length,
    found: looked ? seen.poses.length / looked : 0,
    size: tall.length ? median(tall) : null,
    crowd: hits.length ? crowded.length / hits.length : 0,
    jumped: hits.length ? jumped.length / hits.length : 0,
    feetOut: share((p) => outside(p.p[LM.lAnkle]) || outside(p.p[LM.rAnkle])),
    headOut: share((p) => outside(p.p[LM.nose])),
    handOut: share((p) => outside(p.p[wrist])),
    view: at.length ? (["side", "behind", "front"] as const).reduce((a, b) => (count(b) > count(a) ? b : a)) : null,
    pace: paces.length ? median(paces) : null,
    light: seen.light ?? null,
  };
}

/** What can be wrong, worst first. */
export const FAULTS = ["dark", "far", "nobody", "crowd", "jumped", "slow", "head", "feet", "hand", "not-side", "few"] as const;
export type FaultId = (typeof FAULTS)[number];
/** Nothing in a clip with one of these should be believed. With any other, some of it still can be. */
const STOPS: ReadonlySet<FaultId> = new Set(["dark", "far", "nobody", "crowd", "jumped", "slow"]);

const WRONG: Record<FaultId, (f: Facts) => boolean> = {
  dark: (f) => f.found < MOST && f.light !== null && f.light < DARK,
  far: (f) => f.found < MOST && f.size !== null && f.size < SMALL,
  nobody: (f) => f.found < HALF,
  crowd: (f) => f.crowd >= CROWDED,
  jumped: (f) => f.jumped >= JUMPY,
  slow: (f) => f.pace !== null && f.pace < SLOWEST_PACE,
  head: (f) => f.headOut >= HALF,
  feet: (f) => f.feetOut >= HALF,
  hand: (f) => f.handOut >= HALF,
  "not-side": (f) => f.view !== null && f.view !== "side",
  few: (f) => f.hits < TO_CALL,
};
/** The first thing wrong, or null. */
export const faultOf = (f: Facts): FaultId | null => FAULTS.find((id) => WRONG[id](f)) ?? null;

export type Verdict = {
  fault: FaultId | null;
  /** Nothing in the clip should be believed. */
  stops: boolean;
  /** One sentence: what is wrong with the clip. */
  reason: string;
  /** One sentence: the one thing to do differently. */
  fix: string;
};

const nearer = (size: number) => (size / GOOD_SIZE < 0.42 ? "less than half as far away" : size / GOOD_SIZE < 0.6 ? "about half as far away" : "a few steps nearer");
const SAID: Record<FaultId, (f: Facts, side: string) => [reason: string, fix: string]> = {
  dark: () => ["It's too dark to follow the body.", "Put the lights on, or film somewhere brighter."],
  far: (f) => ["You're too small in the picture.", `Put the phone ${nearer(f.size ?? 0)}, on 1x and not 0.5x.`],
  nobody: () => ["Your body couldn't be found in most of it.", "Put the phone nearer, until you fill about half the height of the picture."],
  crowd: () => ["Somebody else is in the picture, so it can't be sure who it's measuring.", "Film it again with only you in the picture."],
  jumped: () => ["It kept jumping between you and something else in the picture.", "Film it again with only you in the picture, and wipe the lens first."],
  slow: () => ["It looks slowed down, so the timing isn't real.", "Film at normal speed. On an iPhone that's Video, not Slo-mo."],
  head: () => ["Your head is out of the picture at the hit.", "Tip the phone back a little, or move it back a step."],
  feet: () => ["Your feet are out of the picture at the hit, so your front knee can't be read.", "Move the phone back until there's floor showing below your feet."],
  hand: () => ["Your hitting hand is out of the picture at the hit.", "Point the phone so you're in the middle, with room either side."],
  "not-side": (f, side) => [`It was filmed from ${f.view === "front" ? "in front" : "behind"}, so your lean can't be read.`, side],
  few: (f) => [`Only ${f.hits === 1 ? "one hit was" : `${f.hits} hits were`} heard, and a change needs at least ${TO_CALL} swings in each video.`, "Film about ten swings."],
};

/** The fix for a clip not filmed side on. spots.ts has better words where the sport and shot are known. */
export const SIDE_ON = "Put the phone side on, level with you.";
export function verdictOf(f: Facts, side = SIDE_ON): Verdict {
  const fault = faultOf(f);
  if (!fault) return { fault, stops: false, reason: "This video can be read.", fix: "" };
  const [reason, fix] = SAID[fault](f, side);
  return { fault, stops: STOPS.has(fault), reason, fix };
}
