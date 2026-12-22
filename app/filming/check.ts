// Can this clip be read, and if not, what is the one thing to change? The body check already refuses a number it can't
// see. This looks at the same pictures and says why in plain words, with one fix, and never more than one: the first
// thing on the list below, which goes from what stops everything to what costs one number. Each rule is here because
// breaking it on real clips lost readings or made them wrong. Things that turned out not to matter (a dim hall, a
// hand-held phone, noise from the next court) are left alone. README, "What was tested".
//
// It never promises that better filming makes every number readable: one phone can't see everything from one place.
// No React and no browser calls, so filming.test.ts can run it.

import { LM, forwardOf, median, nearest, torsoOf, type Hand, type Pose, type Spot } from "../swing/measure";

/** What was looked at in a clip. */
export type Seen = {
  /** Every picture with a body in it, in time order. */
  poses: readonly Pose[];
  /** Times of pictures that were looked at and had nobody in them, ms. */
  lost: readonly number[];
  /** Moments of the hits that were read, ms. Empty when none were heard. */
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
  wide: boolean;
  /** Share of the swings with somebody else in the picture, or where the body jumped from one person to another. */
  crowd: number;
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

/** Under this share of the longer side the tracker loses the player on every clip tried; just over it, on some. */
export const TOO_SMALL = 0.14, SMALL = 0.17;
/** What to aim for: big enough, with room for the swing. About half the height of a video filmed sideways. */
export const GOOD_SIZE = 0.3;
/** The slowest real swing measured passed 4.7 lengths a second. Video slowed four times or more doesn't get near it. */
export const SLOWEST_PACE = 2.5;
/** The hips moved at most 0.025 of the picture between two pictures of a real swing. */
export const JUMP = 0.08;
/** Average brightness under which pictures lost the player. */
export const DARK = 30;
/** Swings needed in a video before a change is ever called. */
export const FEWEST = 3;
const HALF = 0.5;

const hips = (p: Pose) => ({ x: (p.p[LM.lHip].x + p.p[LM.rHip].x) / 2, y: (p.p[LM.lHip].y + p.p[LM.rHip].y) / 2 });
const outside = (s: Spot) => s.y > 0.995 || s.y < 0.005 || s.x > 0.995 || s.x < 0.005;
const FEET = [LM.lAnkle, LM.rAnkle, 29, 30, 31, 32] as const;

export function factsOf(seen: Seen, hand: Hand): Facts {
  const { poses, hits, aspect } = seen, looked = poses.length + seen.lost.length;
  const wrist = hand === "right" ? LM.rWrist : LM.lWrist;
  const flat = (p: Pose) => p.p.map((s) => ({ x: s.x * aspect, y: -s.y }));
  const at = hits.map((t) => ({ t, i: nearest(poses, t) })).filter(({ t, i }) => i >= 0 && Math.abs(poses[i].t - t) <= 80).map(({ i }) => i);
  const share = (test: (p: Pose) => boolean) => (at.length ? at.filter((i) => test(poses[i])).length / at.length : 0);
  const around = hits.map((h) => poses.filter((p) => p.t >= h - 1000 && p.t <= h + 110));

  // Nose to the lower foot is about nine tenths of somebody standing. A foot outside the picture still has a guess.
  const tall = at.map((i) => (Math.max(...FEET.map((f) => poses[i].p[f].y)) - poses[i].p[LM.nose].y) / 0.92 / Math.max(1, aspect));
  const views = at.map((i): View => (forwardOf(poses, i, wrist, aspect, torsoOf(flat(poses[i]))) ? "side" : poses[i].p[LM.lShoulder].x < poses[i].p[LM.rShoulder].x ? "behind" : "front"));
  const count = (v: View) => views.filter((x) => x === v).length;
  const paces = around.flatMap((ps) => {
    let best = 0;
    for (let i = 0; i + 2 < ps.length; i += 1) {
      const a = ps[i], b = ps[i + 2], torso = torsoOf(flat(ps[i + 1]));
      if (b.t - a.t > 150 || Math.min(a.p[wrist].v, b.p[wrist].v) < 0.3 || !(torso > 0.02)) continue;
      best = Math.max(best, Math.hypot((b.p[wrist].x - a.p[wrist].x) * aspect, b.p[wrist].y - a.p[wrist].y) / torso / ((b.t - a.t) / 1000));
    }
    return best ? [best] : [];
  });
  const crowded = around.filter((ps, k) => {
    if (seen.others?.some((t) => t >= hits[k] - 1000 && t <= hits[k] + 110)) return true;
    return ps.some((p, i) => {
      if (!i || p.t - ps[i - 1].t > 150) return false;
      const a = hips(ps[i - 1]), b = hips(p);
      return Math.hypot(b.x - a.x, b.y - a.y) > JUMP;
    });
  });
  return {
    hits: hits.length,
    found: looked ? poses.length / looked : 0,
    size: tall.length ? median(tall) : null,
    wide: aspect >= 1,
    crowd: hits.length ? crowded.length / hits.length : 0,
    feetOut: share((p) => outside(p.p[LM.lAnkle]) || outside(p.p[LM.rAnkle])),
    headOut: share((p) => outside(p.p[LM.nose])),
    handOut: share((p) => outside(p.p[wrist])),
    view: at.length ? (["side", "behind", "front"] as const).reduce((a, b) => (count(b) > count(a) ? b : a)) : null,
    pace: paces.length ? median(paces) : null,
    light: seen.light ?? null,
  };
}

/** What can be wrong, worst first. `stops`: nothing in the clip should be believed. Otherwise some of it still can be. */
export const FAULTS = ["no-hits", "dark", "far", "nobody", "crowd", "slow", "head", "feet", "hand", "not-side", "few"] as const;
export type FaultId = (typeof FAULTS)[number];

const WRONG: Record<FaultId, (f: Facts) => boolean> = {
  "no-hits": (f) => !f.hits,
  dark: (f) => f.found < 0.9 && f.light !== null && f.light < DARK,
  far: (f) => f.size !== null && (f.size < TOO_SMALL || (f.size < SMALL && f.found < 0.9)),
  nobody: (f) => f.found < HALF,
  crowd: (f) => f.crowd >= 1 / 3,
  slow: (f) => f.pace !== null && f.pace < SLOWEST_PACE,
  head: (f) => f.headOut >= HALF,
  feet: (f) => f.feetOut >= HALF,
  hand: (f) => f.handOut >= HALF,
  "not-side": (f) => f.view !== null && f.view !== "side",
  few: (f) => f.hits < FEWEST,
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

const nearer = (size: number) => {
  const r = size / GOOD_SIZE;
  return r < 0.42 ? "less than half as far away" : r < 0.6 ? "about half as far away" : "about two thirds as far away";
};
const SAID: Record<FaultId, (f: Facts, side: string) => [reason: string, fix: string]> = {
  "no-hits": () => ["No hits could be heard in this video.", "Film real balls being hit, with the sound on and at normal speed, not slow motion."],
  dark: () => ["It's too dark to follow the body.", "Put the lights on, or film where it's brighter."],
  far: (f) => ["The player is too small in the picture.", `Put the phone ${nearer(f.size ?? 0)}, and use 1x, not 0.5x.`],
  nobody: () => ["The body couldn't be found in most of this video.", "Put the phone nearer, so the player fills about half the height of the picture, head to feet."],
  crowd: () => ["Somebody else is in the picture, so it can't be sure who it's measuring.", "Film it again with only the player in the picture."],
  slow: () => ["This video looks slowed down, so its timing isn't real.", "Film at normal speed. On an iPhone that's Video, not Slo-mo."],
  head: () => ["The head is out of the picture at the hit.", "Tilt the phone up a little, or move it back a step."],
  feet: () => ["The feet are out of the picture at the hit, so the knee can't be read.", "Tilt the phone down or move it back, until you can see floor below the feet."],
  hand: () => ["The hitting hand is out of the picture at the hit.", "Point the phone so the player is in the middle, with room on both sides."],
  "not-side": (f, side) => [`This was filmed from ${f.view === "front" ? "in front" : "behind"}, so the lean can't be read.`, side],
  few: (f) => [`Only ${f.hits === 1 ? "one hit was" : `${f.hits} hits were`} heard. It takes at least ${FEWEST} swings in each video to call a change.`, "Film about ten swings."],
};
const STOPS: ReadonlySet<FaultId> = new Set(["no-hits", "dark", "far", "nobody", "crowd", "slow"]);

/** Given in the words for this sport and shot (spots.ts) when they're known. */
export const SIDE_ON = "Film side on, level with the player.";
export function verdictOf(f: Facts, side = SIDE_ON): Verdict {
  const fault = faultOf(f);
  if (!fault) return { fault, stops: false, reason: "This video can be read.", fix: "" };
  const [reason, fix] = SAID[fault](f, side);
  return { fault, stops: STOPS.has(fault), reason, fix };
}
