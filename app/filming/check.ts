// Can this clip be read, and if not, what is the one thing to change? The body check already refuses a number it can't
// see. This looks at the same pictures and says why in plain words, with one fix, and never more than one: the first
// thing on the list below, which goes from what stops everything to what costs one number. Each rule is here because
// breaking it on real clips lost readings or made them wrong. Things that turned out not to matter (a dim hall, a
// hand-held phone, noise from the next court) are left alone. README, "What was tested".
//
// It never promises that better filming makes every number readable: one phone can't see everything from one place.
// No React and no browser calls, so check.test.ts can run it.

import { FEWEST } from "../swing/compare";
import { ENOUGH, LM, forwardOf, median, nearest, torsoOf, type Hand, type Pose, type Spot } from "../swing/measure";
import { AFTER_MS, BEFORE_MS } from "../swing/pictures";

/** Swings looked at, spread through the clip, with every picture round each hit. On 101 of 102 copies of the test clips
 *  that gave the same answer as looking at every swing (README), in a third of the time. */
export const LOOKED_AT = 4;
/** Hits to film first, to test the spot before the real video. Three swings found 95 in 100 of what was wrong with the
 *  test clips, and wrongly complained about 1 in 100 of the good ones. Two found 84. (README) */
export const TRY = ENOUGH.swings;

/** What was looked at in a clip. */
export type Seen = {
  /** The bodies found, in time order, without those of any swing the reader left out. */
  poses: readonly Pose[];
  /** Every picture looked at, and whether there was a body in it. */
  pictures: readonly { body: boolean }[];
  /** Moments of the hits that were looked at, ms. A clip with none never gets this far (app/swing/trouble.ts says why). */
  hits: readonly number[];
  /** How many hits were heard in the whole clip. */
  heard: number;
  /** The picture's width over its height. */
  aspect: number;
  /** Why the reader held the clip back, when it did (app/swing/alone.ts): it saw two people, or the body jumped about. */
  held: "two" | "jump" | null;
  /** How bright the pictures were on average, 0 black to 255 white, when known. */
  light?: number;
};

export type View = "side" | "behind" | "front";
export type Facts = {
  heard: number;
  /** Share of the pictures looked at that had a body in them. */
  found: number;
  /** Head to feet as a share of the picture's longer side, which is what the body tracker goes by. */
  size: number | null;
  held: Seen["held"];
  /** Whether a foot, the head or the hitting hand is outside the picture at the hit, in at least half the swings. */
  feetOut: boolean;
  headOut: boolean;
  handOut: boolean;
  /** Where the phone stood, from what it saw at the hits. Null when fewer than two of them agree. */
  view: View | null;
  light: number | null;
};

/** Under this share of the picture's longer side the tracker starts to lose the player. */
export const SMALL = 0.17;
/** What to aim for: big enough, with room for the swing. About half the height of a video filmed sideways. */
export const GOOD_SIZE = 0.3;
/** Share of the pictures a body has to be found in before losing some is no longer put down to a blurred moment. */
const MOST = 0.9;
/** Average brightness where the tracker began to lose the player: 46 lost 3 pictures in 100, 34 lost 43. */
export const DARK = 40;
const HALF = 0.5;
/** How far apart the shoulders are at the hit, in torsos, once somebody is seen from behind or in front. On the test clips
 *  it was 0.27 at most from the side and 0.33 at least from behind. */
const ACROSS = 0.3;
/** Swings that have to agree before a clip is told how it was filmed. One can be a stray sound with nobody swinging. */
const AGREE = 2;

const outside = (s: Spot) => s.y > 0.995 || s.y < 0.005 || s.x > 0.995 || s.x < 0.005;
/** Ankles, heels and toes. */
const FEET = [LM.lAnkle, LM.rAnkle, 29, 30, 31, 32] as const;

/** One swing's own pictures: none from the hit before it or the hit after. */
function around(poses: readonly Pose[], t: number, hits: readonly number[]): Pose[] {
  const from = Math.max(t - BEFORE_MS - 50, ...hits.filter((h) => h < t).map((h) => h + AFTER_MS + 25));
  return poses.filter((p) => p.t >= from && p.t <= t + AFTER_MS + 25);
}

export function factsOf(seen: Seen, hand: Hand): Facts {
  const { hits, aspect, pictures } = seen;
  const wrist = hand === "right" ? LM.rWrist : LM.lWrist;
  const flat = (p: Pose) => p.p.map((s) => ({ x: s.x * aspect, y: -s.y }));
  // Each swing's own pictures, and its picture at the hit when there is one.
  const swings = hits.map((t) => around(seen.poses, t, hits));
  const at = swings.flatMap((ps, k) => {
    const i = nearest(ps, hits[k]);
    return i >= 0 && Math.abs(ps[i].t - hits[k]) <= 80 ? [{ ps, i, p: ps[i] }] : [];
  });
  const mostly = (test: (p: Pose) => boolean) => {
    const n = at.filter(({ p }) => test(p)).length;
    return n >= AGREE && n >= at.length * HALF;
  };

  // Nose to the lower foot is about nine tenths of somebody standing. A foot outside the picture still has a guess.
  const tall = at.map(({ p }) => (Math.max(...FEET.map((f) => p.p[f].y)) - p.p[LM.nose].y) / 0.92 / Math.max(1, aspect));
  const views = at.map(({ ps, i, p }): View | null => {
    const torso = torsoOf(flat(p)), wide = p.p[LM.rShoulder].x - p.p[LM.lShoulder].x;
    if (forwardOf(ps, i, wrist, aspect, torso)) return "side";
    return (Math.abs(wide) * aspect) / torso < ACROSS ? null : wide > 0 ? "behind" : "front";
  });
  const count = (v: View) => views.filter((x) => x === v).length;
  const view = (["side", "behind", "front"] as const).reduce((a, b) => (count(b) > count(a) ? b : a));
  return {
    heard: seen.heard,
    found: pictures.length ? pictures.filter((p) => p.body).length / pictures.length : 0,
    size: tall.length ? median(tall) : null,
    held: seen.held,
    feetOut: mostly((p) => outside(p.p[LM.lAnkle]) || outside(p.p[LM.rAnkle])),
    headOut: mostly((p) => outside(p.p[LM.nose])),
    handOut: mostly((p) => outside(p.p[wrist])),
    view: count(view) >= AGREE ? view : null,
    light: seen.light ?? null,
  };
}

/** What can be wrong, worst first. */
export const FAULTS = ["dark", "far", "nobody", "crowd", "jumped", "not-side", "head", "feet", "hand", "few", "try"] as const;
export type FaultId = (typeof FAULTS)[number];
/** Nothing in a clip with one of these can be used. With any other, some of it still can be. */
const STOPS: ReadonlySet<FaultId> = new Set(["dark", "far", "nobody", "crowd", "jumped", "not-side"]);

const WRONG: Record<FaultId, (f: Facts) => boolean> = {
  dark: (f) => f.found < MOST && f.light !== null && f.light < DARK,
  // The tracker also jumps about when the player is this small, and then nearer is the fix.
  far: (f) => (f.found < MOST || f.held === "jump") && f.size !== null && f.size < SMALL,
  nobody: (f) => f.found < HALF,
  crowd: (f) => f.held === "two",
  jumped: (f) => f.held === "jump",
  "not-side": (f) => f.view !== null && f.view !== "side",
  head: (f) => f.headOut,
  feet: (f) => f.feetOut,
  hand: (f) => f.handOut,
  few: (f) => f.heard < TRY,
  // Nothing wrong with where the phone is, but not a video to measure from.
  try: (f) => f.heard < FEWEST,
};
/** The first thing wrong, or null. */
export const faultOf = (f: Facts): FaultId | null => FAULTS.find((id) => WRONG[id](f)) ?? null;

export type Verdict = {
  /** "blank" when nothing was wrong with the filming, but none of the numbers could be read. */
  fault: FaultId | "blank" | null;
  /** Nothing in the clip can be used. */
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
  // With every swing left out there is no size to go by, and being too small is as likely as something else in the picture.
  jumped: (f) => ["It kept jumping between you and something else in the picture.", f.size === null ? "Put the phone nearer, with only you in the picture." : "Film it again with only you in the picture, and wipe the lens first."],
  "not-side": (f, side) => [`It was filmed from ${f.view === "front" ? "in front" : "behind"}, so your lean and your front knee can't be read.`, side],
  head: () => ["Your head is out of the picture at the hit.", "Tip the phone back a little, or move it back a step."],
  feet: () => ["Your feet are out of the picture at the hit, so your front knee can't be read.", "Move the phone back until there's floor showing below your feet."],
  hand: () => ["Your hitting hand is out of the picture at the hit.", "Point the phone so you're in the middle, with room either side."],
  few: (f) => [`Only ${f.heard === 1 ? "one hit was" : "two hits were"} heard. That's too few to go by.`, "Film at least three, with the sound on."],
  try: () => ["The phone is in a good spot.", "Leave it there and film about ten swings."],
};

/** The fix for a clip not filmed side on. spots.ts has better words where the sport and shot are known. */
export const SIDE_ON = "Put the phone side on, level with you.";
/** `numbers`: what the body check measures, and whether it could be read in at least half the swings. */
export function verdictOf(f: Facts, side = SIDE_ON, numbers: readonly { name: string; read: boolean }[] = []): Verdict {
  const fault = faultOf(f), lost = numbers.filter((n) => !n.read).map((n) => n.name.toLowerCase());
  if ((!fault || fault === "try") && lost.length && lost.length === numbers.length) return { fault: "blank", stops: false, reason: "You can be seen, but none of the numbers could be read.", fix: side };
  if (!fault) return { fault, stops: false, reason: lost.length ? `This video can be read, all but your ${lost.join(" and ")}.` : "This video can be read.", fix: "" };
  const [reason, fix] = SAID[fault](f, side);
  return { fault, stops: STOPS.has(fault), reason, fix };
}
