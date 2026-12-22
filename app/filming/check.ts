// Can this clip be read, and if not, what is the one thing to change? The body check already refuses a number it can't
// see. This looks at the same pictures and says why in plain words, with one fix, and never more than one: the first
// thing on the list below, which goes from what stops everything to what costs one number. Each rule is here because
// breaking it on real clips lost readings or made them wrong. Things that turned out not to matter (a dim hall, a
// hand-held phone, noise from the next court) are left alone. README, "What was tested".
//
// Where the phone stood is only brought up when it cost a number: a clip filmed from behind still gives a lean.
//
// It never promises that better filming makes every number readable: one phone can't see everything from one place.
// No React and no browser calls, so check.test.ts can run it.

import { asksWay, withWay, type Body } from "../swing/body";
import { FEWEST } from "../swing/compare";
import { ENOUGH, LM, METRICS, apart, around, median, metric, nearest, type MetricId, type Pose, type Spot, type SwingRead } from "../swing/measure";
import { phoneSide, spotOf, turnFrom, type About } from "./spots";

/** Swings looked at, spread through the clip, with every picture round each hit. On 97 of 98 copies of the test clips
 *  that found the same thing wrong as looking at every swing (README), in a third of the time. */
export const LOOKED_AT = 4;
/** Hits to film first, to test the spot before the real video. Three swings found 97 in 100 of what was wrong with the
 *  test clips, and wrongly complained about 2 in 100 of the good ones. Two found 91. (README) */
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

/** Whether the phone stood where the page says for this shot, somewhere else round the player, or it can't be told which. */
export type Place = "there" | "unsure" | "elsewhere";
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
  /** Null when too few swings could say. */
  place: Place | null;
  /** The numbers that could be read in at least half the swings, and those this spot should have given but didn't. */
  read: MetricId[];
  lost: MetricId[];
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
/**
 * How far round the player from where the page says the phone may look to be, degrees. Behind the player is 90 from
 * beside them, so up to halfway is there. Past `away` is somewhere else. Between the two it's either: players turn their
 * chest by different amounts, and a clip of aryan's from behind came out 61 from the side.
 */
export const ROUND = { there: 45, away: 70 } as const;
/** Swings that have to agree before a clip is told how it was filmed. One can be a stray sound with nobody swinging. */
const AGREE = 2;

/** Where the phone stood, from what the body check saw at each hit: the middle swing's distance from the page's spot. */
export function placeOf(swings: readonly Pick<SwingRead, "turn">[], about: About): Place | null {
  const spot = turnFrom(about), off = swings.flatMap((s) => (s.turn === undefined ? [] : [apart(s.turn, spot)]));
  if (off.length < AGREE) return null;
  const middle = median(off);
  return middle <= ROUND.there ? "there" : middle > ROUND.away ? "elsewhere" : "unsure";
}
/**
 * The clip's body, with the way they were hitting filled in when the pictures couldn't show it: from the page's spot the
 * ball always goes to the same side of the picture. Otherwise the knee would be missing from a video filmed exactly as
 * asked, only because the body check would ask that first. Only for saying what can be read: no number here is shown.
 */
export const fromSpot = (body: Body, about: About): Body => (asksWay(body) && placeOf(body.swings, about) !== "elsewhere" ? withWay(body, phoneSide(about)) : body);

const outside = (s: Spot) => s.y > 0.995 || s.y < 0.005 || s.x > 0.995 || s.x < 0.005;
/** Ankles, heels and toes. */
const FEET = [LM.lAnkle, LM.rAnkle, 29, 30, 31, 32] as const;

/** `body` is the clip's as `fromSpot` gives it. */
export function factsOf(seen: Seen, body: Pick<Body, "swings" | "summary">, about: About): Facts {
  const { hits, aspect, pictures } = seen, wrist = about.hand === "right" ? LM.rWrist : LM.lWrist;
  // Each swing's own picture at the hit, when there is one.
  const at = hits.flatMap((t) => {
    const poses = around(seen.poses, t, hits), i = nearest(poses, t);
    return i >= 0 && Math.abs(poses[i].t - t) <= 80 ? [poses[i]] : [];
  });
  const mostly = (test: (p: Pose) => boolean) => {
    const n = at.filter(test).length;
    return n >= AGREE && n >= at.length * HALF;
  };
  // Nose to the lower foot is about nine tenths of somebody standing. A foot outside the picture still has a guess.
  const tall = at.map((p) => (Math.max(...FEET.map((f) => p.p[f].y)) - p.p[LM.nose].y) / 0.92 / Math.max(1, aspect));
  const read = body.summary.filter((s) => s.of > 0 && s.read >= s.of * HALF).map((s) => s.id);
  return {
    heard: seen.heard,
    found: pictures.length ? pictures.filter((p) => p.body).length / pictures.length : 0,
    size: tall.length ? median(tall) : null,
    held: seen.held,
    feetOut: mostly((p) => outside(p.p[LM.lAnkle]) || outside(p.p[LM.rAnkle])),
    headOut: mostly((p) => outside(p.p[LM.nose])),
    handOut: mostly((p) => outside(p.p[wrist])),
    place: placeOf(body.swings, about),
    read,
    // A number only read from behind isn't missed on a video filmed from the side, as the page asks.
    lost: METRICS.filter((m) => !m.behind && !read.includes(m.id)).map((m) => m.id),
    light: seen.light ?? null,
  };
}

/** What can be wrong, worst first. */
export const FAULTS = ["dark", "far", "nobody", "crowd", "jumped", "spot", "head", "feet", "hand", "few", "blank", "try"] as const;
export type FaultId = (typeof FAULTS)[number];
/** Nothing in a clip with one of these can be used. With any other, some of it still can be. */
const STOPS: ReadonlySet<FaultId> = new Set(["dark", "far", "nobody", "crowd", "jumped"]);

const WRONG: Record<FaultId, (f: Facts) => boolean> = {
  dark: (f) => f.found < MOST && f.light !== null && f.light < DARK,
  // The tracker also jumps about when the player is this small, and then nearer is the fix.
  far: (f) => (f.found < MOST || f.held === "jump") && f.size !== null && f.size < SMALL,
  nobody: (f) => f.found < HALF,
  crowd: (f) => f.held === "two",
  jumped: (f) => f.held === "jump",
  // From somewhere else, moving back or tipping the phone wouldn't show what's missing. When it can't be told, that comes first.
  spot: (f) => f.lost.length > 0 && (f.place === "elsewhere" || (f.place === "unsure" && !f.headOut && !f.feetOut && !f.handOut)),
  head: (f) => f.headOut,
  feet: (f) => f.feetOut,
  hand: (f) => f.handOut,
  few: (f) => f.heard < TRY,
  blank: (f) => !f.read.length,
  // Nothing wrong with where the phone is, but not a video to measure from.
  try: (f) => f.heard < FEWEST,
};
/** The first thing wrong, or null. */
export const faultOf = (f: Facts): FaultId | null => FAULTS.find((id) => WRONG[id](f)) ?? null;

export type Verdict = {
  fault: FaultId | null;
  /** Nothing in the clip can be used. */
  stops: boolean;
  /** One sentence: what is wrong with the clip. */
  reason: string;
  /** One sentence: the one thing to do differently. */
  fix: string;
};

/** The body check's numbers as they read inside a sentence, after "your". */
const PART: Partial<Record<MetricId, string>> = { knee: "front knee", bodyLean: "body lean", elbowOut: "elbow" };
const parts = (ids: readonly MetricId[], word: "and" | "or") => ids.map((id) => PART[id] ?? metric(id).name.toLowerCase()).join(` ${word} `);

const nearer = (size: number) => (size / GOOD_SIZE < 0.42 ? "less than half as far away" : size / GOOD_SIZE < 0.6 ? "about half as far away" : "a few steps nearer");
const SAID: Record<FaultId, (f: Facts, spot: string) => [reason: string, fix: string]> = {
  dark: () => ["It's too dark to follow the body.", "Put the lights on, or film somewhere brighter."],
  far: (f) => ["You're too small in the picture.", `Put the phone ${nearer(f.size ?? 0)}, on 1x and not 0.5x.`],
  nobody: () => ["Your body couldn't be found in most of it.", "Put the phone nearer, until you fill about half the height of the picture."],
  crowd: () => ["Somebody else is in the picture, so it can't be sure who it's measuring.", "Film it again with only you in the picture."],
  // With every swing left out there is no size to go by, and being too small is as likely as something else in the picture.
  jumped: (f) => ["It kept jumping between you and something else in the picture.", f.size === null ? "Put the phone nearer, with only you in the picture." : "Film it again with only you in the picture, and wipe the lens first."],
  spot: (f, spot) => {
    const sure = f.place === "elsewhere";
    if (!f.read.length) return [sure ? "None of the numbers can be read from where the phone was." : "You can be seen, but none of the numbers could be read.", spot];
    return [`Your ${parts(f.read, "and")} can be read${sure ? " from here" : ""}, but not your ${parts(f.lost, "or")}.`, sure ? spot : `For that, ${spot[0].toLowerCase()}${spot.slice(1)}`];
  },
  head: () => ["Your head is out of the picture at the hit.", "Tip the phone back a little, or move it back a step."],
  feet: () => ["Your feet are out of the picture at the hit, so your front knee can't be read.", "Move the phone back until there's floor showing below your feet."],
  hand: () => ["Your hitting hand is out of the picture at the hit.", "Point the phone so you're in the middle, with room either side."],
  few: (f) => [`Only ${f.heard === 1 ? "one hit was" : "two hits were"} heard. That's too few to go by.`, "Film at least three, with the sound on."],
  blank: (_, spot) => ["You can be seen, but none of the numbers could be read.", spot],
  try: () => ["The phone is in a good spot.", "Leave it there and film about ten swings."],
};

export function verdictOf(f: Facts, about: About): Verdict {
  const fault = faultOf(f);
  if (!fault) return { fault, stops: false, reason: f.lost.length ? `This video can be read, all but your ${parts(f.lost, "and")}.` : "This video can be read.", fix: "" };
  const [reason, fix] = SAID[fault](f, spotOf(about).fix);
  return { fault, stops: STOPS.has(fault) || !f.read.length, reason, fix };
}
