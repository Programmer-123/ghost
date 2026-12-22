// Where to put the phone: one spot for each sport, hand and shot, side on to the swing, because that's where the lean
// and the front knee can be read (check.ts, README). One and not a choice, so both videos are filmed from the same
// place. The ball counter's plan (app/film/kit.tsx) has more phones and other jobs: this one is for watching the body.
// No React, so filming.test.ts can run it.

import { boxOf, courtSide, type CourtAim, type Hand, type Plan, type Stroke } from "../coach/plan";
import { SPORTS, sportOf, type Sport } from "../coach/words";

export const REACHES = ["usual", "front", "across", "high"] as const;
/**
 * What about the shot moves the phone. `front`: played from the front of a squash court. `across`: it lands where the
 * phone would stand. `high`: hit above the head, so more of the player has to fit in.
 */
export type Reach = (typeof REACHES)[number];
export type About = { sport: Sport; hand: Hand; stroke: Stroke; reach: Reach };
export const START: About = { sport: "squash", hand: "right", stroke: "forehand", reach: "usual" };

/** What a plan's shot needs. */
export function aboutOf(p: Pick<Plan, "aim" | "hand">): About {
  const sport = sportOf(p), { aim, hand } = p;
  if (aim.on === "court") {
    const { deep, far } = boxOf(aim.shot);
    return { sport, hand, stroke: aim.stroke, reach: far && deep ? "across" : deep || far ? "usual" : "front" };
  }
  return { sport, hand, stroke: /\bbackhand\b/i.test(aim.shot) ? "backhand" : "forehand", reach: /\b(serve|smash|overhead)\b/i.test(aim.shot) ? "high" : "usual" };
}

/** A squash shot to draw the target of, when only what the shot needs is known. */
export const courtOf = (a: About): { aim: CourtAim; hand: Hand } | undefined =>
  a.sport === "squash" ? { hand: a.hand, aim: { on: "court", stroke: a.stroke, shot: a.reach === "front" ? "drop" : a.reach === "across" ? "cross-court-drive" : "straight-drive", size: "standard" } } : undefined;

/** Its address on the page, and back. Anything missing or misspelt falls back to START. */
export const filmingPath = (a: About) => `/filming/${[a.sport, a.hand, a.stroke, ...(a.reach === "usual" ? [] : [a.reach])].join("/")}`;
export function readAbout(words: string): About {
  const has = <T extends string>(all: readonly T[], or: T) => all.find((x) => words.split("/").includes(x)) ?? or;
  return { sport: has(SPORTS, START.sport), hand: has(["right", "left"], START.hand), stroke: has(["forehand", "backhand"], START.stroke), reach: has(REACHES, START.reach) };
}

/** The side of the player their racket is on: to the right for a right-hander's forehand, facing where they hit. */
const racketSide = (a: About) => courtSide(a.hand, a.stroke);
const other = (side: "left" | "right") => (side === "left" ? "right" : "left");
/** The side of the player the phone stands on, facing where they hit. */
export function phoneSide(a: About): "left" | "right" {
  // On a squash court the wall on the racket's side is too close, so it goes by the other one and sees their back.
  if (a.sport === "squash") return other(racketSide(a));
  // A golfer faces the ball, which is on the right of a right-hander looking at the target. A server faces that way too.
  if (a.sport === "golf" || a.reach === "high") return a.hand;
  return racketSide(a);
}

/**
 * Which way the chest faces when the ball is hit, degrees clockwise from where the ball is going, for a right-hander.
 * Seen on aryan's squash forehands and on 60 swings of other people's public tennis and golf clips (README).
 */
const CHEST = { forehand: 45, backhand: -60, golf: 75 } as const;
/**
 * Where the body check should see the phone from this spot: degrees round the player as `View.turn` in app/swing/body.ts
 * gives them, 0 behind their back, 90 on their left, 180 in front and -90 on their right.
 */
export function turnFrom(a: About): number {
  // A serve or a smash is hit with the racket arm, chest turned about as far as on a forehand.
  const chest = CHEST[a.sport === "golf" ? "golf" : a.reach === "high" ? "forehand" : a.stroke] * (a.hand === "right" ? 1 : -1);
  const turn = (phoneSide(a) === "right" ? 90 : -90) - chest + 180;
  return turn > 180 ? turn - 360 : turn;
}

export type SpotWords = {
  /** What the spot is called. The ball counter uses the same names. */
  name: "Side on" | "Face on";
  where: string;
  /** In steps of about a metre. */
  steps: string;
  /** The fix for a video filmed from somewhere else. */
  fix: string;
};
export function spotOf(a: About): SpotWords {
  const side = phoneSide(a), steps = a.reach === "high" ? "6 or 7 big steps" : a.sport === "golf" ? "4 big steps" : a.sport === "squash" ? "4 or 5 big steps" : "5 big steps";
  if (a.sport === "golf") return { name: "Face on", where: "In front of you, level with the ball, facing your chest.", steps, fix: "Put the phone in front of you, level with the ball, facing your chest." };
  if (a.sport === "squash") {
    const where = `On the floor by the ${side} side wall, ${a.reach === "across" ? "a few steps in front of you, where this shot won't land" : "level with you"}.`;
    return { name: "Side on", where, steps, fix: `Put the phone by the ${side} side wall, ${a.reach === "across" ? "looking across at you" : "level with you"}.` };
  }
  return { name: "Side on", where: `To your ${side}, level with you, looking straight across.`, steps, fix: `Put the phone to your ${side}, level with you.` };
}
