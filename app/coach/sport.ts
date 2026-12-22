// The sports a player can be set up in, and what each one calls things: nobody feeds a putt, and a golfer isn't on
// court. Every sentence that names a place, or what is hit, asks here. No React, so sport.test.ts can run it.

import type { Plan } from "./plan";

export const SPORTS = ["squash", "tennis", "golf", "other"] as const;
export type Sport = (typeof SPORTS)[number];
/** A sport whose target is in words, not a box on a squash court. */
export type WordSport = Exclude<Sport, "squash">;
export const WORD_SPORTS: readonly WordSport[] = SPORTS.filter((s) => s !== "squash");

type Aimed = Pick<Plan, "aim">;

/** The sport a plan was set up in. One from before plans said so is told by its words, as well as they give it away. */
export function sportOf({ aim }: Aimed): Sport {
  if (aim.on === "court") return "squash";
  if (aim.sport) return aim.sport;
  if (/\b(iron|driver|wedge|putt\w*|pitch|chip\w*|bunker|fairway|hybrid|golf|tee)\b/i.test(aim.shot)) return "golf";
  if (/\b(padel|badminton|pickleball|table|squash|racketball)\b/i.test(aim.shot)) return "other";
  if (/\b(serve|return|forehand|backhand|volley|cross-court|lob|smash|topspin|slice|tennis)\b/i.test(aim.shot)) return "tennis";
  return "other";
}

/** How a shot is played, which decides what can change about it: somebody feeds a rally shot, and nobody feeds a putt. */
export type Manner = "putt" | "golf" | "serve" | "rally";
export function mannerOf(p: Aimed): Manner {
  if (p.aim.on === "court") return "rally";
  const { shot } = p.aim;
  if (sportOf(p) === "golf") return /\bputt/i.test(shot) ? "putt" : "golf";
  return /\bserve\b/i.test(shot) && !/\breturn/i.test(shot) ? "serve" : "rally";
}
/** Nobody else puts the ball in play. */
export const alone = (p: Aimed) => mannerOf(p) !== "rally";

/** What they do ten of on video: "10 serves". */
export function takesWord(p: Aimed): string {
  const manner = mannerOf(p);
  return manner === "putt" ? "putts" : manner === "serve" ? "serves" : "swings";
}

/** Where the two of them are when they count together: "on court". */
export function placeWords(p: Aimed): string {
  const manner = mannerOf(p);
  if (sportOf(p) === "other") return "at practice";
  if (manner === "putt") return "on the green";
  if (manner !== "golf") return "on court";
  return p.aim.on === "words" && /\b(chip|pitch|bunker|wedge)/i.test(p.aim.shot) ? "by the green" : "at the range";
}
